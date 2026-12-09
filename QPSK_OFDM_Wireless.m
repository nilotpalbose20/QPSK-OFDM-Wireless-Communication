clear; clc; close all;

%% 1. Load the supplied EVA channel data
matFile = 'EVA_fD300_channels.mat';
S = load(matFile);

Hs = double(S.Hs);                   % complex single -> complex double
tapIndex = double(S.tapIndex(:));    % 1-based tap positions

[nRealizations, nChannelSamples, nActiveTaps] = size(Hs);
if numel(tapIndex) ~= nActiveTaps
    error('tapIndex length must equal size(Hs,3).');
end

L = max(tapIndex);                   % full CIR length in samples

% Metadata defaults
Fs = 15.36e6;
fD = 300;
maxTxSymbols = nChannelSamples - L + 1;

if isfield(S, 'metadata') && isstruct(S.metadata)
    M = S.metadata;
    if isfield(M, 'sampleRate_Hz'),
        Fs = double(M.sampleRate_Hz(1));
    end
    if isfield(M, 'dopplerHz'),
        fD = double(M.dopplerHz(1));
    end
    if isfield(M, 'maxTxSymbols'),
        maxTxSymbols = double(M.maxTxSymbols(1));
    end
end

fprintf('Loaded EVA channel: %d realizations, %d samples, %d active taps.\n', nRealizations, nChannelSamples, nActiveTaps);
fprintf('Full CIR length L = %d, Fs = %.3f MHz, fD = %.1f Hz.\n', L, Fs/1e6, fD);
fprintf('Active tap positions (MATLAB, 1-based): ');
fprintf('%d ', tapIndex);
fprintf('\n');

% Check the unit-average-CIR-power assumption used by the NP threshold.
tmpPow = sum(abs(Hs).^2, 3);
Ph = mean(tmpPow(:));
fprintf('Average CIR power (sum over active taps) = %.6f.\n', Ph);
if abs(Ph - 1) > 1e-2
    warning(['Average CIR power is not close to 1. The NP threshold below assumes unit average CIR power. Scale the channel or adapt the threshold model if this warning appears.']);
end

%% 2. Define the QPSK-OFDM packet
Nfft = 128;                           % number of QPSK subcarriers
Ncp = L - 1;                          % CP covers all channel delays
NdataOFDM = 5;                        % payload OFDM symbols per realization
blockLen = Nfft + Ncp;
Ntx = 2 * NdataOFDM * blockLen;       % pilot + data for each payload symbol

if Ncp < L - 1
    error('Cyclic prefix is shorter than the channel memory.');
end
if Ntx > maxTxSymbols || Ntx > nChannelSamples
    error(['Packet length %d exceeds the allowed channel samples (%d). Reduce NdataOFDM or Nfft.'], Ntx, min(maxTxSymbols, nChannelSamples));
end

SNRdB = 0:5:30;
Es = 1;                               % unit-energy QPSK symbols
PfaTarget = 0.05;                     % NP false-alarm constraint
qInvPfa = sqrt(2) * erfcinv(2 * PfaTarget);
a = 1 / sqrt(2);                      % QPSK I/Q component magnitude
nSNR = numel(SNRdB);

% More independent noise trials give smoother, more trustworthy Monte-Carlo
% estimates. Set to 1 to reproduce the original single-noise-trial style.
nNoiseTrials = 20;

fprintf('Nfft = %d, Ncp = %d, payload OFDM symbols = %d.\n', Nfft, Ncp, NdataOFDM);
fprintf('Transmitted samples per realization = %d (limit = %d).\n', Ntx, maxTxSymbols);
fprintf('Independent AWGN trials per realization/SNR = %d.\n', nNoiseTrials);

%% 3. Generate random payload bits and a known QPSK pilot
dataBitsAll = zeros(2*Nfft, NdataOFDM, nRealizations, 'uint8');
for r = 1:nRealizations
    dataBitsAll(:, :, r) = uint8(randi([0 1], 2*Nfft, NdataOFDM));
end

% Known QPSK pilot on every subcarrier. The same pilot is reused for each
% pilot/midamble block; the receiver knows this sequence.
pilotBits = uint8(randi([0 1], 2*Nfft, 1));
pilotSymbols = qpskModBits(pilotBits);
pilotBlock = makeOFDMBlock(pilotSymbols, Nfft, Ncp);

%% 4. Temporal correlation used by the LS-aware NP detector
% Hs is generated using the Clarke/Jakes temporal model. rho is the average
% correlation between the channel averaged over a pilot useful interval and
% the immediately following data useful interval.
firstPilotUseful = Ncp + (1:Nfft);            % MATLAB sample indices
firstDataUseful  = blockLen + Ncp + (1:Nfft);
lagMatrix = firstDataUseful(:) - firstPilotUseful(:).';
rhoMatrix = besselj(0, 2*pi*fD*lagMatrix/Fs);
rhoPilotData = mean(rhoMatrix(:));
rhoPilotData = min(max(real(rhoPilotData), 0), 1);
fprintf('Pilot-to-data average Jakes correlation rho = %.8f.\n', rhoPilotData);

%% 5. Allocate performance counters
bitErrorsNP = zeros(1, nSNR);
totalBits   = zeros(1, nSNR);
detectedH1  = zeros(1, nSNR);
totalH1     = zeros(1, nSNR);
falseAlarms = zeros(1, nSNR);
totalH0     = zeros(1, nSNR);
nmseAccum   = zeros(1, nSNR);

% Save one representative impulse-response comparison at 20 dB.
plotSNRdB = 20;
plotSNRIdx = find(SNRdB == plotSNRdB, 1);
if isempty(plotSNRIdx), plotSNRIdx = ceil(nSNR/2); end
hActualPlot   = complex(zeros(L, 1));
hEstimatePlot = complex(zeros(L, 1));

%% 6. Main Monte-Carlo loop over channel realizations, SNR and noise trials
for r = 1:nRealizations

    % Build one packet: [pilot, data1, pilot, data2, ..., pilot, data5].
    tx = complex(zeros(Ntx, 1));
    for s = 1:NdataOFDM
        thisBits = dataBitsAll(:, s, r);
        dataSymbols = qpskModBits(thisBits);
        dataBlock = makeOFDMBlock(dataSymbols, Nfft, Ncp);

        pilotStart0 = (2*s - 2) * blockLen;   % zero-based block start
        dataStart0  = (2*s - 1) * blockLen;
        pilotIdx = pilotStart0 + (1:blockLen);
        dataIdx  = dataStart0  + (1:blockLen);

        tx(pilotIdx) = pilotBlock;
        tx(dataIdx)  = dataBlock;
    end

    % Apply the actual time-varying multipath channel from Hs:
    % y[n] = sum_p h_p[n] * x[n-delay_p], with zero input before x(1).
    rxClean = complex(zeros(Ntx, 1));
    for p = 1:nActiveTaps
        delay = tapIndex(p) - 1;
        n = (delay+1):Ntx;
        hNow = reshape(Hs(r, n, p), [], 1);
        rxClean(n) = rxClean(n) + hNow .* tx(n-delay);
    end

    % Average actual CIR during the first preamble's useful samples.
    if r == 1
        hActualPlot(:) = 0;
        for p = 1:nActiveTaps
            hActualPlot(tapIndex(p)) = mean(reshape(Hs(r, firstPilotUseful, p), [], 1));
        end
    end

    % Independent AWGN realization for each SNR point and noise trial.
    for iSNR = 1:nSNR
        N0 = Es / (10^(SNRdB(iSNR)/10));

        for iTrial = 1:nNoiseTrials

            noise = sqrt(N0/2) * (randn(Ntx,1) + 1j*randn(Ntx,1));
            rx = rxClean + noise;

            nmseNumPacket = 0;
            nmseDenPacket = 0;

            %% 6a. LS estimate, ZF equalization, NP bit detection
            for s = 1:NdataOFDM

                pilotStart0 = (2*s - 2) * blockLen;
                dataStart0  = (2*s - 1) * blockLen;

                pilotUseful = pilotStart0 + Ncp + (1:Nfft);
                dataUseful  = dataStart0  + Ncp + (1:Nfft);
                dataBlockIdx = dataStart0 + (1:blockLen);

                % LS channel estimate on every subcarrier:
                % H_LS[k] = argmin_H |Yp[k] - H*Xp[k]|^2 = Yp[k]/Xp[k].
                Ypilot = fft(rx(pilotUseful)) / sqrt(Nfft);
                Hls = Ypilot ./ pilotSymbols;
                hls128 = ifft(Hls, Nfft);
                hls = hls128(1:L);              % known maximum CIR length is L

                % NMSE against the actual time-varying channel during this
                % data block. This is the same definition as the original code.
                hTrueBlock = complex(zeros(L, blockLen));
                for p = 1:nActiveTaps
                    hTrueBlock(tapIndex(p),:) = reshape(Hs(r, dataBlockIdx, p), 1, []);
                end
                errBlock = hls - hTrueBlock;
                nmseNumPacket = nmseNumPacket + sum(abs(errBlock(:)).^2);
                nmseDenPacket = nmseDenPacket + sum(abs(hTrueBlock(:)).^2);

                if r == 1 && iSNR == plotSNRIdx && iTrial == 1 && s == 1
                    hEstimatePlot = hls;
                end

                % FFT demodulation and zero-forcing equalization:
                % X_ZF[k] = Y[k]/H_LS[k].
                Ydata = fft(rx(dataUseful)) / sqrt(Nfft);

                % Phase-preserving numerical floor for ZF.
                HlsAbs = max(abs(Hls), 1e-12);
                HlsSafe = HlsAbs .* exp(1j * angle(Hls));
                Xzf = Ydata ./ HlsSafe;

                % LS-aware NP detector.
                % Given H_LS, model H_data|H_LS ~ CN(g*H_LS, vH), where
                % g = rho/(1+N0), vH = 1-rho^2/(1+N0).
                % After ZF, the effective complex noise variance is
                % (vH+N0)/|H_LS|^2. For H0: bit=0 and H1: bit=1, each
                % I/Q component has means +/-a*g. The NP threshold sets
                % P_FA = PfaTarget.
                meanGain = rhoPilotData / (1 + N0);
                varHpost = 1 - rhoPilotData^2 / (1 + N0);
                varEqComplex = varHpost + N0;

                sigmaReal = sqrt(varEqComplex ./ (2 * max(abs(HlsSafe).^2, eps)));

                thresholdNP = a * meanGain - sigmaReal * qInvPfa;

                % QPSK bit mapping:
                % bI=0/bQ=0 -> positive component;
                % bI=1/bQ=1 -> negative component.
                bitsHat = zeros(2*Nfft, 1, 'uint8');
                bitsHat(1:2:end) = uint8(real(Xzf) < thresholdNP);
                bitsHat(2:2:end) = uint8(imag(Xzf) < thresholdNP);

                bitsTrue = dataBitsAll(:, s, r);

                bitErrorsNP(iSNR) = bitErrorsNP(iSNR) + sum(bitsHat ~= bitsTrue);
                totalBits(iSNR) = totalBits(iSNR) + numel(bitsTrue);

                % H1 is bit=1 (detection); H0 is bit=0 (false alarm).
                maskH1 = (bitsTrue == 1);
                maskH0 = ~maskH1;

                detectedH1(iSNR) = detectedH1(iSNR) + sum(bitsHat(maskH1) == 1);
                totalH1(iSNR) = totalH1(iSNR) + sum(maskH1);

                falseAlarms(iSNR) = falseAlarms(iSNR) + sum(bitsHat(maskH0) == 1);
                totalH0(iSNR) = totalH0(iSNR) + sum(maskH0);

            end

            nmseAccum(iSNR) = nmseAccum(iSNR) + nmseNumPacket / max(nmseDenPacket, eps);

        end
    end
end

%% 7. Calculate simulated results
berNPSim = bitErrorsNP ./ totalBits;
pdSim    = detectedH1 ./ totalH1;
pfaSim   = falseAlarms ./ totalH0;
nmseSim  = nmseAccum / (nRealizations * nNoiseTrials);

%% 8. Theoretical reference curves
% QPSK over AWGN: BER = Q(sqrt(Es/N0)).
% QPSK over Rayleigh fading with ideal CSI and ML/ZF: average coherent BER.
gamma = 10.^(SNRdB / 10);
berAWGNTheory = 0.5 * erfc(sqrt(gamma/2));
berRayleighTheory = 0.5 * (1 - sqrt(gamma ./ (gamma + 2)));

% LS-uncertainty-aware NP theory. H_LS has variance 1+N0. With the Jakes
% correlation rho between pilot and data channel averages, the effective
% Rayleigh decision SNR is gammaEff = g^2*(1+N0)/(vH+N0).
berNPTheory = zeros(1, nSNR);
pdTheory    = zeros(1, nSNR);

for iSNR = 1:nSNR
    N0 = Es / (10^(SNRdB(iSNR)/10));

    meanGain = rhoPilotData / (1 + N0);
    varHpost = 1 - rhoPilotData^2 / (1 + N0);
    varEqComplex = varHpost + N0;
    gammaEff = meanGain^2 * (1 + N0) / varEqComplex;

    % u has unit-Rayleigh density 2*u*exp(-u^2).
    qFunction = @(z) 0.5 * erfc(z / sqrt(2));

    missIntegrand = @(u) qFunction(2*u*sqrt(gammaEff) - qInvPfa) .* 2 .* u .* exp(-u.^2);

    pMiss = integral(missIntegrand, 0, Inf, 'RelTol', 1e-8, 'AbsTol', 1e-10);

    pdTheory(iSNR)    = 1 - pMiss;
    berNPTheory(iSNR) = 0.5 * (PfaTarget + pMiss);
end

%% 9. Plot 1: actual versus LS-estimated channel impulse response
figure(1);
subplot(2,1,1);
stem(1:L, real(hActualPlot), 'filled', 'LineWidth', 1.1); hold on;
stem(1:L, real(hEstimatePlot), 'x--', 'LineWidth', 1.1);
grid on; xlabel('Tap index'); ylabel('Real part');
title(sprintf('Actual vs LS-estimated CIR (realization 1, %g dB)', SNRdB(plotSNRIdx)));
legend('Actual CIR', 'LS estimate', 'Location', 'best');

subplot(2,1,2);
stem(1:L, imag(hActualPlot), 'filled', 'LineWidth', 1.1); hold on;
stem(1:L, imag(hEstimatePlot), 'x--', 'LineWidth', 1.1);
grid on; xlabel('Tap index'); ylabel('Imaginary part');
legend('Actual CIR', 'LS estimate', 'Location', 'best');

%% 10. Plot 2: channel estimation NMSE versus SNR
figure(2);
semilogy(SNRdB, nmseSim, 'o-', 'LineWidth', 1.5, 'MarkerSize', 7); hold on;
nmseNoiseOnly = (L/Nfft) * 10.^(-SNRdB/10);
semilogy(SNRdB, nmseNoiseOnly, '--', 'LineWidth', 1.3);
grid on; xlabel('E_s/N_0 (dB)'); ylabel('Channel estimation NMSE');
title('LS channel estimation NMSE vs SNR');
legend('Simulation', 'LS noise-only reference', 'Location', 'southwest');

%% 11. Plot 3: BER versus SNR
figure(3);
semilogy(SNRdB, berNPSim, 'o-', 'LineWidth', 1.5, 'MarkerSize', 7); hold on;
semilogy(SNRdB, berNPTheory, 's--', 'LineWidth', 1.5, 'MarkerSize', 6);
semilogy(SNRdB, berRayleighTheory, '^-.', 'LineWidth', 1.3, 'MarkerSize', 6);
semilogy(SNRdB, berAWGNTheory, ':', 'LineWidth', 1.5);
grid on; xlabel('E_s/N_0 (dB)'); ylabel('Bit error rate (BER)');
title(sprintf('BER vs SNR (NP detector, target P_{FA}=%.2f)', PfaTarget));
legend('Simulation: NP detector', 'Theory: NP with LS uncertainty', 'Theory: QPSK Rayleigh, ideal-CSI ML/ZF', 'Theory: QPSK AWGN, ML', 'Location', 'southwest');
ylim([1e-8 1]);

%% 12. Plot 4: probability of detection versus SNR
figure(4);
plot(SNRdB, pdSim, 'o-', 'LineWidth', 1.5, 'MarkerSize', 7); hold on;
plot(SNRdB, pdTheory, 's--', 'LineWidth', 1.5, 'MarkerSize', 6);
plot(SNRdB, PfaTarget * ones(size(SNRdB)), 'k:', 'LineWidth', 1.2);
grid on; xlabel('E_s/N_0 (dB)'); ylabel('Probability of detection, P_D');
title(sprintf('NP detection probability vs SNR (target P_{FA}=%.2f)', PfaTarget));
legend('Simulation', 'Theory: LS-uncertainty-aware NP', 'Target P_{FA}', 'Location', 'southeast');
ylim([0 1.02]);

%% 13. Print numerical results
fprintf('\nResults averaged over %d realizations and %d noise trials:\n', nRealizations, nNoiseTrials);
fprintf(' SNR(dB)       NMSE          BER(NP)       P_D(sim)      P_FA(sim)\n');
for iSNR = 1:nSNR
    fprintf('%7.1f   %11.4e   %11.4e   %10.5f   %10.5f\n', SNRdB(iSNR), nmseSim(iSNR), berNPSim(iSNR), pdSim(iSNR), pfaSim(iSNR));
end

%% Local functions
function symbols = qpskModBits(bits)
    bits = double(bits(:));
    if mod(numel(bits), 2) ~= 0
        error('QPSK modulation requires an even number of bits.');
    end
    bI = bits(1:2:end);
    bQ = bits(2:2:end);
    symbols = ((1 - 2*bI) + 1j*(1 - 2*bQ)) / sqrt(2);
end

function block = makeOFDMBlock(frequencySymbols, Nfft, Ncp)
    timeSamples = sqrt(Nfft) * ifft(frequencySymbols(:), Nfft);
    cyclicPrefix = timeSamples(end-Ncp+1:end);
    block = [cyclicPrefix; timeSamples];
end
