#!/usr/bin/env python3
"""
Beamforming SNR Analyzer
========================

A comprehensive pyroomacoustics application that:
  1. Accepts target and noise WAV files as input
  2. Simulates a reverberant room with a circular microphone array
  3. Estimates Direction of Arrival (DOA) using SRP-PHAT and MUSIC
  4. Estimates Time Difference of Arrival (TDOA) using GCC-PHAT
  5. Applies Delay-and-Sum (DAS) and MVDR beamforming
  6. Measures and compares SNR with and without beamforming

Usage:
    python beamforming_snr_analyzer.py --target target.wav --noise noise.wav [options]

Requirements:
    pip install pyroomacoustics numpy scipy matplotlib
"""

import argparse
import sys
import os
import warnings

import numpy as np
import matplotlib.pyplot as plt
import pyroomacoustics as pra
from scipy.io import wavfile
from scipy.signal import resample, fftconvolve

# ──────────────────────────────────────────────────────────────────────────────
# Utility Functions
# ──────────────────────────────────────────────────────────────────────────────

def load_wav(filepath: str, target_fs: int) -> np.ndarray:
    """
    Load a WAV file, convert to mono float64, and resample to target_fs.
    """
    if not os.path.isfile(filepath):
        print(f"[ERROR] File not found: {filepath}")
        sys.exit(1)

    fs, audio = wavfile.read(filepath)

    if audio.dtype == np.int16:
        audio = audio.astype(np.float64) / 32768.0
    elif audio.dtype == np.int32:
        audio = audio.astype(np.float64) / 2147483648.0
    elif audio.dtype == np.float32:
        audio = audio.astype(np.float64)
    elif audio.dtype != np.float64:
        audio = audio.astype(np.float64)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if fs != target_fs:
        num_samples = int(len(audio) * target_fs / fs)
        audio = resample(audio, num_samples)
        print(f"  Resampled {filepath}: {fs} Hz -> {target_fs} Hz")

    return audio


def compute_snr(signal: np.ndarray, noise: np.ndarray) -> float:
    """Compute SNR in dB: 10 * log10( P_signal / P_noise )."""
    min_len = min(len(signal), len(noise))
    sig = signal[:min_len]
    noi = noise[:min_len]

    power_signal = np.mean(sig ** 2)
    power_noise = np.mean(noi ** 2)

    if power_noise < 1e-20:
        return float('inf')
    return 10.0 * np.log10(power_signal / power_noise)


def match_lengths(target: np.ndarray, noise: np.ndarray) -> tuple:
    """Match two signals to the same length by truncating or tiling."""
    len_t, len_n = len(target), len(noise)
    if len_t > len_n:
        reps = int(np.ceil(len_t / len_n))
        noise = np.tile(noise, reps)[:len_t]
    elif len_n > len_t:
        noise = noise[:len_t]
    return target, noise


def gcc_phat(x1: np.ndarray, x2: np.ndarray, fs: int, interp: int = 4):
    """
    Custom GCC-PHAT implementation.

    pyroomacoustics' pra.experimental.localization.tdoa() returns ONLY
    a single float (delay in seconds), despite its docstring claiming
    three values.  We implement our own to get the full correlation.

    Returns
    -------
    tau      : float       — Time delay in seconds.
    cc_peak  : float       — Peak value of the GCC-PHAT.
    lags     : np.ndarray  — Lag values in seconds.
    cc       : np.ndarray  — Full GCC-PHAT cross-correlation.
    """
    n = len(x1) + len(x2) - 1
    if n % 2 != 0:
        n += 1

    X1 = np.fft.rfft(x1, n=n)
    X2 = np.fft.rfft(x2, n=n)

    denom = np.abs(X1) * np.abs(X2)
    denom[denom < 1e-10] = 1e-10
    G = (X1 * np.conj(X2)) / denom

    cc = np.fft.irfft(G, n=interp * n)

    t_max = n // 2 + 1
    cc = np.concatenate((cc[-t_max:], cc[:t_max]))

    peak_idx = np.argmax(np.abs(cc))
    cc_peak = np.abs(cc[peak_idx])
    tau_samples = peak_idx - t_max
    tau = tau_samples / (fs * interp)

    lags = (np.arange(len(cc)) - t_max) / (fs * interp)

    return tau, cc_peak, lags, cc


def apply_beamformer_filters(filters, signals):
    """
    Manually apply time-domain beamformer filters to mic signals.

    This is equivalent to what Beamformer.process(FD=False) does
    internally, but lets us process arbitrary signals through
    pre-computed filters without mutating the Beamformer object.

    Parameters
    ----------
    filters : np.ndarray, shape (M, Lg)
        Time-domain FIR filters, one per microphone.
    signals : np.ndarray, shape (M, n_samples)
        Microphone signals to filter.

    Returns
    -------
    np.ndarray, shape (n_samples + Lg - 1,)
        Sum of per-channel convolutions (beamformed output).
    """
    M = filters.shape[0]
    output = None
    for m in range(M):
        filtered = fftconvolve(signals[m], filters[m])
        if output is None:
            output = filtered
        else:
            min_len = min(len(output), len(filtered))
            output = output[:min_len] + filtered[:min_len]
    return output


# ──────────────────────────────────────────────────────────────────────────────
# Core Analysis Pipeline
# ──────────────────────────────────────────────────────────────────────────────

class BeamformingSNRAnalyzer:
    """
    Main analysis class: room simulation, DOA/TDOA, beamforming, SNR.
    """

    def __init__(self, args):
        self.args = args
        self.fs = args.fs
        self.c = 343.0
        self.nfft = args.nfft
        self.room_dim = [args.room_x, args.room_y, args.room_z]
        self.rt60 = args.rt60
        self.max_order = args.max_order
        self.sigma2_n = args.sigma2_n

        self.target_pos = [args.target_x, args.target_y, args.target_z]
        self.noise_pos = [args.noise_x, args.noise_y, args.noise_z]

        self.mic_center = np.array([args.mic_x, args.mic_y, args.mic_z])
        self.n_mics = args.n_mics
        self.mic_radius = args.mic_radius

        self.results = {}

    # ── Step 1: Load Audio ────────────────────────────────────────────────

    def load_audio(self):
        print("\n" + "=" * 70)
        print("STEP 1: Loading Audio Files")
        print("=" * 70)

        self.target_signal = load_wav(self.args.target, self.fs)
        print(f"  Target : {self.args.target}  "
              f"({len(self.target_signal)} samples, "
              f"{len(self.target_signal)/self.fs:.2f}s)")

        self.noise_signal = load_wav(self.args.noise, self.fs)
        print(f"  Noise  : {self.args.noise}  "
              f"({len(self.noise_signal)} samples, "
              f"{len(self.noise_signal)/self.fs:.2f}s)")

        self.target_signal, self.noise_signal = match_lengths(
            self.target_signal, self.noise_signal
        )
        print(f"  Matched length: {len(self.target_signal)} samples "
              f"({len(self.target_signal)/self.fs:.2f}s)")

    # ── Step 2: Build Microphone Array ────────────────────────────────────

    def build_mic_array(self):
        print("\n" + "=" * 70)
        print("STEP 2: Building Microphone Array")
        print("=" * 70)

        mic_xy = pra.circular_2D_array(
            center=self.mic_center[:2],
            M=self.n_mics,
            phi0=0,
            radius=self.mic_radius,
        )
        mic_z = np.full((1, self.n_mics), self.mic_center[2])
        self.mic_positions = np.vstack([mic_xy, mic_z])

        print(f"  Array type     : Circular")
        print(f"  Num microphones: {self.n_mics}")
        print(f"  Radius         : {self.mic_radius*100:.3f} cm")
        print(f"  Center         : ({self.mic_center[0]:.3f}, "
              f"{self.mic_center[1]:.2f}, {self.mic_center[2]:.3f}) m")

        for i in range(self.n_mics):
            print(f"    Mic {i}: ({self.mic_positions[0, i]:.3f}, "
                  f"{self.mic_positions[1, i]:.3f}, "
                  f"{self.mic_positions[2, i]:.3f})")

    # ── Step 3: Simulate Room ─────────────────────────────────────────────

    def simulate_rooms(self):
        """
        Run separate simulations to isolate target and noise components.
        We need the individual components to compute SNR after beamforming.
        """
        print("\n" + "=" * 70)
        print("STEP 3: Simulating Room Acoustics")
        print("=" * 70)
        print(f"  Room dimensions: {self.room_dim[0]}m x "
              f"{self.room_dim[1]}m x {self.room_dim[2]}m")
        print(f"  RT60           : {self.rt60}s")
        print(f"  Target position: {self.target_pos}")
        print(f"  Noise position : {self.noise_pos}")

        e_absorption, max_ord = pra.inverse_sabine(self.rt60, self.room_dim)
        if self.max_order is not None:
            max_ord = min(max_ord, self.max_order)
        self.e_absorption = e_absorption
        self.max_ord = max_ord

        # ---- Target-only simulation ----
        print("\n  [3a] Simulating target-only room...")
        mic_array_t = pra.MicrophoneArray(self.mic_positions, self.fs)
        room_t = pra.ShoeBox(
            self.room_dim, fs=self.fs,
            materials=pra.Material(e_absorption), max_order=max_ord,
        )
        room_t.add_source(self.target_pos, signal=self.target_signal)
        room_t.add_microphone_array(mic_array_t)
        room_t.simulate()
        self.target_at_mics = room_t.mic_array.signals
        print(f"       Output shape: {self.target_at_mics.shape}")

        # ---- Noise-only simulation ----
        print("  [3b] Simulating noise-only room...")
        mic_array_n = pra.MicrophoneArray(self.mic_positions, self.fs)
        room_n = pra.ShoeBox(
            self.room_dim, fs=self.fs,
            materials=pra.Material(e_absorption), max_order=max_ord,
        )
        room_n.add_source(self.noise_pos, signal=self.noise_signal)
        room_n.add_microphone_array(mic_array_n)
        room_n.simulate()
        self.noise_at_mics = room_n.mic_array.signals
        print(f"       Output shape: {self.noise_at_mics.shape}")

        # ---- Match output lengths ----
        min_len = min(self.target_at_mics.shape[1], self.noise_at_mics.shape[1])
        self.target_at_mics = self.target_at_mics[:, :min_len]
        self.noise_at_mics = self.noise_at_mics[:, :min_len]

        # ---- Combined signal ----
        self.combined_at_mics = self.target_at_mics + self.noise_at_mics
        print(f"\n  Combined signal shape: {self.combined_at_mics.shape}")

    # ── Step 4: SNR Without Beamforming ───────────────────────────────────

    def compute_raw_snr(self):
        print("\n" + "=" * 70)
        print("STEP 4: SNR Without Beamforming (Per-Microphone)")
        print("=" * 70)

        snr_per_mic = []
        for i in range(self.n_mics):
            snr = compute_snr(self.target_at_mics[i], self.noise_at_mics[i])
            snr_per_mic.append(snr)
            print(f"  Mic {i}: SNR = {snr:+.2f} dB")

        self.snr_per_mic = np.array(snr_per_mic)
        self.snr_raw_avg = np.mean(self.snr_per_mic)
        self.snr_raw_ref = self.snr_per_mic[0]
        print(f"\n  Average SNR across mics : {self.snr_raw_avg:+.2f} dB")
        print(f"  Reference mic (0) SNR  : {self.snr_raw_ref:+.2f} dB")

        self.results['snr_raw_per_mic'] = self.snr_per_mic
        self.results['snr_raw_avg'] = self.snr_raw_avg

    # ── Step 5: DOA Estimation ────────────────────────────────────────────

    def estimate_doa(self):
        print("\n" + "=" * 70)
        print("STEP 5: Direction of Arrival (DOA) Estimation")
        print("=" * 70)

        target_vec = np.array(self.target_pos[:2]) - self.mic_center[:2]
        noise_vec = np.array(self.noise_pos[:2]) - self.mic_center[:2]

        self.true_target_azimuth = np.arctan2(target_vec[1], target_vec[0])
        self.true_noise_azimuth = np.arctan2(noise_vec[1], noise_vec[0])

        if self.true_target_azimuth < 0:
            self.true_target_azimuth += 2 * np.pi
        if self.true_noise_azimuth < 0:
            self.true_noise_azimuth += 2 * np.pi

        print(f"  Ground-truth target DOA : "
              f"{np.degrees(self.true_target_azimuth):.1f} deg")
        print(f"  Ground-truth noise DOA  : "
              f"{np.degrees(self.true_noise_azimuth):.1f} deg")

        X = pra.transform.stft.analysis(
            self.combined_at_mics.T, self.nfft, self.nfft // 2
        )
        X = X.transpose([2, 1, 0])

        freq_range = [self.args.freq_lo, self.args.freq_hi]
        mic_locs_2d = self.mic_positions[:2, :]

        algo_names = ['SRP', 'MUSIC']
        self.doa_results = {}

        for algo_name in algo_names:
            print(f"\n  -- {algo_name} --")
            doa = pra.doa.algorithms[algo_name](
                L=mic_locs_2d,
                fs=self.fs,
                nfft=self.nfft,
                c=self.c,
                num_src=2,
            )
            doa.locate_sources(X, freq_range=freq_range)

            recovered = doa.azimuth_recon % (2 * np.pi)

            print(f"    Recovered azimuths: "
                  f"{[f'{np.degrees(a):.1f} deg' for a in recovered]}")

            errors_target = [
                min(abs(a - self.true_target_azimuth),
                    2 * np.pi - abs(a - self.true_target_azimuth))
                for a in recovered
            ]
            best_target_idx = np.argmin(errors_target)
            target_est = recovered[best_target_idx]
            target_err = np.degrees(errors_target[best_target_idx])

            errors_noise = [
                min(abs(a - self.true_noise_azimuth),
                    2 * np.pi - abs(a - self.true_noise_azimuth))
                for a in recovered
            ]
            best_noise_idx = np.argmin(errors_noise)
            noise_est = recovered[best_noise_idx]
            noise_err = np.degrees(errors_noise[best_noise_idx])

            print(f"    Target DOA estimate : "
                  f"{np.degrees(target_est):.1f} deg (error: {target_err:.1f} deg)")
            print(f"    Noise DOA estimate  : "
                  f"{np.degrees(noise_est):.1f} deg (error: {noise_err:.1f} deg)")

            self.doa_results[algo_name] = {
                'recovered': recovered,
                'target_est': target_est,
                'target_err': target_err,
                'noise_est': noise_est,
                'noise_err': noise_err,
                'spatial_spectrum': doa.grid.values.copy(),
                'grid_azimuth': doa.grid.azimuth.copy(),
            }

        self.results['doa'] = self.doa_results

    # ── Step 6: TDOA Estimation ───────────────────────────────────────────

    def estimate_tdoa(self):
        print("\n" + "=" * 70)
        print("STEP 6: Time Difference of Arrival (TDOA) via GCC-PHAT")
        print("=" * 70)

        ref_mic = 0
        target_pos = np.array(self.target_pos)
        mic_pos_3d = self.mic_positions.T

        self.tdoa_values = []
        self.gcc_peaks = []
        self.gcc_lags_list = []
        self.gcc_cc_list = []

        print(f"\n  {'Pair':<12} {'TDOA (ms)':<14} {'GCC Peak':<12} "
              f"{'Theoretical (ms)':<18} {'Error (ms)':<12}")
        print("  " + "-" * 68)

        for i in range(1, self.n_mics):
            tau, cc_peak, lags, cc = gcc_phat(
                self.combined_at_mics[ref_mic],
                self.combined_at_mics[i],
                fs=self.fs,
                interp=4,
            )

            # Cross-check with pyroomacoustics (returns single float)
            tau_pra = float(pra.experimental.localization.tdoa(
                self.combined_at_mics[ref_mic],
                self.combined_at_mics[i],
                interp=4, fs=self.fs, phat=True,
            ))

            tdoa_ms = tau * 1000.0
            tdoa_pra_ms = tau_pra * 1000.0

            dist_ref = np.linalg.norm(target_pos - mic_pos_3d[ref_mic])
            dist_i = np.linalg.norm(target_pos - mic_pos_3d[i])
            theoretical_tdoa_s = (dist_i - dist_ref) / self.c
            theoretical_tdoa_ms = theoretical_tdoa_s * 1000.0

            error_ms = abs(tdoa_ms - theoretical_tdoa_ms)

            print(f"  Mic 0-{i:<5} {tdoa_ms:>+10.4f}     {cc_peak:>8.4f}   "
                  f"{theoretical_tdoa_ms:>+14.4f}     {error_ms:>8.4f}")

            if abs(tdoa_ms - tdoa_pra_ms) > 0.01:
                print(f"           (pra.tdoa: {tdoa_pra_ms:+.4f} ms -- "
                      f"delta: {abs(tdoa_ms - tdoa_pra_ms):.4f} ms)")

            self.tdoa_values.append(tau)
            self.gcc_peaks.append(cc_peak)
            self.gcc_lags_list.append(lags)
            self.gcc_cc_list.append(cc)

        self.results['tdoa'] = self.tdoa_values

    # ── Step 7: Beamforming & SNR ─────────────────────────────────────────

    def apply_beamforming(self):
        """
        Apply DAS and MVDR beamforming and measure output SNR.

        Architecture (matching the official pyroomacoustics pattern):
        ─────────────────────────────────────────────────────────────
        1. Create ONE room with the relevant sources + a Beamformer.
        2. Simulate the room  ->  signals are recorded into mics.signals.
        3. Compute weights/filters on that beamformer instance.
        4. Extract the filters (time-domain FIR per microphone).
        5. Apply those filters to separately-recorded target-only and
           noise-only mic signals to get individual beamformed outputs.
        6. Compute SNR from the separated beamformed components.

        Key API details:
        - rake_delay_and_sum_weights() sets mics.weights (freq domain).
          Call mics.filters_from_weights() to convert to time domain.
        - rake_mvdr_filters() sets mics.filters (time domain) directly.
          Requires R_n = sigma2_n * np.eye(M * Lg).
        - mics.process(FD=False) uses mics.filters on mics.signals.
        """
        print("\n" + "=" * 70)
        print("STEP 7: Beamforming & SNR Measurement")
        print("=" * 70)

        Lg_t = 0.100                        # filter length in seconds
        Lg = int(np.ceil(Lg_t * self.fs))   # filter length in samples
        N = self.nfft

        beamformers = {}

        # ────────────────────────────────────────────────────────────────
        # 7a. Delay-and-Sum (DAS) Beamforming
        # ────────────────────────────────────────────────────────────────
        print("\n  -- Delay-and-Sum (DAS) Beamformer --")

        # Build room with target source + Beamformer
        mics_das = pra.Beamformer(self.mic_positions, self.fs, N=N, Lg=Lg)
        room_das = pra.ShoeBox(
            self.room_dim, fs=self.fs,
            materials=pra.Material(self.e_absorption),
            max_order=self.max_ord,
        )
        room_das.add_source(self.target_pos, signal=self.target_signal)
        room_das.add_microphone_array(mics_das)
        room_das.simulate()

        # Compute DAS weights (frequency domain) -> convert to TD filters
        mics_das.rake_delay_and_sum_weights(
            room_das.sources[0][:1]   # direct path image of target
        )
        mics_das.filters_from_weights()

        print(f"    Filter shape: {mics_das.filters.shape}  "
              f"(M={mics_das.M}, Lg={mics_das.Lg})")

        # Apply the DAS filters to target-only and noise-only signals
        target_das = apply_beamformer_filters(
            mics_das.filters, self.target_at_mics
        )
        noise_das = apply_beamformer_filters(
            mics_das.filters, self.noise_at_mics
        )

        snr_das = compute_snr(target_das, noise_das)
        print(f"    SNR after DAS beamforming : {snr_das:+.2f} dB")
        print(f"    SNR improvement (vs ref)  : "
              f"{snr_das - self.snr_raw_ref:+.2f} dB")

        beamformers['DAS'] = {
            'target_out': target_das,
            'noise_out': noise_das,
            'snr': snr_das,
            'improvement': snr_das - self.snr_raw_ref,
        }

        # ────────────────────────────────────────────────────────────────
        # 7b. MVDR Beamforming
        #
        # Signature:
        #   rake_mvdr_filters(source, interferer, R_n, delay, epsilon)
        #
        # R_n is the noise covariance matrix (M*Lg x M*Lg).
        # Per the official example beamforming_time_domain.py:
        #   R_n = sigma2_n * np.eye(mics.Lg * mics.M)
        # ────────────────────────────────────────────────────────────────
        print("\n  -- MVDR (Minimum Variance Distortionless Response) --")

        mics_mvdr = pra.Beamformer(self.mic_positions, self.fs, N=N, Lg=Lg)

        # Build room with BOTH sources (needed for interferer images)
        room_mvdr = pra.ShoeBox(
            self.room_dim, fs=self.fs,
            materials=pra.Material(self.e_absorption),
            max_order=self.max_ord,
        )
        room_mvdr.add_source(self.target_pos, signal=self.target_signal)
        room_mvdr.add_source(self.noise_pos, signal=self.noise_signal)
        room_mvdr.add_microphone_array(mics_mvdr)
        room_mvdr.simulate()

        # Build noise covariance matrix
        R_n = self.sigma2_n * np.eye(mics_mvdr.Lg * mics_mvdr.M)

        print(f"    R_n shape: ({mics_mvdr.Lg * mics_mvdr.M}, "
              f"{mics_mvdr.Lg * mics_mvdr.M})  "
              f"(M={mics_mvdr.M}, Lg={mics_mvdr.Lg})")
        print(f"    sigma2_n : {self.sigma2_n:.2e}")

        # Compute MVDR time-domain filters
        mics_mvdr.rake_mvdr_filters(
            room_mvdr.sources[0][:1],          # target  (direct path)
            room_mvdr.sources[1][:1],          # interferer (direct path)
            R_n,                               # noise covariance
            delay=0.050,                       # beamformer delay (seconds)
        )

        print(f"    Filter shape: {mics_mvdr.filters.shape}")

        # Apply the MVDR filters to target-only and noise-only signals
        target_mvdr = apply_beamformer_filters(
            mics_mvdr.filters, self.target_at_mics
        )
        noise_mvdr = apply_beamformer_filters(
            mics_mvdr.filters, self.noise_at_mics
        )

        snr_mvdr = compute_snr(target_mvdr, noise_mvdr)
        print(f"    SNR after MVDR beamforming: {snr_mvdr:+.2f} dB")
        print(f"    SNR improvement (vs ref)  : "
              f"{snr_mvdr - self.snr_raw_ref:+.2f} dB")

        beamformers['MVDR'] = {
            'target_out': target_mvdr,
            'noise_out': noise_mvdr,
            'snr': snr_mvdr,
            'improvement': snr_mvdr - self.snr_raw_ref,
        }

        self.beamformers = beamformers
        self.results['beamformers'] = {
            name: {'snr': bf['snr'], 'improvement': bf['improvement']}
            for name, bf in beamformers.items()
        }

    # ── Step 8: Summary ───────────────────────────────────────────────────

    def print_summary(self):
        print("\n" + "=" * 70)
        print("SUMMARY OF RESULTS")
        print("=" * 70)

        print(f"\n  Room: {self.room_dim[0]}m x {self.room_dim[1]}m x "
              f"{self.room_dim[2]}m  |  RT60: {self.rt60}s  |  fs: {self.fs} Hz")
        print(f"  Array: {self.n_mics} mics, circular, "
              f"radius={self.mic_radius*100:.1f}cm")

        print(f"\n  +---------------------------------------------------+")
        print(f"  |  SNR Comparison                                   |")
        print(f"  +---------------------------------------------------+")
        print(f"  |  No beamforming (ref mic 0) : "
              f"{self.snr_raw_ref:>+7.2f} dB           |")
        print(f"  |  No beamforming (avg)        : "
              f"{self.snr_raw_avg:>+7.2f} dB           |")
        for name, bf in self.beamformers.items():
            print(f"  |  {name:<31s}: {bf['snr']:>+7.2f} dB "
                  f"({bf['improvement']:>+.2f})  |")
        print(f"  +---------------------------------------------------+")

        print(f"\n  +---------------------------------------------------+")
        print(f"  |  DOA Results                                      |")
        print(f"  +---------------------------------------------------+")
        print(f"  |  True target azimuth : "
              f"{np.degrees(self.true_target_azimuth):>7.1f} deg              |")
        print(f"  |  True noise azimuth  : "
              f"{np.degrees(self.true_noise_azimuth):>7.1f} deg              |")
        for algo, res in self.doa_results.items():
            print(f"  |  {algo:<8s} target est : "
                  f"{np.degrees(res['target_est']):>7.1f} deg "
                  f"(err: {res['target_err']:>5.1f} deg)   |")
            print(f"  |  {algo:<8s} noise est  : "
                  f"{np.degrees(res['noise_est']):>7.1f} deg "
                  f"(err: {res['noise_err']:>5.1f} deg)   |")
        print(f"  +---------------------------------------------------+")

        print(f"\n  +---------------------------------------------------+")
        print(f"  |  TDOA Results (GCC-PHAT, ref=mic 0)               |")
        print(f"  +---------------------------------------------------+")
        for i, (tau, peak) in enumerate(zip(self.tdoa_values, self.gcc_peaks)):
            print(f"  |  Mic 0 -> Mic {i+1}: {tau*1000:>+8.4f} ms "
                  f"({tau*self.fs:>+8.2f} samp) peak={peak:.3f} |")
        print(f"  +---------------------------------------------------+")

    # ── Step 9: Visualization ─────────────────────────────────────────────

    def plot_results(self):
        print("\n" + "=" * 70)
        print("STEP 9: Generating Plots")
        print("=" * 70)

        fig = plt.figure(figsize=(20, 16))
        fig.suptitle('Beamforming SNR Analysis', fontsize=16, fontweight='bold')

        # ── Plot 1: Room layout ───────────────────────────────────────────
        ax1 = fig.add_subplot(3, 3, 1)
        ax1.set_title('Room Layout (Top View)')

        room_rect = plt.Rectangle(
            (0, 0), self.room_dim[0], self.room_dim[1],
            fill=False, edgecolor='black', linewidth=2
        )
        ax1.add_patch(room_rect)

        ax1.scatter(
            self.mic_positions[0, :], self.mic_positions[1, :],
            c='blue', marker='^', s=80, zorder=5, label='Microphones'
        )
        ax1.scatter(
            *self.target_pos[:2], c='green', marker='o',
            s=150, zorder=5, label='Target'
        )
        ax1.scatter(
            *self.noise_pos[:2], c='red', marker='s',
            s=150, zorder=5, label='Noise'
        )

        arrow_len = 0.8
        ax1.annotate(
            '', xy=(self.mic_center[0] + arrow_len * np.cos(self.true_target_azimuth),
                     self.mic_center[1] + arrow_len * np.sin(self.true_target_azimuth)),
            xytext=(self.mic_center[0], self.mic_center[1]),
            arrowprops=dict(arrowstyle='->', color='green', lw=2)
        )
        ax1.annotate(
            '', xy=(self.mic_center[0] + arrow_len * np.cos(self.true_noise_azimuth),
                     self.mic_center[1] + arrow_len * np.sin(self.true_noise_azimuth)),
            xytext=(self.mic_center[0], self.mic_center[1]),
            arrowprops=dict(arrowstyle='->', color='red', lw=2)
        )

        ax1.set_xlim(-0.3, self.room_dim[0] + 0.3)
        ax1.set_ylim(-0.3, self.room_dim[1] + 0.3)
        ax1.set_xlabel('x (m)')
        ax1.set_ylabel('y (m)')
        ax1.legend(fontsize=8)
        ax1.set_aspect('equal')
        ax1.grid(True, alpha=0.3)

        # ── Plot 2: SNR bar chart ─────────────────────────────────────────
        ax2 = fig.add_subplot(3, 3, 2)
        ax2.set_title('SNR Comparison')

        labels = ['No BF\n(ref mic)']
        values = [self.snr_raw_ref]
        colors = ['gray']

        for name, bf in self.beamformers.items():
            labels.append(name)
            values.append(bf['snr'])
            colors.append('steelblue' if name == 'DAS' else 'darkorange')

        bars = ax2.bar(labels, values, color=colors, edgecolor='black', width=0.5)
        ax2.set_ylabel('SNR (dB)')
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax2.grid(True, axis='y', alpha=0.3)

        for bar, val in zip(bars, values):
            ax2.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f'{val:.1f}', ha='center', va='bottom', fontweight='bold', fontsize=9
            )

        # ── Plot 3: Per-mic SNR ───────────────────────────────────────────
        ax3 = fig.add_subplot(3, 3, 3)
        ax3.set_title('Per-Microphone SNR (No Beamforming)')
        ax3.bar(
            range(self.n_mics), self.snr_per_mic,
            color='lightcoral', edgecolor='black'
        )
        ax3.set_xlabel('Microphone Index')
        ax3.set_ylabel('SNR (dB)')
        ax3.axhline(
            y=self.snr_raw_avg, color='blue', linestyle='--',
            label=f'Mean: {self.snr_raw_avg:.1f} dB'
        )
        ax3.legend(fontsize=8)
        ax3.grid(True, axis='y', alpha=0.3)

        # ── Plot 4 & 5: DOA spectra (polar) ──────────────────────────────
        for idx, (algo_name, res) in enumerate(self.doa_results.items()):
            ax = fig.add_subplot(3, 3, 4 + idx, polar=True)
            ax.set_title(f'{algo_name} DOA Spatial Spectrum', pad=15)

            theta = res['grid_azimuth']
            power = res['spatial_spectrum']
            power_norm = (power - power.min()) / (power.max() - power.min() + 1e-10)

            ax.plot(theta, power_norm, 'b-', linewidth=1.5)
            ax.fill(theta, power_norm, alpha=0.15, color='blue')

            ax.axvline(x=self.true_target_azimuth, color='green',
                       linestyle='--', linewidth=2, label='True Target')
            ax.axvline(x=self.true_noise_azimuth, color='red',
                       linestyle='--', linewidth=2, label='True Noise')
            for a in res['recovered']:
                ax.axvline(x=a, color='orange', linestyle=':',
                           linewidth=2, label=f'Est: {np.degrees(a):.0f} deg')
            ax.legend(fontsize=7, loc='upper right', bbox_to_anchor=(1.3, 1.1))

        # ── Plot 6: GCC-PHAT ─────────────────────────────────────────────
        ax6 = fig.add_subplot(3, 3, 6)
        ax6.set_title('GCC-PHAT Cross-Correlations')
        for i in range(len(self.gcc_lags_list)):
            lags_ms = self.gcc_lags_list[i] * 1000.0
            cc = self.gcc_cc_list[i]
            max_lag_ms = 2.0
            mask = np.abs(lags_ms) <= max_lag_ms
            ax6.plot(lags_ms[mask], np.abs(cc[mask]),
                     label=f'Mic 0-{i+1}', alpha=0.8)
        ax6.set_xlabel('Lag (ms)')
        ax6.set_ylabel('|GCC-PHAT|')
        ax6.legend(fontsize=7, ncol=2)
        ax6.grid(True, alpha=0.3)
        ax6.axvline(x=0, color='black', linewidth=0.5)

        # ── Plot 7: Raw signals ──────────────────────────────────────────
        ax7 = fig.add_subplot(3, 3, 7)
        ax7.set_title('Reference Mic Signal (No Beamforming)')
        n_plot = min(5000, self.combined_at_mics.shape[1])
        t_axis = np.arange(n_plot) / self.fs * 1000
        ax7.plot(t_axis, self.target_at_mics[0, :n_plot],
                 alpha=0.7, label='Target', color='green')
        ax7.plot(t_axis, self.noise_at_mics[0, :n_plot],
                 alpha=0.7, label='Noise', color='red')
        ax7.plot(t_axis, self.combined_at_mics[0, :n_plot],
                 alpha=0.5, label='Combined', color='gray')
        ax7.set_xlabel('Time (ms)')
        ax7.set_ylabel('Amplitude')
        ax7.legend(fontsize=8)
        ax7.grid(True, alpha=0.3)

        # ── Plot 8: DAS output ───────────────────────────────────────────
        ax8 = fig.add_subplot(3, 3, 8)
        ax8.set_title('DAS Beamformed Output')
        das_t = self.beamformers['DAS']['target_out']
        das_n = self.beamformers['DAS']['noise_out']
        n_plot2 = min(5000, len(das_t), len(das_n))
        t_axis2 = np.arange(n_plot2) / self.fs * 1000
        ax8.plot(t_axis2, das_t[:n_plot2],
                 alpha=0.7, label='Target', color='green')
        ax8.plot(t_axis2, das_n[:n_plot2],
                 alpha=0.7, label='Noise', color='red')
        ax8.set_xlabel('Time (ms)')
        ax8.set_ylabel('Amplitude')
        ax8.legend(fontsize=8)
        ax8.grid(True, alpha=0.3)

        # ── Plot 9: MVDR output ──────────────────────────────────────────
        ax9 = fig.add_subplot(3, 3, 9)
        ax9.set_title('MVDR Beamformed Output')
        mvdr_t = self.beamformers['MVDR']['target_out']
        mvdr_n = self.beamformers['MVDR']['noise_out']
        n_plot3 = min(5000, len(mvdr_t), len(mvdr_n))
        t_axis3 = np.arange(n_plot3) / self.fs * 1000
        ax9.plot(t_axis3, mvdr_t[:n_plot3],
                 alpha=0.7, label='Target', color='green')
        ax9.plot(t_axis3, mvdr_n[:n_plot3],
                 alpha=0.7, label='Noise', color='red')
        ax9.set_xlabel('Time (ms)')
        ax9.set_ylabel('Amplitude')
        ax9.legend(fontsize=8)
        ax9.grid(True, alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.96])

        output_path = os.path.join(self.args.output_dir, self.args.output_plot)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"  Plot saved to: {output_path}")
        if self.args.show_plot:
            plt.show()
        plt.close()

    # ── Step 10: Export Audio ─────────────────────────────────────────────

    def export_audio(self):
        print("\n" + "=" * 70)
        print("STEP 10: Exporting Audio")
        print("=" * 70)

        output_dir = self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        def save_wav(filename, signal, fs):
            sig = signal.copy()
            max_val = np.max(np.abs(sig))
            if max_val > 0:
                sig = sig / max_val * 0.95
            sig_int16 = (sig * 32767).astype(np.int16)
            path = os.path.join(output_dir, filename)
            wavfile.write(path, fs, sig_int16)
            print(f"  Saved: {path}")

        save_wav('ref_mic_combined.wav', self.combined_at_mics[0], self.fs)
        save_wav('ref_mic_target_only.wav', self.target_at_mics[0], self.fs)
        save_wav('ref_mic_noise_only.wav', self.noise_at_mics[0], self.fs)

        for name, bf in self.beamformers.items():
            min_len = min(len(bf['target_out']), len(bf['noise_out']))
            combined_bf = bf['target_out'][:min_len] + bf['noise_out'][:min_len]
            save_wav(f'{name.lower()}_beamformed_combined.wav', combined_bf, self.fs)
            save_wav(f'{name.lower()}_beamformed_target.wav', bf['target_out'], self.fs)
            save_wav(f'{name.lower()}_beamformed_noise.wav', bf['noise_out'], self.fs)

    # ── Run Pipeline ──────────────────────────────────────────────────────

    def run(self):
        print("\n" + "#" * 70)
        print("  BEAMFORMING SNR ANALYZER -- pyroomacoustics")
        print("#" * 70)

        self.load_audio()
        self.build_mic_array()
        self.simulate_rooms()
        self.compute_raw_snr()
        self.estimate_doa()
        self.estimate_tdoa()
        self.apply_beamforming()
        self.print_summary()
        self.plot_results()
        self.export_audio()

        print("\n" + "#" * 70)
        print("  ANALYSIS COMPLETE")
        print("#" * 70 + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description='Beamforming SNR Analyzer using pyroomacoustics',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    p.add_argument('--target', '-t', type=str, required=True,
                   help='Path to target signal WAV file')
    p.add_argument('--noise', '-n', type=str, required=True,
                   help='Path to noise signal WAV file')

    p.add_argument('--room-x', type=float, default=8.0)
    p.add_argument('--room-y', type=float, default=6.0)
    p.add_argument('--room-z', type=float, default=3.0)
    p.add_argument('--rt60', type=float, default=0.3)
    p.add_argument('--max-order', type=int, default=None)

    p.add_argument('--target-x', type=float, default=2.0)
    p.add_argument('--target-y', type=float, default=3.5)
    p.add_argument('--target-z', type=float, default=1.5)
    p.add_argument('--noise-x', type=float, default=6.5)
    p.add_argument('--noise-y', type=float, default=4.5)
    p.add_argument('--noise-z', type=float, default=1.5)

    p.add_argument('--mic-x', type=float, default=4.0)
    p.add_argument('--mic-y', type=float, default=3.0)
    p.add_argument('--mic-z', type=float, default=1.5)
    p.add_argument('--n-mics', type=int, default=4)
    p.add_argument('--mic-radius', type=float, default=0.0355,
                   help='Mic array radius in meters (default: 3.55cm)')

    p.add_argument('--fs', type=int, default=16000)
    p.add_argument('--nfft', type=int, default=1024)
    p.add_argument('--freq-lo', type=float, default=300.0)
    p.add_argument('--freq-hi', type=float, default=3500.0)
    p.add_argument('--sigma2-n', type=float, default=5e-7,
                   help='Sensor noise variance for MVDR R_n matrix')

    p.add_argument('--output-dir', type=str, default='output')
    p.add_argument('--output-plot', type=str, default='beamforming_analysis.png')
    p.add_argument('--show-plot', action='store_true')

    return p.parse_args()


def main():
    warnings.filterwarnings('ignore', category=FutureWarning)
    args = parse_args()
    analyzer = BeamformingSNRAnalyzer(args)
    analyzer.run()


if __name__ == '__main__':
    main()