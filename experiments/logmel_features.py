"""
Shared log-mel spectrogram extraction for experiments 02-05.

Same STFT parameters as 02_logreg_mel.py — keeps all baselines comparable.
"""
import numpy as np

SR       = 8000
WIN_LEN  = 200
HOP      = 80
N_FFT    = 256
N_MELS   = 40
F_MIN    = 0.0
F_MAX    = 4000.0

_WINDOW = np.hanning(WIN_LEN).astype(np.float32)


def _build_filterbank() -> np.ndarray:
    def hz_to_mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel_to_hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mel_pts = np.linspace(hz_to_mel(F_MIN), hz_to_mel(F_MAX), N_MELS + 2)
    hz_pts  = mel_to_hz(mel_pts)
    bins    = np.floor((N_FFT + 1) * hz_pts / SR).astype(int)
    fb = np.zeros((N_MELS, N_FFT // 2 + 1), dtype=np.float32)
    for m in range(1, N_MELS + 1):
        lo, ctr, hi = bins[m - 1], bins[m], bins[m + 1]
        if ctr > lo:
            fb[m - 1, lo:ctr] = (np.arange(lo, ctr) - lo) / (ctr - lo)
        if hi > ctr:
            fb[m - 1, ctr:hi] = (hi - np.arange(ctr, hi)) / (hi - ctr)
    return fb


_FB = _build_filterbank()

# Number of frames for a TARGET_LENGTH=8000 clip
N_FRAMES = (8000 - WIN_LEN) // HOP + 1   # = 98


def log_mel_frames(x: np.ndarray) -> np.ndarray:
    """(8000,) float32 → (N_FRAMES, N_MELS) log-mel spectrogram."""
    idx    = np.arange(WIN_LEN)[None, :] + HOP * np.arange(N_FRAMES)[:, None]
    frames = x[idx] * _WINDOW
    power  = np.abs(np.fft.rfft(frames, n=N_FFT)) ** 2
    mel    = power @ _FB.T
    return np.log1p(mel).astype(np.float32)


def extract_logmel_batch(X: np.ndarray) -> np.ndarray:
    """(n, 8000) → (n, N_FRAMES, N_MELS) float32."""
    return np.stack([log_mel_frames(x) for x in X])
