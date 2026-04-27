"""
Log-mel feature extraction for Speech Commands (16 kHz).

Parameters chosen to match the 10ms-hop frame rate of the FSDD mel extractor
so oscillator temporal-frequency interpretations carry over directly.

  SR=16000, win=400 (25ms), hop=160 (10ms), n_fft=512
  n_mel=40, f_max=8000 Hz
  N_FRAMES = (16000 - 400) // 160 + 1 = 98  — identical to FSDD
"""

import numpy as np

SR      = 16000
WIN_LEN = 400    # 25 ms
HOP     = 160    # 10 ms
N_FFT   = 512
N_MELS  = 40
F_MIN   = 0.0
F_MAX   = 8000.0
N_FRAMES = (SR - WIN_LEN) // HOP + 1   # = 98


def _mel_filterbank():
    """Return (N_MELS, N_FFT//2+1) mel filterbank matrix."""
    f_min_mel = 2595 * np.log10(1 + F_MIN / 700)
    f_max_mel = 2595 * np.log10(1 + F_MAX / 700)
    mel_points = np.linspace(f_min_mel, f_max_mel, N_MELS + 2)
    hz_points  = 700 * (10 ** (mel_points / 2595) - 1)
    bin_points = np.floor((N_FFT + 1) * hz_points / SR).astype(int)

    fb = np.zeros((N_MELS, N_FFT // 2 + 1), dtype=np.float32)
    for m in range(N_MELS):
        lo, ctr, hi = bin_points[m], bin_points[m + 1], bin_points[m + 2]
        for k in range(lo, ctr):
            if ctr > lo:
                fb[m, k] = (k - lo) / (ctr - lo)
        for k in range(ctr, hi):
            if hi > ctr:
                fb[m, k] = (hi - k) / (hi - ctr)
    return fb


_FB = _mel_filterbank()
_WINDOW = np.hanning(WIN_LEN).astype(np.float32)


def log_mel_frames(x: np.ndarray) -> np.ndarray:
    """(16000,) float32 → (98, 40) float32 log-mel spectrogram."""
    frames = np.stack([
        x[i * HOP: i * HOP + WIN_LEN] * _WINDOW
        for i in range(N_FRAMES)
    ])                                     # (98, 400)
    spec  = np.abs(np.fft.rfft(frames, n=N_FFT)) ** 2   # (98, 257)
    mel   = spec @ _FB.T                                  # (98, 40)
    return np.log1p(mel)


def extract_logmel_batch(X: np.ndarray) -> np.ndarray:
    """(n, 16000) → (n, 98, 40) float32."""
    return np.stack([log_mel_frames(x) for x in X]).astype(np.float32)
