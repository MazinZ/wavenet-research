"""
Baseline 2: Multinomial logistic regression on log-mel-spectrogram features.

This is the MEANINGFUL LINEAR BASELINE. Moving from raw samples to a
spectrogram hands the model the time-frequency structure of speech —
exactly what the wave network would compute through its dynamics. If a
linear classifier on these hand-engineered features outperforms our wave
network, the wave network's representations aren't earning their cost.

Two variants:
  (a) logreg_mel_pool  — mean-pool over time → 40-D per clip.
      Tests whether gross spectral shape (vowel formants, fricative energy)
      is sufficient. Loses all temporal order.
  (b) logreg_mel_flat  — flatten time × mel → ~3840-D per clip.
      Preserves temporal structure but is still a linear model. This is
      the harder comparison for the wave net.

No librosa dependency: mel filterbank hand-rolled in ~50 lines of numpy.

STFT params (standard ASR recipe at 8kHz):
  window 25 ms = 200 samples, hop 10 ms = 80 samples, n_fft = 256,
  40 mel filters, 0–4000 Hz, log1p amplitude.
"""
import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

from scripts.eval import evaluate_model, save_result, append_to_results_log

# ── STFT / mel constants ────────────────────────────────────────────────────
SR       = 8000
WIN_LEN  = 200    # 25 ms
HOP      = 80     # 10 ms
N_FFT    = 256    # next power of 2 >= WIN_LEN
N_MELS   = 40
F_MIN    = 0.0
F_MAX    = 4000.0  # Nyquist for 8 kHz

_WINDOW = np.hanning(WIN_LEN).astype(np.float32)


def _mel_filterbank() -> np.ndarray:
    """Return (N_MELS, N_FFT//2+1) filterbank matrix."""
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mel_lo = hz_to_mel(F_MIN)
    mel_hi = hz_to_mel(F_MAX)
    mel_pts = np.linspace(mel_lo, mel_hi, N_MELS + 2)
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


_FB = _mel_filterbank()  # computed once at import


def log_mel(x: np.ndarray) -> np.ndarray:
    """(8000,) float32 → (n_frames, N_MELS) log-mel spectrogram."""
    n_frames = (len(x) - WIN_LEN) // HOP + 1
    idx = np.arange(WIN_LEN)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = x[idx] * _WINDOW                          # (n_frames, WIN_LEN)
    power  = np.abs(np.fft.rfft(frames, n=N_FFT)) ** 2 # (n_frames, N_FFT//2+1)
    mel    = power @ _FB.T                              # (n_frames, N_MELS)
    return np.log1p(mel).astype(np.float32)


def extract_pool(X: np.ndarray) -> np.ndarray:
    """Mean-pool over time → (n, N_MELS)."""
    return np.stack([log_mel(x).mean(axis=0) for x in X])


def extract_flat(X: np.ndarray) -> np.ndarray:
    """Flatten time×mel → (n, n_frames*N_MELS)."""
    return np.stack([log_mel(x).ravel() for x in X])


# ── Model class (shared for both variants) ─────────────────────────────────

class LogRegMel:
    ALPHA    = 1e-3
    MAX_ITER = 100

    def __init__(self, seed: int, extractor):
        self.seed      = seed
        self.extractor = extractor
        self.scaler    = None
        self.clf       = None

    def fit(self, X_train, y_train):
        Xf = self.extractor(X_train)
        self.scaler = StandardScaler()
        Xs = self.scaler.fit_transform(Xf)
        self.clf = SGDClassifier(
            loss="log_loss", alpha=self.ALPHA,
            max_iter=self.MAX_ITER, tol=1e-3,
            random_state=self.seed,
        )
        self.clf.fit(Xs, y_train)
        return self

    def predict(self, X):
        Xf = self.extractor(X)
        return self.clf.predict(self.scaler.transform(Xf))


# ── Experiment runners ──────────────────────────────────────────────────────

def run_variant(name: str, extractor, seeds, hypothesis, interpretation):
    def factory(seed):
        return LogRegMel(seed, extractor)
    def train_fn(model, X_train, y_train, X_val, y_val):
        return model.fit(X_train, y_train)
    def predict_fn(model, X):
        return model.predict(X)

    result = evaluate_model(
        name=name,
        factory=factory,
        train_fn=train_fn,
        predict_fn=predict_fn,
        seeds=seeds,
        notes=(
            f"Logistic regression on log-mel spectrogram ({name}). "
            f"STFT: win={WIN_LEN} ({WIN_LEN/SR*1000:.0f}ms), "
            f"hop={HOP} ({HOP/SR*1000:.0f}ms), n_fft={N_FFT}. "
            f"{N_MELS} mel filters {F_MIN:.0f}–{F_MAX:.0f} Hz, log1p amplitude. "
            f"SGDClassifier log_loss, alpha={LogRegMel.ALPHA}, "
            f"max_iter={LogRegMel.MAX_ITER}. "
            f"Speaker-independent split: train [jackson,nicolas,theo,yweweler], "
            f"val [george], test [lucas]."
        ),
    )
    save_result(result)
    append_to_results_log(result, hypothesis=hypothesis, interpretation=interpretation)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    print("\n" + "="*60)
    print("Variant (a): mean-pool over time → 40-D features")
    print("="*60)
    r_pool = run_variant(
        name="logreg_mel_pool",
        extractor=extract_pool,
        seeds=args.seeds,
        hypothesis=(
            "How much does log-mel spectral shape (averaged over time) help "
            "a linear classifier over raw waveform? Tests whether gross "
            "spectral content (vowel formants, fricative bands) is sufficient "
            "for digit identity, without any temporal ordering information."
        ),
        interpretation="(fill in after running)",
    )

    print("\n" + "="*60)
    print("Variant (b): flatten time×mel → ~3840-D features")
    print("="*60)
    r_flat = run_variant(
        name="logreg_mel_flat",
        extractor=extract_flat,
        seeds=args.seeds,
        hypothesis=(
            "How much does preserving temporal structure in log-mel features "
            "help a linear classifier? Flattening time×mel gives the model "
            "access to spectral trajectories (formant transitions, onset/offset "
            "timing) — the maximum a linear model can extract from a spectrogram."
        ),
        interpretation="(fill in after running)",
    )

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"  logreg_raw      test_acc ≈ 0.117 ± 0.008  (baseline 1)")
    print(f"  logreg_mel_pool test_acc = {r_pool['test_acc_mean']:.3f} ± {r_pool['test_acc_std']:.3f}")
    print(f"  logreg_mel_flat test_acc = {r_flat['test_acc_mean']:.3f} ± {r_flat['test_acc_std']:.3f}")
