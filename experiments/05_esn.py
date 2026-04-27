"""
Baseline 5: Echo State Network (ESN) on log-mel spectrogram frames.

THE KEY COMPARISON for the wave network. An ESN is a random recurrent
reservoir with a trained linear readout — structurally the closest existing
architecture. The wave network differs in two ways:
  (a) oscillator units instead of tanh/sigmoid point neurons
  (b) learned (Hebbian) couplings instead of fixed random ones

If the wave network can't beat the ESN, (a) and (b) together add nothing
and the project's core claim fails.

ESN recipe (standard Jaeger 2001 formulation):
  x[t] = (1-α)*x[t-1] + α*tanh(W_in * u[t] + W_res * x[t-1])

where:
  u[t]: input at time t (mel frame, 40-D)
  x[t]: reservoir state (N_RES-D)
  W_in: fixed random input weights (N_RES × 40), scaled by sigma_in
  W_res: fixed random sparse reservoir (N_RES × N_RES), scaled to spectral
         radius rho
  α: leaking rate (controls memory timescale)

Readout: Ridge regression on concatenated [mean(x), last(x)] state features.
         Ridge is exact and fast — no gradient issues.

State collection: mean over non-silent frames (same masking as LSTM).
We collect both mean and last-speech-frame states for the readout.

We sweep 4 hyperparameter combinations and pick by val_acc:
  rho ∈ {0.9, 0.99}  ×  alpha ∈ {0.3, 0.7}
Sweep is inside each seed to avoid test leakage.

~N_RES=500 reservoir units (comparable param count to other baselines via
the readout: 500*2*10 = 10k — the reservoir itself has no learned params).
"""
import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler

from scripts.eval import evaluate_model, save_result, append_to_results_log
from experiments.logmel_features import extract_logmel_batch

N_RES     = 500
SIGMA_IN  = 0.1    # input weight scale
SPARSITY  = 0.1    # fraction of nonzero reservoir connections

# Sweep grid — evaluated on val inside each seed
RHO_GRID   = [0.9, 0.99]
ALPHA_GRID = [0.3, 0.7]

RIDGE_ALPHA = 1.0  # L2 regularization for readout


def _build_reservoir(n_res: int, n_in: int, rho: float, seed: int):
    rng = np.random.RandomState(seed)
    W_in = rng.randn(n_res, n_in).astype(np.float32) * SIGMA_IN
    # Sparse random reservoir
    W_res = rng.randn(n_res, n_res).astype(np.float32)
    mask  = rng.rand(n_res, n_res) < SPARSITY
    W_res *= mask
    # Scale to desired spectral radius
    eigenvalues = np.linalg.eigvals(W_res)
    sr = np.max(np.abs(eigenvalues))
    if sr > 0:
        W_res = W_res * (rho / sr)
    return W_in, W_res


def run_reservoir(Xm: np.ndarray, W_in: np.ndarray, W_res: np.ndarray,
                  alpha: float) -> np.ndarray:
    """
    Xm: (n, T, 40) log-mel frames
    Returns: (n, N_RES*2) feature vector — [mean over speech, last speech frame]
    """
    n, T, _ = Xm.shape
    n_res = W_res.shape[0]
    features = np.zeros((n, n_res * 2), dtype=np.float32)

    for i, seq in enumerate(Xm):
        x = np.zeros(n_res, dtype=np.float32)
        speech_states = []
        for t in range(T):
            u = seq[t]
            x = (1 - alpha) * x + alpha * np.tanh(W_in @ u + W_res @ x)
            if u.sum() > 0:   # non-silent frame
                speech_states.append(x.copy())
        if speech_states:
            mean_state = np.mean(speech_states, axis=0)
            last_state = speech_states[-1]
        else:
            mean_state = x
            last_state = x
        features[i] = np.concatenate([mean_state, last_state])

    return features


class ESNWrapper:
    def __init__(self, seed):
        self.seed   = seed
        self.W_in   = None
        self.W_res  = None
        self.alpha  = None
        self.scaler = None
        self.clf    = None

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        rng = np.random.RandomState(self.seed)

        Xm_train = extract_logmel_batch(X_train)
        Xm_val   = extract_logmel_batch(X_val) if X_val is not None else None

        best_val_acc = -1.0
        best_cfg     = None

        for rho in RHO_GRID:
            W_in, W_res = _build_reservoir(N_RES, Xm_train.shape[2], rho, seed=self.seed)
            for alpha in ALPHA_GRID:
                Ftr = run_reservoir(Xm_train, W_in, W_res, alpha)
                scaler = StandardScaler()
                Ftr_s  = scaler.fit_transform(Ftr)
                clf = RidgeClassifier(alpha=RIDGE_ALPHA)
                clf.fit(Ftr_s, y_train)

                if Xm_val is not None:
                    Fv   = run_reservoir(Xm_val, W_in, W_res, alpha)
                    Fv_s = scaler.transform(Fv)
                    val_acc = (clf.predict(Fv_s) == y_val).mean()
                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_cfg = (rho, alpha, W_in, W_res, scaler, clf)

        if best_cfg is not None:
            rho, alpha, W_in, W_res, scaler, clf = best_cfg
            if self.seed == 0:
                print(f"  Best: rho={rho}, alpha={alpha}, val_acc={best_val_acc:.4f}")
        else:
            # No val set — just use last config
            rho, alpha = RHO_GRID[-1], ALPHA_GRID[-1]
            W_in, W_res = _build_reservoir(N_RES, Xm_train.shape[2], rho, seed=self.seed)
            Ftr = run_reservoir(Xm_train, W_in, W_res, alpha)
            scaler = StandardScaler()
            Ftr_s  = scaler.fit_transform(Ftr)
            clf = RidgeClassifier(alpha=RIDGE_ALPHA)
            clf.fit(Ftr_s, y_train)

        self.W_in, self.W_res = W_in, W_res
        self.alpha  = alpha
        self.scaler = scaler
        self.clf    = clf
        return self

    def predict(self, X):
        Xm = extract_logmel_batch(X)
        F  = run_reservoir(Xm, self.W_in, self.W_res, self.alpha)
        return self.clf.predict(self.scaler.transform(F))


def factory(seed):                        return ESNWrapper(seed)
def train_fn(m, Xtr, ytr, Xv, yv):       return m.fit(Xtr, ytr, Xv, yv)
def predict_fn(m, X):                     return m.predict(X)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    result = evaluate_model(
        name="esn",
        factory=factory,
        train_fn=train_fn,
        predict_fn=predict_fn,
        seeds=args.seeds,
        notes=(
            f"Echo State Network: random reservoir ({N_RES} tanh units, "
            f"sparsity={SPARSITY}, sigma_in={SIGMA_IN}) + Ridge readout "
            f"(alpha={RIDGE_ALPHA}) on log-mel frames. "
            f"State: [mean, last] over non-silent frames (2×{N_RES}={N_RES*2}-D). "
            f"Hyperparameter sweep: rho∈{RHO_GRID}, leaking_rate∈{ALPHA_GRID}, "
            f"selected by val_acc within each seed. "
            f"Speaker-independent split: train [jackson,nicolas,theo,yweweler], "
            f"val [george], test [lucas]."
        ),
    )
    save_result(result)
    append_to_results_log(
        result,
        hypothesis=(
            "Does a random recurrent reservoir (ESN) with a trained linear readout "
            "match or exceed gradient-trained sequential models? This is the closest "
            "existing architecture to the wave network. If the wave net can't beat "
            "this, wave structure + Hebbian learning adds nothing."
        ),
        interpretation="(fill in after running)",
    )
