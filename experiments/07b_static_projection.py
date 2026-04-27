"""
Experiment 07b: Does oscillatory resonance actually help?

The pure oscillator reservoir (ablation_no_hebb) hits 48.2%. Is that from the
oscillatory dynamics (temporal frequency selectivity), or just from the random
W_in projections (random kitchen-sink features)?

This ablation replaces the oscillator dynamics with a static linear projection:
  x_i(t) = W_in[i] · u(t)   (no dynamics, just frame-by-frame projection)
  feature = mean(x²), last(x) — identical readout to the oscillator model

If accuracy ≈ 48.2%: the resonance adds nothing, it's just random projection.
If accuracy < 48.2%: the oscillatory dynamics are doing real work.

Also tests: mel-mean feature (just mean over time per mel band = 40-D),
as the "zero dynamics" baseline.
"""

import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler

from scripts.fsdd import load_split
from experiments.logmel_features import extract_logmel_batch
from models.wave_net import WaveNetwork

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS  = [0, 1, 2, 3, 4]
N      = 200

WAVE_KWARGS = dict(
    N=N, omega_lo=0.5, omega_hi=3.0, gamma=0.1,
    sigma_in=0.1, K=5, eta_hebb=0.005, eta_hom=0.1,
    target_act=0.1, w_decay=0.005, ridge_alpha=1.0,
    hebbian=False, homeostasis=False, random_coupling=False, tanh_units=False,
)


def load_data():
    X_tr, y_tr, _ = load_split("train")
    X_v,  y_v,  _ = load_split("val")
    X_te, y_te, _ = load_split("test")
    Xm_tr = torch.tensor(extract_logmel_batch(X_tr))
    Xm_v  = torch.tensor(extract_logmel_batch(X_v))
    Xm_te = torch.tensor(extract_logmel_batch(X_te))
    return (Xm_tr, y_tr, Xm_v, y_v, Xm_te, y_te)


def get_silence_mask(Xm):
    return (Xm.sum(-1) > 0)  # (B, T)


# ── Oscillator features (full dynamics) ──────────────────────────────────────

def osc_features(model, Xm, batch_size=128):
    loader = DataLoader(TensorDataset(Xm, torch.zeros(len(Xm))),
                        batch_size=batch_size, shuffle=False)
    feats = []
    for Xm_b, _ in loader:
        states, mask = model.forward(Xm_b.to(DEVICE))
        feats.append(model.get_features(states, mask))
    return np.concatenate(feats)


# ── Static projection features (no dynamics) ─────────────────────────────────

def static_proj_features(W_in, Xm):
    """
    x_i(t) = W_in[i] · u(t)  — no oscillator, just frame-by-frame linear map.
    Features: [mean(x²), last(x)] over non-silent frames.
    Same shape as oscillator features: (B, 2N).
    """
    W = torch.tensor(W_in, device=DEVICE)  # (N, 40)
    mask = get_silence_mask(Xm)             # (B, T)
    B, T, n_mel = Xm.shape
    N = W.shape[0]
    out = torch.zeros(B, 2 * N)

    with torch.no_grad():
        for b in range(B):
            x_seq = Xm[b].to(DEVICE) @ W.T   # (T, N) — frame projections
            sp = x_seq[mask[b]]               # (n_speech, N)
            if len(sp) > 0:
                out[b, :N] = sp.pow(2).mean(0)
                out[b, N:] = sp[-1]
    return out.numpy()


# ── Mel-mean baseline (40-D, no temporal dynamics at all) ─────────────────────

def mel_mean_features(Xm):
    """Average mel frames over non-silent frames per clip. (B, 40)."""
    mask = get_silence_mask(Xm)
    B, T, _ = Xm.shape
    out = torch.zeros(B, Xm.shape[-1])
    for b in range(B):
        sp = Xm[b, mask[b]]
        if len(sp) > 0:
            out[b] = sp.mean(0)
    return out.numpy()


# ── Ridge eval ────────────────────────────────────────────────────────────────

def ridge_eval(tr_feat, y_tr, v_feat, y_v, te_feat, y_te, alpha=1.0):
    sc  = StandardScaler()
    clf = RidgeClassifier(alpha=alpha)
    clf.fit(sc.fit_transform(tr_feat), y_tr)
    val_acc  = (clf.predict(sc.transform(v_feat))  == y_v).mean()
    test_acc = (clf.predict(sc.transform(te_feat)) == y_te).mean()
    return float(val_acc), float(test_acc)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print(f"Device: {DEVICE}")
    print("Loading data...")
    Xm_tr, y_tr, Xm_v, y_v, Xm_te, y_te = load_data()

    results = {
        "oscillator":      {"val": [], "test": []},
        "static_proj":     {"val": [], "test": []},
        "mel_mean (40-D)": {"val": [], "test": []},
    }

    for seed in SEEDS:
        print(f"\nSeed {seed}:")
        torch.manual_seed(seed)
        np.random.seed(seed)

        # Full oscillator model
        model = WaveNetwork(seed=seed, **WAVE_KWARGS).to(DEVICE)
        tr_f  = osc_features(model, Xm_tr)
        v_f   = osc_features(model, Xm_v)
        te_f  = osc_features(model, Xm_te)
        va, ta = ridge_eval(tr_f, y_tr, v_f, y_v, te_f, y_te)
        results["oscillator"]["val"].append(va)
        results["oscillator"]["test"].append(ta)
        print(f"  oscillator      val={va:.4f}  test={ta:.4f}")

        # Static projection (same W_in, no dynamics)
        W_in = model.W_in.cpu().numpy()   # (N, 40)
        tr_f  = static_proj_features(W_in, Xm_tr)
        v_f   = static_proj_features(W_in, Xm_v)
        te_f  = static_proj_features(W_in, Xm_te)
        va, ta = ridge_eval(tr_f, y_tr, v_f, y_v, te_f, y_te)
        results["static_proj"]["val"].append(va)
        results["static_proj"]["test"].append(ta)
        print(f"  static_proj     val={va:.4f}  test={ta:.4f}")

        # Mel-mean (no dynamics, no projection diversity)
        tr_f  = mel_mean_features(Xm_tr)
        v_f   = mel_mean_features(Xm_v)
        te_f  = mel_mean_features(Xm_te)
        va, ta = ridge_eval(tr_f, y_tr, v_f, y_v, te_f, y_te)
        results["mel_mean (40-D)"]["val"].append(va)
        results["mel_mean (40-D)"]["test"].append(ta)
        print(f"  mel_mean (40-D) val={va:.4f}  test={ta:.4f}")

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Model':<22} {'test_acc':>10}  {'±':>6}  {'val_acc':>8}")
    print(f"  {'-'*22}  {'-'*8}  {'-'*6}  {'-'*8}")
    print(f"  {'[logreg_mel_pool]':<22} {'0.368':>10}  {'0.014':>6}")
    print(f"  {'[logreg_mel_flat]':<22} {'0.416':>10}  {'0.015':>6}")
    print(f"  {'[esn]':<22} {'0.352':>10}  {'0.068':>6}")
    print(f"  {'[cnn_1d]':<22} {'0.463':>10}  {'0.028':>6}")
    print(f"  {'[lstm]':<22} {'0.478':>10}  {'0.058':>6}")
    print(f"  {'[ablation_no_hebb]':<22} {'0.482':>10}  {'0.016':>6}  {'0.276':>8}")
    print()
    for name, r in results.items():
        tv = np.array(r["test"])
        vv = np.array(r["val"])
        print(f"  {name:<22} {tv.mean():>10.4f}  {tv.std(ddof=1):>6.4f}  {vv.mean():>8.4f}")


if __name__ == "__main__":
    main()
