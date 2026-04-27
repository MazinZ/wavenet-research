"""
Experiment 11: Frequency-neighbor coupling on oscillators.

Hebbian coupling (Exp 02) hurt because it mixed frequency channels — destroying the
spectral independence that is the oscillator's advantage. The fix: couple only nearby
oscillators via a Gaussian kernel on oscillator-index distance (analogous to tonotopic
organization in auditory cortex). Keep W_rec fixed (no Hebbian updates).

Hypothesis: structured within-band coupling preserves frequency-channel independence
at distance while allowing oscillators at similar resonant frequencies to share
information, potentially improving the representation beyond the uncoupled baseline.

Compares three coupling bandwidths (σ_idx = 5, 20, 50 oscillator indices):
  σ=5  → narrow (~0.06 oct): tightest coupling, most independence preserved
  σ=20 → medium (~0.26 oct): roughly 1/4 octave — physiologically motivated
  σ=50 → broad  (~0.64 oct): ~2/3 octave coupling bandwidth

Reference (Exp 09):
  no coupling + Ridge: 41.4% ± 0.4%
  no coupling + MLP:   64.1% ± 0.3%
  CNN (gradient):      81.2% ± 0.8%
"""

import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from datetime import datetime

from sklearn.linear_model import RidgeClassifier
import torch.nn as nn
from scripts.speech_commands import load_split as sc_load, N_CLASSES
from experiments.sc_logmel_features import extract_logmel_batch as sc_mel
from scripts.eval import save_result, append_to_results_log
from models.wave_net import WaveNetwork

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS  = [0, 1, 2, 3, 4]
N      = 200
SPECTRAL_RADIUS = 0.5

WAVE_KWARGS = dict(
    N=N, omega_lo=0.5, omega_hi=3.0, gamma=0.1,
    sigma_in=0.1, K=5, eta_hebb=0.005, eta_hom=0.1,
    target_act=0.1, w_decay=0.005, ridge_alpha=1.0,
    hebbian=False, homeostasis=False, random_coupling=False, tanh_units=False,
)

SIGMA_VALUES = [5, 20, 50, 100, 200]

HYPOTHESES = {
    5:   ("Does narrow frequency-neighbor coupling (σ=5 idx, ~0.06 oct) improve on the "
          "uncoupled baseline (Ridge 41.4%, MLP 64.1%)? Nearest-neighbor sharing only."),
    20:  ("Does medium frequency-neighbor coupling (σ=20 idx, ~0.26 oct) improve on the "
          "uncoupled baseline? Physiologically motivated bandwidth (~1/4 octave)."),
    50:  ("Does broad frequency-neighbor coupling (σ=50 idx, ~0.64 oct) improve on the "
          "uncoupled baseline? Allows information sharing across ~2/3 octave."),
    100: ("Does very broad coupling (σ=100 idx, ~1.3 oct) improve on σ=50 (MLP 66.8%)? "
          "Approaching near-global coupling."),
    200: ("Does near-uniform coupling (σ=200 idx, full range) further improve on σ=100? "
          "σ→∞ limit approaches all-to-all equal-weight coupling."),
}


class MLPReadout(nn.Module):
    def __init__(self, in_dim, n_classes, hidden=(512, 256), dropout=0.3):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(),
                       nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def ridge_eval(tr_feat, y_tr, v_feat, y_v, te_feat, y_te, alpha=1.0):
    sc  = StandardScaler()
    clf = RidgeClassifier(alpha=alpha)
    clf.fit(sc.fit_transform(tr_feat), y_tr)
    va  = (clf.predict(sc.transform(v_feat))  == y_v).mean()
    ta  = (clf.predict(sc.transform(te_feat)) == y_te).mean()
    return float(va), float(ta)


def train_mlp(tr_feat, y_tr, v_feat, y_v, te_feat, y_te,
              n_classes, seed, max_epochs=100, patience=15):
    torch.manual_seed(seed)
    sc    = StandardScaler()
    tr_f  = torch.tensor(sc.fit_transform(tr_feat), dtype=torch.float32)
    v_f   = torch.tensor(sc.transform(v_feat),      dtype=torch.float32)
    te_f  = torch.tensor(sc.transform(te_feat),     dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    y_v_t  = torch.tensor(y_v,  dtype=torch.long)
    y_te_t = torch.tensor(y_te, dtype=torch.long)
    tr_ld  = DataLoader(TensorDataset(tr_f, y_tr_t), batch_size=512,
                        shuffle=True, drop_last=False)
    v_ld   = DataLoader(TensorDataset(v_f,  y_v_t),  batch_size=1024, shuffle=False)
    te_ld  = DataLoader(TensorDataset(te_f, y_te_t), batch_size=1024, shuffle=False)
    model   = MLPReadout(tr_feat.shape[1], n_classes).to(DEVICE)
    opt     = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched   = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5,
                                                          factor=0.5, min_lr=1e-5)
    loss_fn = nn.CrossEntropyLoss()
    best_val, best_state, patience_cnt = -1.0, None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in tr_ld:
            opt.zero_grad()
            loss_fn(model(xb.to(DEVICE)), yb.to(DEVICE)).backward()
            opt.step()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in v_ld:
                correct += (model(xb.to(DEVICE)).argmax(1).cpu() == yb).sum().item()
                total   += len(yb)
        val_acc = correct / total
        sched.step(1 - val_acc)
        if val_acc > best_val:
            best_val, best_state, patience_cnt = val_acc, \
                {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in te_ld:
            correct += (model(xb.to(DEVICE)).argmax(1).cpu() == yb).sum().item()
            total   += len(yb)
    return float(best_val), float(correct / total), epoch


def make_freq_neighbor_W_rec(N, sigma_idx, spectral_radius=0.5):
    """Gaussian coupling kernel on oscillator-index distance, no self-coupling."""
    idx  = np.arange(N)
    diff = (idx[:, None] - idx[None, :]).astype(np.float32)
    W    = np.exp(-diff ** 2 / (2 * sigma_idx ** 2))
    np.fill_diagonal(W, 0.0)
    sr = np.max(np.abs(np.linalg.eigvals(W)))
    if sr > 0:
        W *= spectral_radius / sr
    return torch.tensor(W)


def extract_osc_features(model, Xm, batch_size=256):
    loader = DataLoader(TensorDataset(Xm, torch.zeros(len(Xm))),
                        batch_size=batch_size, shuffle=False)
    feats = []
    for Xm_b, _ in loader:
        states, mask = model.forward(Xm_b.to(DEVICE))
        feats.append(model.get_features(states, mask))
    return np.concatenate(feats)


def summarize(results):
    vals  = [r["val_acc"]  for r in results]
    tests = [r["test_acc"] for r in results]
    return {
        "val_acc_mean":  float(np.mean(vals)),
        "val_acc_std":   float(np.std(vals, ddof=1)),
        "test_acc_mean": float(np.mean(tests)),
        "test_acc_std":  float(np.std(tests, ddof=1)),
        "test_acc_min":  float(np.min(tests)),
        "test_acc_max":  float(np.max(tests)),
        "n_seeds":       len(results),
        "seed_results":  results,
        "timestamp":     datetime.now().isoformat(timespec="seconds"),
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--sigmas", nargs="+", type=int, default=SIGMA_VALUES)
    parser.add_argument("--seeds",  nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()

    print(f"Device: {DEVICE}")
    print(f"Freq-neighbor coupling: σ_idx ∈ {args.sigmas}, spectral_radius={SPECTRAL_RADIUS}")
    print(f"Reference: no-coupling Ridge=41.4%, MLP=64.1%  (Exp 09)")

    print("\nLoading SC data...")
    X_tr, y_tr, _ = sc_load("train")
    X_v,  y_v,  _ = sc_load("val")
    X_te, y_te, _ = sc_load("test")
    print(f"  train {X_tr.shape}, val {X_v.shape}, test {X_te.shape}")

    print("Extracting mel features...")
    Xm_tr = torch.tensor(sc_mel(X_tr))
    Xm_v  = torch.tensor(sc_mel(X_v))
    Xm_te = torch.tensor(sc_mel(X_te))

    for sigma in args.sigmas:
        oct_bw = sigma * (np.log2(47.7 / 8.0) / N)
        print(f"\n{'='*60}")
        print(f"σ_idx={sigma}  ({oct_bw:.2f} oct coupling bandwidth)")
        print(f"{'='*60}")

        W_rec = make_freq_neighbor_W_rec(N, sigma_idx=sigma,
                                         spectral_radius=SPECTRAL_RADIUS)
        sr_actual = np.max(np.abs(np.linalg.eigvals(W_rec.numpy())))
        print(f"  W_rec: spectral_radius={sr_actual:.3f}, "
              f"mean_off_diag={W_rec[W_rec != 0].mean():.4f}")

        ridge_results = []
        mlp_results   = []

        for seed in args.seeds:
            print(f"\n  seed {seed}:")
            torch.manual_seed(seed); np.random.seed(seed)

            model = WaveNetwork(seed=seed, **WAVE_KWARGS).to(DEVICE)
            model.W_rec = W_rec.to(DEVICE)          # inject freq-neighbor coupling

            tr_f  = extract_osc_features(model, Xm_tr)
            v_f   = extract_osc_features(model, Xm_v)
            te_f  = extract_osc_features(model, Xm_te)

            rv, rt = ridge_eval(tr_f, y_tr, v_f, y_v, te_f, y_te)
            ridge_results.append({"seed": seed, "val_acc": rv, "test_acc": rt})
            print(f"    Ridge:  val={rv:.4f}  test={rt:.4f}")

            mv, mt, ep = train_mlp(tr_f, y_tr, v_f, y_v, te_f, y_te,
                                    n_classes=N_CLASSES, seed=seed)
            mlp_results.append({"seed": seed, "val_acc": mv, "test_acc": mt,
                                 "stopped_epoch": ep})
            print(f"    MLP:    val={mv:.4f}  test={mt:.4f}  (ep {ep})")

        ridge_s = summarize(ridge_results)
        mlp_s   = summarize(mlp_results)
        print(f"\n  σ={sigma} summary:")
        print(f"    Ridge: {ridge_s['test_acc_mean']:.4f} ± {ridge_s['test_acc_std']:.4f}")
        print(f"    MLP:   {mlp_s['test_acc_mean']:.4f} ± {mlp_s['test_acc_std']:.4f}")
        print(f"    vs no-coupling: Ridge Δ={ridge_s['test_acc_mean']-0.4139:+.4f}  "
              f"MLP Δ={mlp_s['test_acc_mean']-0.6414:+.4f}")

        name = f"sc_freq_neighbor_sigma{sigma}"
        mlp_result = {
            "name": name, **mlp_s,
            "sigma_idx": sigma, "oct_bandwidth": round(oct_bw, 3),
            "spectral_radius": SPECTRAL_RADIUS,
            "notes": (f"Freq-neighbor coupling (σ_idx={sigma}, {oct_bw:.2f} oct, "
                      f"SR={SPECTRAL_RADIUS}). MLP(512,256)+BN+Dropout. SC."),
        }
        save_result(mlp_result)
        append_to_results_log(mlp_result, hypothesis=HYPOTHESES[sigma],
                              interpretation="(fill in after running)")

    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"  Reference: no-coupling Ridge=41.4%  MLP=64.1%  CNN=81.2%")
