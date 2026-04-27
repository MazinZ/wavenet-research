"""
Experiment 09: MLP readout on frozen oscillator features.

Tests whether the oscillator representation (400-D: mean x², last x) is richer
than Ridge can exploit. If a nonlinear readout closes the gap to CNN, the
bottleneck is the linear readout, not the oscillator physics.

Comparison:
  Ridge (41.4%) → oscillator + linear readout         [from Phase 3]
  MLP   (?)     → oscillator + nonlinear readout      [this experiment]
  CNN   (81.2%) → gradient-trained features + readout [from Phase 3]

Architecture: oscillator features (400-D) → MLP(512 → 256 → 35)
  BatchNorm + ReLU + Dropout(0.3) between layers.
  Adam lr=1e-3, weight_decay=1e-4, early stopping patience=15 on val_acc.

Also runs on FSDD (fast) for cross-dataset comparison.
"""

import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler
from datetime import datetime

from scripts.fsdd import load_split as fsdd_load
from scripts.speech_commands import load_split as sc_load, N_CLASSES as SC_CLASSES
from experiments.logmel_features import extract_logmel_batch as fsdd_mel
from experiments.sc_logmel_features import extract_logmel_batch as sc_mel
from scripts.eval import save_result, append_to_results_log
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

HYPOTHESES = {
    "sc_mlp_readout": (
        "Does a nonlinear MLP readout on frozen oscillator features close the gap "
        "to CNN (81.2%) beyond what Ridge achieves (41.4%)? "
        "If yes: the bottleneck is the linear readout, not the oscillator features. "
        "If no: the features themselves are the ceiling."
    ),
    "fsdd_mlp_readout": (
        "Does MLP readout improve over Ridge (48.2%) on FSDD oscillator features? "
        "On FSDD, Ridge was already at CNN parity — MLP might push higher."
    ),
}


# ── MLP ───────────────────────────────────────────────────────────────────────

class MLPReadout(nn.Module):
    def __init__(self, in_dim, n_classes, hidden=(512, 256), dropout=0.3):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(),
                       nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ── Feature extraction ────────────────────────────────────────────────────────

def extract_osc_features(model, Xm, batch_size=256):
    loader = DataLoader(TensorDataset(Xm, torch.zeros(len(Xm))),
                        batch_size=batch_size, shuffle=False)
    feats = []
    for Xm_b, _ in loader:
        states, mask = model.forward(Xm_b.to(DEVICE))
        feats.append(model.get_features(states, mask))
    return np.concatenate(feats)


# ── Training ──────────────────────────────────────────────────────────────────

def train_mlp(tr_feat, y_tr, v_feat, y_v, te_feat, y_te,
              n_classes, seed, max_epochs=100, patience=15):
    torch.manual_seed(seed)

    # Normalize features
    sc = StandardScaler()
    tr_f = torch.tensor(sc.fit_transform(tr_feat), dtype=torch.float32)
    v_f  = torch.tensor(sc.transform(v_feat),      dtype=torch.float32)
    te_f = torch.tensor(sc.transform(te_feat),     dtype=torch.float32)

    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    y_v_t  = torch.tensor(y_v,  dtype=torch.long)
    y_te_t = torch.tensor(y_te, dtype=torch.long)

    tr_ld = DataLoader(TensorDataset(tr_f, y_tr_t), batch_size=512,
                       shuffle=True, drop_last=False)
    v_ld  = DataLoader(TensorDataset(v_f, y_v_t),   batch_size=1024, shuffle=False)
    te_ld = DataLoader(TensorDataset(te_f, y_te_t), batch_size=1024, shuffle=False)

    model  = MLPReadout(tr_feat.shape[1], n_classes).to(DEVICE)
    opt    = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched  = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5,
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
            best_val  = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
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
    test_acc = correct / total
    return float(best_val), float(test_acc), epoch


def ridge_eval(tr_feat, y_tr, v_feat, y_v, te_feat, y_te, alpha=1.0):
    sc  = StandardScaler()
    clf = RidgeClassifier(alpha=alpha)
    clf.fit(sc.fit_transform(tr_feat), y_tr)
    va  = (clf.predict(sc.transform(v_feat))  == y_v).mean()
    ta  = (clf.predict(sc.transform(te_feat)) == y_te).mean()
    return float(va), float(ta)


# ── Dataset runners ───────────────────────────────────────────────────────────

def run_dataset(dataset_name, load_fn, mel_fn, n_classes, seeds):
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}  ({n_classes} classes)")
    print(f"{'='*60}")

    print("Loading data...")
    X_tr, y_tr, _ = load_fn("train")
    X_v,  y_v,  _ = load_fn("val")
    X_te, y_te, _ = load_fn("test")
    print(f"  train {X_tr.shape}, val {X_v.shape}, test {X_te.shape}")

    print("Extracting mel features...")
    Xm_tr = torch.tensor(mel_fn(X_tr))
    Xm_v  = torch.tensor(mel_fn(X_v))
    Xm_te = torch.tensor(mel_fn(X_te))

    mlp_results   = []
    ridge_results = []

    for seed in seeds:
        print(f"\n  seed {seed}:")
        torch.manual_seed(seed); np.random.seed(seed)

        model = WaveNetwork(seed=seed, **WAVE_KWARGS).to(DEVICE)
        tr_f  = extract_osc_features(model, Xm_tr)
        v_f   = extract_osc_features(model, Xm_v)
        te_f  = extract_osc_features(model, Xm_te)

        # Ridge (sanity check / comparison)
        rv, rt = ridge_eval(tr_f, y_tr, v_f, y_v, te_f, y_te)
        ridge_results.append({"seed": seed, "val_acc": rv, "test_acc": rt})
        print(f"    Ridge:  val={rv:.4f}  test={rt:.4f}")

        # MLP
        mv, mt, ep = train_mlp(tr_f, y_tr, v_f, y_v, te_f, y_te,
                                n_classes=n_classes, seed=seed)
        mlp_results.append({"seed": seed, "val_acc": mv, "test_acc": mt,
                             "stopped_epoch": ep})
        print(f"    MLP:    val={mv:.4f}  test={mt:.4f}  (ep {ep})")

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

    ridge_summary = summarize(ridge_results)
    mlp_summary   = summarize(mlp_results)

    print(f"\n  {dataset_name} summary:")
    print(f"    Ridge: {ridge_summary['test_acc_mean']:.4f} ± {ridge_summary['test_acc_std']:.4f}")
    print(f"    MLP:   {mlp_summary['test_acc_mean']:.4f} ± {mlp_summary['test_acc_std']:.4f}")

    return ridge_summary, mlp_summary


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["sc", "fsdd"])
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()

    print(f"Device: {DEVICE}")
    print(f"MLP: 400 → 512 → 256 → n_classes  (BN+ReLU+Dropout0.3)")

    if "sc" in args.datasets:
        ridge_s, mlp_s = run_dataset(
            "Speech Commands", sc_load, sc_mel, SC_CLASSES, args.seeds)

        mlp_result = {"name": "sc_mlp_readout", **mlp_s,
                      "notes": f"MLP(512,256) readout on frozen oscillator features "
                               f"(N={N}, no coupling). BN+ReLU+Dropout(0.3). "
                               f"Adam lr=1e-3, wd=1e-4, patience=15. Speech Commands."}
        save_result(mlp_result)
        append_to_results_log(mlp_result, hypothesis=HYPOTHESES["sc_mlp_readout"],
                              interpretation="(fill in after running)")

    if "fsdd" in args.datasets:
        ridge_s, mlp_s = run_dataset(
            "FSDD", fsdd_load, fsdd_mel, 10, args.seeds)

        mlp_result = {"name": "fsdd_mlp_readout", **mlp_s,
                      "notes": f"MLP(512,256) readout on frozen oscillator features "
                               f"(N={N}, no coupling). BN+ReLU+Dropout(0.3). "
                               f"Adam lr=1e-3, wd=1e-4, patience=15. FSDD speaker-independent."}
        save_result(mlp_result)
        append_to_results_log(mlp_result, hypothesis=HYPOTHESES["fsdd_mlp_readout"],
                              interpretation="(fill in after running)")

    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"  Reference: Ridge (SC)=41.4%  CNN (SC)=81.2%  Ridge (FSDD)=48.2%  CNN (FSDD)=46.3%")
