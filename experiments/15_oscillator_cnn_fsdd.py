"""
Experiment 15: Oscillator+CNN readout on FSDD (generalization check).

Same architecture as Exp 12 (σ=50 Gaussian coupling, CNN readout on full
oscillator trajectories), applied to FSDD instead of Speech Commands.

Motivation: Exp 12 showed oscillator+CNN=90.1% on SC. Does this result
generalize to a different dataset? FSDD is smaller (2000 train), 10 classes,
speaker-independent. If oscillator+CNN significantly outperforms mel+CNN on
FSDD as well, the result is dataset-agnostic.

Reference points (FSDD):
  oscillator + Ridge (no coupling):     48.2% ± 1.6%  [Exp 06]
  oscillator + MLP (σ=50):             ~66%  (unstable) [Exp 09/11, extrapolated]
  CNN 1D on raw waveform:               46.3% ± 2.8%  [Exp 03]

Reference points (SC, for context):
  oscillator+CNN (σ=50, ~53k):          90.1% ± 0.2%  [Exp 12]
  mel+CNN (~53k):                       85.2% ± 0.5%  [Exp 13]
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
from datetime import datetime

from scripts.fsdd import load_split as fsdd_load
from experiments.logmel_features import extract_logmel_batch as fsdd_mel
from scripts.eval import save_result, append_to_results_log
from models.wave_net import WaveNetwork

DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS    = [0, 1, 2, 3, 4]
N        = 200
N_FRAMES = 98
N_CLASSES_FSDD = 10
SIGMA_IDX = 50

WAVE_KWARGS = dict(
    N=N, omega_lo=0.5, omega_hi=3.0, gamma=0.1,
    sigma_in=0.1, K=5, eta_hebb=0.005, eta_hom=0.1,
    target_act=0.1, w_decay=0.005, ridge_alpha=1.0,
    hebbian=False, homeostasis=False, random_coupling=False, tanh_units=False,
)

HYPOTHESIS = (
    "Does oscillator+CNN (90.1% on SC) generalize to FSDD? If yes, the result is "
    "dataset-agnostic — the oscillator temporal modulation representation is broadly "
    "useful, not SC-specific. Also provides a mel+CNN comparison point for FSDD."
)


def make_freq_neighbor_W_rec(N, sigma_idx, spectral_radius=0.5):
    idx  = np.arange(N)
    diff = (idx[:, None] - idx[None, :]).astype(np.float32)
    W    = np.exp(-diff ** 2 / (2 * sigma_idx ** 2))
    np.fill_diagonal(W, 0.0)
    sr = np.max(np.abs(np.linalg.eigvals(W)))
    if sr > 0:
        W *= spectral_radius / sr
    return torch.tensor(W)


class OscillatorCNN(nn.Module):
    """Same architecture as Exp 12, adjusted for 10 FSDD classes."""
    def __init__(self, n_osc=200, n_classes=10, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_osc, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),

            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x)

    def param_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def extract_trajectories_batch(osc_model, Xm_batch):
    with torch.no_grad():
        states, _ = osc_model.forward(Xm_batch.to(DEVICE))  # (B, T, N)
    return states.permute(0, 2, 1)  # (B, N, T)


def train_osc_cnn(osc_model, Xm_tr, y_tr, Xm_v, y_v, Xm_te, y_te,
                  seed, max_epochs=150, patience=20, batch_size=64):
    torch.manual_seed(seed)

    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    y_v_t  = torch.tensor(y_v,  dtype=torch.long)
    y_te_t = torch.tensor(y_te, dtype=torch.long)

    tr_ld = DataLoader(TensorDataset(Xm_tr, y_tr_t), batch_size=batch_size,
                       shuffle=True, drop_last=False)
    v_ld  = DataLoader(TensorDataset(Xm_v,  y_v_t),  batch_size=batch_size,
                       shuffle=False)
    te_ld = DataLoader(TensorDataset(Xm_te, y_te_t), batch_size=batch_size,
                       shuffle=False)

    cnn     = OscillatorCNN(n_osc=N, n_classes=N_CLASSES_FSDD).to(DEVICE)
    opt     = torch.optim.Adam(cnn.parameters(), lr=1e-3, weight_decay=1e-4)
    sched   = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=7,
                                                          factor=0.5, min_lr=1e-5)
    loss_fn = nn.CrossEntropyLoss()

    best_val, best_state, patience_cnt = -1.0, None, 0

    for epoch in range(1, max_epochs + 1):
        cnn.train()
        for Xm_b, yb in tr_ld:
            traj = extract_trajectories_batch(osc_model, Xm_b)
            opt.zero_grad()
            loss_fn(cnn(traj), yb.to(DEVICE)).backward()
            opt.step()

        cnn.eval()
        correct = total = 0
        with torch.no_grad():
            for Xm_b, yb in v_ld:
                traj = extract_trajectories_batch(osc_model, Xm_b)
                correct += (cnn(traj).argmax(1).cpu() == yb).sum().item()
                total   += len(yb)
        val_acc = correct / total
        sched.step(1 - val_acc)

        if val_acc > best_val:
            best_val     = val_acc
            best_state   = {k: v.clone() for k, v in cnn.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                break

        if epoch % 10 == 0:
            print(f"    ep {epoch:3d}: val={val_acc:.4f}  best={best_val:.4f}")

    cnn.load_state_dict(best_state)
    cnn.eval()
    correct = total = 0
    with torch.no_grad():
        for Xm_b, yb in te_ld:
            traj = extract_trajectories_batch(osc_model, Xm_b)
            correct += (cnn(traj).argmax(1).cpu() == yb).sum().item()
            total   += len(yb)
    return float(best_val), float(correct / total), epoch


if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    dummy = OscillatorCNN()
    print(f"OscillatorCNN params (FSDD, 10 classes): {dummy.param_count():,}")

    print("\nLoading FSDD data...")
    X_tr, y_tr, _ = fsdd_load("train")
    X_v,  y_v,  _ = fsdd_load("val")
    X_te, y_te, _ = fsdd_load("test")
    print(f"  train {X_tr.shape}, val {X_v.shape}, test {X_te.shape}")

    print("Extracting mel features...")
    Xm_tr = torch.tensor(fsdd_mel(X_tr))
    Xm_v  = torch.tensor(fsdd_mel(X_v))
    Xm_te = torch.tensor(fsdd_mel(X_te))
    print(f"  mel shape: {Xm_tr.shape}")

    W_rec = make_freq_neighbor_W_rec(N, sigma_idx=SIGMA_IDX, spectral_radius=0.5)

    results = []
    for seed in SEEDS:
        print(f"\n  seed {seed}:")
        torch.manual_seed(seed); np.random.seed(seed)

        osc_model = WaveNetwork(seed=seed, **WAVE_KWARGS).to(DEVICE)
        osc_model.W_rec = W_rec.to(DEVICE)

        mv, mt, ep = train_osc_cnn(
            osc_model, Xm_tr, y_tr, Xm_v, y_v, Xm_te, y_te, seed=seed)
        results.append({"seed": seed, "val_acc": mv, "test_acc": mt,
                        "stopped_epoch": ep})
        print(f"    val={mv:.4f}  test={mt:.4f}  (ep {ep})")

    vals  = [r["val_acc"]  for r in results]
    tests = [r["test_acc"] for r in results]
    summary = {
        "name": "fsdd_oscillator_cnn",
        "val_acc_mean":  float(np.mean(vals)),
        "val_acc_std":   float(np.std(vals, ddof=1)),
        "test_acc_mean": float(np.mean(tests)),
        "test_acc_std":  float(np.std(tests, ddof=1)),
        "test_acc_min":  float(np.min(tests)),
        "test_acc_max":  float(np.max(tests)),
        "n_seeds":       len(results),
        "seed_results":  results,
        "timestamp":     datetime.now().isoformat(timespec="seconds"),
        "notes": (f"CNN readout on oscillator trajectories (B,{N},{N_FRAMES}). "
                  f"σ_idx={SIGMA_IDX} Gaussian coupling, SR=0.5. FSDD, 10 classes."),
    }
    save_result(summary)
    append_to_results_log(summary, hypothesis=HYPOTHESIS,
                          interpretation="(fill in after running)")

    print(f"\n{'='*60}")
    print(f"RESULT: {summary['test_acc_mean']:.4f} ± {summary['test_acc_std']:.4f}")
    print(f"vs oscillator+Ridge (FSDD):  48.2%  (Δ={summary['test_acc_mean']-0.4820:+.4f})")
    print(f"vs CNN 1D (FSDD):            46.3%  (Δ={summary['test_acc_mean']-0.4630:+.4f})")
