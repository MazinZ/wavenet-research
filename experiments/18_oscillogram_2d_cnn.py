"""
Experiment 18: Deeper 2D CNN on oscillogram with SpecAugment.

Current Exp 12 uses a 1D CNN that convolves along time separately for each
oscillator frequency channel. This misses freq×time joint patterns — e.g.,
"energy sweeps from 10 Hz to 25 Hz over 200ms." A 2D CNN treats the oscillogram
as a (N_osc, T) image and can detect such patterns.

Also adds SpecAugment-style augmentation: randomly mask frequency bands and
time steps during training. Standard technique for speech, typically +2-3% on SC.

Architecture: ResNet-style 2D CNN, ~300k params.
Input: (B, 1, N_osc, T) = (B, 1, 200, 98) — oscillogram as single-channel image.
Oscillator: frozen, σ=50 (same as Exp 12).

Target: push from 90.1% (Exp 12) toward 93-95%.
"""

import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from datetime import datetime

from scripts.speech_commands import load_split as sc_load, N_CLASSES
from experiments.sc_logmel_features import extract_logmel_batch as sc_mel
from scripts.eval import save_result, append_to_results_log
from models.wave_net import WaveNetwork

DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS     = [0, 1, 2, 3, 4]
N         = 200
N_FRAMES  = 98
SIGMA_IDX = 50

WAVE_KWARGS = dict(
    N=N, omega_lo=0.5, omega_hi=3.0, gamma=0.1,
    sigma_in=0.1, K=5, eta_hebb=0.005, eta_hom=0.1,
    target_act=0.1, w_decay=0.005, ridge_alpha=1.0,
    hebbian=False, homeostasis=False, random_coupling=False, tanh_units=False,
)

HYPOTHESIS = (
    "Can a deeper 2D CNN on the oscillogram (detecting freq×time joint patterns) "
    "with SpecAugment augmentation push beyond Exp 12's 90.1%? Target: 93-95%."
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


# ── SpecAugment ───────────────────────────────────────────────────────────────

def spec_augment(x, freq_mask_prob=0.2, time_mask_prob=0.2,
                 max_freq_masks=2, max_time_masks=2):
    """
    x: (B, 1, N_osc, T) oscillogram
    Randomly masks frequency bands and time steps.
    """
    if not torch.is_grad_enabled():
        return x
    B, C, F, T = x.shape
    x = x.clone()
    max_f = int(F * freq_mask_prob)
    max_t = int(T * time_mask_prob)
    for b in range(B):
        for _ in range(max_freq_masks):
            if max_f > 0:
                f0 = torch.randint(0, F - max_f, (1,)).item()
                fw = torch.randint(0, max_f, (1,)).item()
                x[b, :, f0:f0+fw, :] = 0.0
        for _ in range(max_time_masks):
            if max_t > 0:
                t0 = torch.randint(0, T - max_t, (1,)).item()
                tw = torch.randint(0, max_t, (1,)).item()
                x[b, :, :, t0:t0+tw] = 0.0
    return x


# ── ResBlock ──────────────────────────────────────────────────────────────────

class ResBlock2d(nn.Module):
    def __init__(self, channels, kernel_size=3):
        super().__init__()
        p = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size, padding=p, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size, padding=p, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.block(x))


# ── 2D CNN on oscillogram ─────────────────────────────────────────────────────

class OscillogramCNN2d(nn.Module):
    """
    2D CNN on oscillogram (N_osc, T).
    Treats freq×time as a 2D image — can detect freq-time joint patterns.
    Input: (B, 1, N_osc, T) = (B, 1, 200, 98)
    """
    def __init__(self, n_classes=35, dropout=0.4):
        super().__init__()
        self.stem = nn.Sequential(
            # (B, 1, 200, 98) → (B, 32, 100, 49)
            nn.Conv2d(1, 32, kernel_size=(7, 3), padding=(3, 1), bias=False),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d((2, 2)),
        )
        self.stage1 = nn.Sequential(
            # (B, 32, 100, 49) → (B, 64, 50, 24)
            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=(1, 1), bias=False),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            ResBlock2d(64),
        )
        self.stage2 = nn.Sequential(
            # (B, 64, 50, 24) → (B, 128, 25, 12)
            nn.Conv2d(64, 128, kernel_size=(3, 3), padding=(1, 1), bias=False),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            ResBlock2d(128),
        )
        self.stage3 = nn.Sequential(
            # (B, 128, 25, 12) → (B, 256, 1, 1)
            nn.Conv2d(128, 256, kernel_size=(3, 3), padding=(1, 1), bias=False),
            nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.head(x)

    def param_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Oscillator trajectory extraction ─────────────────────────────────────────

def extract_all_trajectories(osc_model, Xm_all, batch_sz=512):
    """Pre-extract all oscillator trajectories → (B, 1, N_osc, T)."""
    n = Xm_all.shape[0]
    trajs = []
    for start in range(0, n, batch_sz):
        Xm_b = Xm_all[start:start+batch_sz].to(DEVICE)
        with torch.no_grad():
            states, _ = osc_model.forward(Xm_b)   # (B, T, N)
        traj = states.permute(0, 2, 1).unsqueeze(1).cpu()  # (B, 1, N, T)
        trajs.append(traj)
        if start % 20000 == 0:
            print(f"    extracted {start}/{n}...")
    return torch.cat(trajs, dim=0)


# ── Training ──────────────────────────────────────────────────────────────────

def train(Xosc_tr, y_tr, Xosc_v, y_v, Xosc_te, y_te,
          seed, max_epochs=120, patience=20, batch_size=256):
    torch.manual_seed(seed)

    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    y_v_t  = torch.tensor(y_v,  dtype=torch.long)
    y_te_t = torch.tensor(y_te, dtype=torch.long)

    tr_ld = DataLoader(TensorDataset(Xosc_tr, y_tr_t),
                       batch_size=batch_size, shuffle=True, drop_last=False)
    v_ld  = DataLoader(TensorDataset(Xosc_v, y_v_t),
                       batch_size=batch_size, shuffle=False)
    te_ld = DataLoader(TensorDataset(Xosc_te, y_te_t),
                       batch_size=batch_size, shuffle=False)

    model   = OscillogramCNN2d(n_classes=N_CLASSES).to(DEVICE)
    opt     = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs,
                                                           eta_min=1e-5)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_val, best_state, patience_cnt = -1.0, None, 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in tr_ld:
            xb = spec_augment(xb.to(DEVICE))
            opt.zero_grad()
            loss_fn(model(xb), yb.to(DEVICE)).backward()
            opt.step()
        sched.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in v_ld:
                correct += (model(xb.to(DEVICE)).argmax(1).cpu() == yb).sum().item()
                total   += len(yb)
        val_acc = correct / total

        if val_acc > best_val:
            best_val     = val_acc
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                break

        if epoch % 10 == 0:
            print(f"    ep {epoch:3d}: val={val_acc:.4f}  best={best_val:.4f}")

    model.load_state_dict(best_state)
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in te_ld:
            correct += (model(xb.to(DEVICE)).argmax(1).cpu() == yb).sum().item()
            total   += len(yb)
    return float(best_val), float(correct / total), epoch


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    dummy = OscillogramCNN2d()
    print(f"OscillogramCNN2d params: {dummy.param_count():,}")
    print(f"\nReference: Exp 12 (1D CNN, frozen osc): 90.1% ± 0.2%")

    print("\nLoading SC data...")
    X_tr, y_tr, _ = sc_load("train")
    X_v,  y_v,  _ = sc_load("val")
    X_te, y_te, _ = sc_load("test")

    print("Extracting mel features...")
    Xm_tr = torch.tensor(sc_mel(X_tr))
    Xm_v  = torch.tensor(sc_mel(X_v))
    Xm_te = torch.tensor(sc_mel(X_te))

    print("Building oscillator model (σ=50, frozen)...")
    W_rec = make_freq_neighbor_W_rec(N, sigma_idx=SIGMA_IDX)
    osc   = WaveNetwork(seed=0, **WAVE_KWARGS).to(DEVICE)
    osc.W_rec = W_rec.to(DEVICE)

    print("Pre-extracting oscillator trajectories (all splits)...")
    print("  train:")
    Xosc_tr = extract_all_trajectories(osc, Xm_tr)
    print("  val:")
    Xosc_v  = extract_all_trajectories(osc, Xm_v)
    print("  test:")
    Xosc_te = extract_all_trajectories(osc, Xm_te)
    print(f"  oscillogram shape: {Xosc_tr.shape}")  # (B, 1, 200, 98)

    results = []
    for seed in SEEDS:
        print(f"\n  seed {seed}:")
        torch.manual_seed(seed); np.random.seed(seed)

        mv, mt, ep = train(Xosc_tr, y_tr, Xosc_v, y_v, Xosc_te, y_te, seed=seed)
        results.append({"seed": seed, "val_acc": mv, "test_acc": mt,
                        "stopped_epoch": ep})
        print(f"    val={mv:.4f}  test={mt:.4f}  (ep {ep})")

    vals  = [r["val_acc"]  for r in results]
    tests = [r["test_acc"] for r in results]
    summary = {
        "name": "sc_oscillogram_2d_cnn",
        "val_acc_mean":  float(np.mean(vals)),
        "val_acc_std":   float(np.std(vals, ddof=1)),
        "test_acc_mean": float(np.mean(tests)),
        "test_acc_std":  float(np.std(tests, ddof=1)),
        "test_acc_min":  float(np.min(tests)),
        "test_acc_max":  float(np.max(tests)),
        "n_seeds":       len(results),
        "seed_results":  results,
        "timestamp":     datetime.now().isoformat(timespec="seconds"),
        "notes": (f"2D ResNet CNN on oscillogram (B,1,{N},{N_FRAMES}). "
                  f"~300k params. SpecAugment. AdamW + cosine LR + label smoothing. "
                  f"Frozen oscillator σ={SIGMA_IDX}. SC."),
    }
    save_result(summary)
    append_to_results_log(summary, hypothesis=HYPOTHESIS,
                          interpretation="(fill in after running)")

    print(f"\n{'='*60}")
    print(f"RESULT: {summary['test_acc_mean']:.4f} ± {summary['test_acc_std']:.4f}")
    print(f"vs Exp 12 (1D CNN):  90.1%  (Δ={summary['test_acc_mean']-0.9014:+.4f})")
    print(f"vs mel+CNN:          85.2%  (Δ={summary['test_acc_mean']-0.8518:+.4f})")
