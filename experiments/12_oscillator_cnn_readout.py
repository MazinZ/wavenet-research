"""
Experiment 12: CNN readout on full oscillator state trajectories.

Instead of summarizing oscillator states to [mean_x², last_x] (400-D), feed the full
state trajectory (B, T, N) = (B, 98, 200) into a small CNN readout. The CNN learns
temporal patterns in the modulation-frequency × time "oscillogram." The oscillator
stays frozen; only the CNN readout is gradient-trained.

Rationale: the summary features discard temporal structure within each utterance.
The CNN can find patterns like "oscillator at 12 Hz rises then falls" that are
invisible to the MLP on pooled statistics.

Oscillator config: σ=50 Gaussian coupling (best from Exp 11), N=200, fixed.
CNN readout: ~40k params, trained end-to-end on oscillator trajectories.

Reference points:
  sc_cnn_1d (raw waveform, 48k params):       81.2% ± 0.8%  [Exp 08]
  oscillator + MLP summary (σ=50, no CNN):    66.8% ± 1.0%  [Exp 11]
  oscillator + MLP summary (no coupling):     64.1% ± 0.3%  [Exp 09]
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

from scripts.speech_commands import load_split as sc_load, N_CLASSES
from experiments.sc_logmel_features import extract_logmel_batch as sc_mel
from scripts.eval import save_result, append_to_results_log
from models.wave_net import WaveNetwork

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS  = [0, 1, 2, 3, 4]
N      = 200
N_FRAMES = 98   # mel frames per clip at 16kHz, hop=160
SIGMA_IDX = 50  # best coupling from Exp 11

WAVE_KWARGS = dict(
    N=N, omega_lo=0.5, omega_hi=3.0, gamma=0.1,
    sigma_in=0.1, K=5, eta_hebb=0.005, eta_hom=0.1,
    target_act=0.1, w_decay=0.005, ridge_alpha=1.0,
    hebbian=False, homeostasis=False, random_coupling=False, tanh_units=False,
)

HYPOTHESIS = (
    "Does a CNN readout on full oscillator state trajectories (98×200 oscillogram) "
    "outperform MLP on summary features (66.8%) by capturing temporal patterns within "
    "the modulation-frequency representation? Can it approach or beat the raw-waveform "
    "CNN (81.2%)?"
)


# ── Frequency-neighbor W_rec ───────────────────────────────────────────────────

def make_freq_neighbor_W_rec(N, sigma_idx, spectral_radius=0.5):
    idx  = np.arange(N)
    diff = (idx[:, None] - idx[None, :]).astype(np.float32)
    W    = np.exp(-diff ** 2 / (2 * sigma_idx ** 2))
    np.fill_diagonal(W, 0.0)
    sr = np.max(np.abs(np.linalg.eigvals(W)))
    if sr > 0:
        W *= spectral_radius / sr
    return torch.tensor(W)


# ── CNN readout on oscillator trajectories ─────────────────────────────────────

class OscillatorCNN(nn.Module):
    """
    Input: (B, N_osc, T) oscillator state trajectories
    Output: (B, n_classes) logits
    """
    def __init__(self, n_osc=200, n_frames=98, n_classes=35, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            # (B, 200, 98) → (B, 32, 98)
            nn.Conv1d(n_osc, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2),                         # (B, 32, 49)

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2),                         # (B, 64, 24)

            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),                 # (B, 64, 1)

            nn.Flatten(),                            # (B, 64)
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x)

    def param_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Oscillator trajectory extraction ──────────────────────────────────────────

def extract_trajectories_batch(osc_model, Xm_batch):
    """
    Run frozen oscillator on a mel batch, return state trajectories.
    Returns (B, N, T) — oscillators as channels, time as sequence dim.
    """
    with torch.no_grad():
        states, _ = osc_model.forward(Xm_batch.to(DEVICE))   # (B, T, N)
    return states.permute(0, 2, 1)  # (B, N, T)


# ── Training ──────────────────────────────────────────────────────────────────

def train_osc_cnn(osc_model, Xm_tr, y_tr, Xm_v, y_v, Xm_te, y_te,
                  seed, max_epochs=100, patience=15, batch_size=256):
    torch.manual_seed(seed)

    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    y_v_t  = torch.tensor(y_v,  dtype=torch.long)
    y_te_t = torch.tensor(y_te, dtype=torch.long)

    tr_ld = DataLoader(TensorDataset(Xm_tr, y_tr_t), batch_size=batch_size,
                       shuffle=True,  drop_last=False)
    v_ld  = DataLoader(TensorDataset(Xm_v,  y_v_t),  batch_size=batch_size,
                       shuffle=False)
    te_ld = DataLoader(TensorDataset(Xm_te, y_te_t), batch_size=batch_size,
                       shuffle=False)

    cnn     = OscillatorCNN(n_osc=N, n_frames=N_FRAMES, n_classes=N_CLASSES).to(DEVICE)
    opt     = torch.optim.Adam(cnn.parameters(), lr=1e-3, weight_decay=1e-4)
    sched   = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5,
                                                          factor=0.5, min_lr=1e-5)
    loss_fn = nn.CrossEntropyLoss()

    best_val, best_state, patience_cnt = -1.0, None, 0

    for epoch in range(1, max_epochs + 1):
        cnn.train()
        for Xm_b, yb in tr_ld:
            traj = extract_trajectories_batch(osc_model, Xm_b)  # (B, N, T)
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


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--sigma", type=int, default=SIGMA_IDX)
    args = parser.parse_args()

    print(f"Device: {DEVICE}")
    print(f"Oscillator CNN readout on full trajectories (B, {N}, {N_FRAMES})")
    print(f"Coupling: σ_idx={args.sigma} (freq-neighbor Gaussian, SR=0.5)")
    cnn_dummy = OscillatorCNN()
    print(f"CNN params: {cnn_dummy.param_count():,}")
    print(f"\nReference points:")
    print(f"  raw-waveform CNN (48k params):     81.2% ± 0.8%  [Exp 08]")
    print(f"  oscillator + MLP (σ=50, summary):  66.8% ± 1.0%  [Exp 11]")
    print(f"  oscillator + MLP (no coupling):    64.1% ± 0.3%  [Exp 09]")

    print("\nLoading SC data...")
    X_tr, y_tr, _ = sc_load("train")
    X_v,  y_v,  _ = sc_load("val")
    X_te, y_te, _ = sc_load("test")
    print(f"  train {X_tr.shape}, val {X_v.shape}, test {X_te.shape}")

    print("Extracting mel features...")
    Xm_tr = torch.tensor(sc_mel(X_tr))
    Xm_v  = torch.tensor(sc_mel(X_v))
    Xm_te = torch.tensor(sc_mel(X_te))

    W_rec = make_freq_neighbor_W_rec(N, sigma_idx=args.sigma, spectral_radius=0.5)

    results = []
    for seed in args.seeds:
        print(f"\n  seed {seed}:")
        torch.manual_seed(seed); np.random.seed(seed)

        osc_model = WaveNetwork(seed=seed, **WAVE_KWARGS).to(DEVICE)
        osc_model.W_rec = W_rec.to(DEVICE)

        mv, mt, ep = train_osc_cnn(
            osc_model, Xm_tr, y_tr, Xm_v, y_v, Xm_te, y_te,
            seed=seed)
        results.append({"seed": seed, "val_acc": mv, "test_acc": mt,
                        "stopped_epoch": ep})
        print(f"    val={mv:.4f}  test={mt:.4f}  (ep {ep})")

    vals  = [r["val_acc"]  for r in results]
    tests = [r["test_acc"] for r in results]
    summary = {
        "name": "sc_oscillator_cnn",
        "val_acc_mean":  float(np.mean(vals)),
        "val_acc_std":   float(np.std(vals, ddof=1)),
        "test_acc_mean": float(np.mean(tests)),
        "test_acc_std":  float(np.std(tests, ddof=1)),
        "test_acc_min":  float(np.min(tests)),
        "test_acc_max":  float(np.max(tests)),
        "n_seeds":       len(results),
        "seed_results":  results,
        "timestamp":     datetime.now().isoformat(timespec="seconds"),
        "notes": (f"CNN readout on full oscillator trajectories (B,{N},{N_FRAMES}). "
                  f"σ_idx={args.sigma} Gaussian coupling, SR=0.5. "
                  f"OscillatorCNN ~40k params. SC."),
    }
    save_result(summary)
    append_to_results_log(summary, hypothesis=HYPOTHESIS,
                          interpretation="(fill in after running)")

    print(f"\n{'='*60}")
    print(f"RESULT: {summary['test_acc_mean']:.4f} ± {summary['test_acc_std']:.4f}")
    print(f"vs raw-waveform CNN:     81.2%  (Δ={summary['test_acc_mean']-0.8124:+.4f})")
    print(f"vs osc+MLP σ=50:         66.8%  (Δ={summary['test_acc_mean']-0.6680:+.4f})")
    print(f"vs osc+MLP no coupling:  64.1%  (Δ={summary['test_acc_mean']-0.6414:+.4f})")
