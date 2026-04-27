"""
Experiment 13: CNN readout on mel spectrogram (baseline for Exp 12).

Standard audio deep learning approach: 2D CNN on (T, n_mel) mel spectrogram.
This is the critical comparison for Exp 12 — if oscillator+CNN ≈ mel+CNN, the
oscillator adds nothing beyond a standard mel filterbank. If oscillator+CNN >
mel+CNN, the temporal modulation representation is genuinely richer.

Architecture: same parameter budget as Exp 12 (~53k params).
Input: (B, 1, 98, 40) mel spectrogram treated as a 2D image.

Reference points:
  raw-waveform CNN (48k params):                81.2% ± 0.8%  [Exp 08]
  oscillator + CNN on trajectories (~53k):      TBD            [Exp 12]
  oscillator + MLP on summary (σ=50):           66.8% ± 1.0%  [Exp 11]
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

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS  = [0, 1, 2, 3, 4]

HYPOTHESIS = (
    "Does a CNN on mel spectrogram match or exceed oscillator+CNN (Exp 12)? "
    "If mel+CNN ≈ oscillator+CNN, the oscillator adds nothing beyond standard mel "
    "preprocessing. If oscillator+CNN > mel+CNN, the temporal modulation representation "
    "is genuinely richer than instantaneous spectral features."
)


class MelCNN(nn.Module):
    """2D CNN on mel spectrogram. Input: (B, 1, T, n_mel) = (B, 1, 98, 40)."""
    def __init__(self, n_classes=35, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            # (B, 1, 98, 40)
            nn.Conv2d(1, 32, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d((2, 2)),                    # (B, 32, 49, 20)

            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d((2, 2)),                    # (B, 64, 24, 10)

            nn.Conv2d(64, 64, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),            # (B, 64, 1, 1)

            nn.Flatten(),                            # (B, 64)
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x)

    def param_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def train_mel_cnn(Xm_tr, y_tr, Xm_v, y_v, Xm_te, y_te,
                  seed, max_epochs=100, patience=15, batch_size=256):
    torch.manual_seed(seed)

    # Xm: (B, T, n_mel) → (B, 1, T, n_mel) for 2D conv
    def to_img(Xm):
        return Xm.unsqueeze(1).float()

    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    y_v_t  = torch.tensor(y_v,  dtype=torch.long)
    y_te_t = torch.tensor(y_te, dtype=torch.long)

    tr_ld = DataLoader(TensorDataset(to_img(Xm_tr), y_tr_t),
                       batch_size=batch_size, shuffle=True,  drop_last=False)
    v_ld  = DataLoader(TensorDataset(to_img(Xm_v),  y_v_t),
                       batch_size=batch_size, shuffle=False)
    te_ld = DataLoader(TensorDataset(to_img(Xm_te), y_te_t),
                       batch_size=batch_size, shuffle=False)

    model   = MelCNN(n_classes=N_CLASSES).to(DEVICE)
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


if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    dummy = MelCNN()
    print(f"MelCNN params: {dummy.param_count():,}")
    print(f"\nReference points:")
    print(f"  raw-waveform CNN (48k params):  81.2% ± 0.8%  [Exp 08]")
    print(f"  oscillator+CNN (~53k):          TBD            [Exp 12, running]")

    print("\nLoading SC data...")
    X_tr, y_tr, _ = sc_load("train")
    X_v,  y_v,  _ = sc_load("val")
    X_te, y_te, _ = sc_load("test")

    print("Extracting mel features...")
    Xm_tr = torch.tensor(sc_mel(X_tr))
    Xm_v  = torch.tensor(sc_mel(X_v))
    Xm_te = torch.tensor(sc_mel(X_te))
    print(f"  mel shape: {Xm_tr.shape}")

    results = []
    for seed in SEEDS:
        print(f"\n  seed {seed}:")
        torch.manual_seed(seed); np.random.seed(seed)

        mv, mt, ep = train_mel_cnn(Xm_tr, y_tr, Xm_v, y_v, Xm_te, y_te, seed=seed)
        results.append({"seed": seed, "val_acc": mv, "test_acc": mt,
                        "stopped_epoch": ep})
        print(f"    val={mv:.4f}  test={mt:.4f}  (ep {ep})")

    vals  = [r["val_acc"]  for r in results]
    tests = [r["test_acc"] for r in results]
    summary = {
        "name": "sc_mel_cnn",
        "val_acc_mean":  float(np.mean(vals)),
        "val_acc_std":   float(np.std(vals, ddof=1)),
        "test_acc_mean": float(np.mean(tests)),
        "test_acc_std":  float(np.std(tests, ddof=1)),
        "test_acc_min":  float(np.min(tests)),
        "test_acc_max":  float(np.max(tests)),
        "n_seeds":       len(results),
        "seed_results":  results,
        "timestamp":     datetime.now().isoformat(timespec="seconds"),
        "notes": "2D CNN on mel spectrogram (B,1,98,40). ~53k params. SC.",
    }
    save_result(summary)
    append_to_results_log(summary, hypothesis=HYPOTHESIS,
                          interpretation="(fill in after running)")

    print(f"\n{'='*60}")
    print(f"RESULT: {summary['test_acc_mean']:.4f} ± {summary['test_acc_std']:.4f}")
    print(f"vs raw-waveform CNN:  81.2%  (Δ={summary['test_acc_mean']-0.8124:+.4f})")
