"""
Baseline 3: Small 1D CNN on raw waveform (~50k parameters).

First model in Phase 1 that can learn hierarchical temporal features
end-to-end. Serves two purposes:
  1. Sets the "learned feature" bar that the wave net must beat.
  2. Validates that our eval harness works correctly with PyTorch models.

Architecture: three strided conv blocks (Conv → BN → ReLU → MaxPool)
feeding into GlobalAvgPool and a linear classifier. Raw waveform input —
same as baseline 1, no hand-engineered features.

Target ~50k parameters. Actual count printed at runtime.

Training: Adam, lr=1e-3, batch_size=64, max 50 epochs with early stopping
on val_acc (patience=10). No data augmentation — keep it comparable to the
linear baselines.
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

from scripts.eval import evaluate_model, save_result, append_to_results_log

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Hyperparameters ─────────────────────────────────────────────────────────
LR           = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE   = 64
MAX_EPOCHS   = 60
PATIENCE     = 15   # early stopping on val_acc


# ── Model ───────────────────────────────────────────────────────────────────

class CNN1D(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: wide kernel to capture phoneme-length patterns (~10ms)
            nn.Conv1d(1, 32, kernel_size=80, stride=4, padding=0),
            nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2),
            # Block 2
            nn.Conv1d(32, 64, kernel_size=10, stride=1, padding=0),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2),
            # Block 3
            nn.Conv1d(64, 64, kernel_size=5, stride=1, padding=0),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),   # global average pool → (batch, 64, 1)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        out = self.net(x).squeeze(-1)  # (batch, 64)
        return self.classifier(out)

    @staticmethod
    def count_params(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ── Wrapper for eval harness ─────────────────────────────────────────────────

class CNN1DWrapper:
    def __init__(self, seed: int):
        self.seed  = seed
        self.model = None

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        model = CNN1D().to(DEVICE)
        if self.seed == 0:
            print(f"  Model params: {CNN1D.count_params(model):,}")

        def to_loader(X, y, shuffle=False):
            Xt = torch.from_numpy(X[:, None, :])  # (n, 1, 8000)
            yt = torch.from_numpy(y)
            return DataLoader(TensorDataset(Xt, yt), batch_size=BATCH_SIZE, shuffle=shuffle)

        train_loader = to_loader(X_train, y_train, shuffle=True)
        val_loader   = to_loader(X_val,   y_val)   if X_val is not None else None

        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        criterion = nn.CrossEntropyLoss()

        best_val_acc   = -1.0
        best_state     = None
        patience_count = 0

        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                optimizer.zero_grad()
                criterion(model(xb), yb).backward()
                optimizer.step()

            if val_loader is not None:
                model.eval()
                correct = total = 0
                with torch.no_grad():
                    for xb, yb in val_loader:
                        preds = model(xb.to(DEVICE)).argmax(1).cpu()
                        correct += (preds == yb).sum().item()
                        total   += len(yb)
                val_acc = correct / total
                if val_acc > best_val_acc:
                    best_val_acc   = val_acc
                    best_state     = {k: v.clone() for k, v in model.state_dict().items()}
                    patience_count = 0
                else:
                    patience_count += 1
                    if patience_count >= PATIENCE:
                        print(f"  early stop at epoch {epoch}, best val_acc={best_val_acc:.4f}")
                        break

        if best_state is not None:
            model.load_state_dict(best_state)
        self.model = model
        return self

    def predict(self, X):
        self.model.eval()
        Xt = torch.from_numpy(X[:, None, :]).to(DEVICE)
        with torch.no_grad():
            preds = self.model(Xt).argmax(1).cpu().numpy()
        return preds


# ── Eval harness glue ────────────────────────────────────────────────────────

def factory(seed):
    return CNN1DWrapper(seed)


def train_fn(model, X_train, y_train, X_val, y_val):
    return model.fit(X_train, y_train, X_val, y_val)


def predict_fn(model, X):
    return model.predict(X)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    print(f"\nDevice: {DEVICE}")

    result = evaluate_model(
        name="cnn_1d",
        factory=factory,
        train_fn=train_fn,
        predict_fn=predict_fn,
        seeds=args.seeds,
        notes=(
            f"Small 1D CNN on raw 8000-sample waveform. "
            f"3 conv blocks (32→64→64 channels, kernels 80/10/5, stride 4/1/1), "
            f"BatchNorm+ReLU+MaxPool, GlobalAvgPool, Dropout(0.3), linear readout. "
            f"Adam lr={LR}, weight_decay={WEIGHT_DECAY}, batch={BATCH_SIZE}, "
            f"max {MAX_EPOCHS} epochs, early stopping patience={PATIENCE} on val_acc. "
            f"Device: {DEVICE}. "
            f"Speaker-independent split: train [jackson,nicolas,theo,yweweler], "
            f"val [george], test [lucas]."
        ),
    )
    save_result(result)
    append_to_results_log(
        result,
        hypothesis=(
            "Can a small end-to-end trained 1D CNN on raw waveform substantially "
            "outperform linear baselines on speaker-independent digit recognition? "
            "Sets the 'learned temporal feature' bar for the wave network."
        ),
        interpretation="(fill in after running)",
    )
