"""
Baseline 4: Small LSTM on log-mel spectrogram frames (~50k parameters).

LSTMs are the standard sequential baseline for audio classification —
they process time explicitly, which CNNs on raw waveform do only implicitly.
We feed frame-level log-mel features (same as baseline 2) so the LSTM sees
the same spectrogram representation the wave network would implicitly compute.

Architecture:
  log-mel frames (n_frames × 40) → LSTM(hidden=128, layers=1) → last hidden
  state → Dropout(0.3) → Linear(128, 10)

~50k target parameter count.

Training: Adam, lr=1e-3, batch=64, max 60 epochs, early stopping on val_acc
(patience=15). Same recipe as CNN for comparability.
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
from experiments.logmel_features import extract_logmel_batch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LR           = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE   = 64
MAX_EPOCHS   = 60
PATIENCE     = 15

LSTM_HIDDEN = 128
LSTM_LAYERS = 1


class LSTMClassifier(nn.Module):
    def __init__(self, input_size=40, hidden=LSTM_HIDDEN, n_layers=LSTM_LAYERS, n_classes=10):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, n_layers, batch_first=True)
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        # x: (batch, n_frames, 40)
        # Mean pool over non-silent frames only (FSDD clips are ~40% speech, rest zero-padded).
        # A frame is silent iff all mel bins are 0.
        outputs, _ = self.lstm(x)                          # (batch, T, hidden)
        mask = (x.sum(-1) > 0).float().unsqueeze(-1)       # (batch, T, 1); 1 = speech frame
        speech_len = mask.sum(1).clamp(min=1)              # (batch, 1)
        pooled = (outputs * mask).sum(1) / speech_len      # (batch, hidden)
        return self.head(pooled)

    @staticmethod
    def count_params(m):
        return sum(p.numel() for p in m.parameters() if p.requires_grad)


class LSTMWrapper:
    def __init__(self, seed):
        self.seed  = seed
        self.model = None

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        # Extract mel features: (n, n_frames, 40)
        Xm_train = extract_logmel_batch(X_train)
        Xm_val   = extract_logmel_batch(X_val)   if X_val   is not None else None

        model = LSTMClassifier().to(DEVICE)
        if self.seed == 0:
            print(f"  Model params: {LSTMClassifier.count_params(model):,}")
            print(f"  Input shape: {Xm_train.shape}")

        def to_loader(Xm, y, shuffle=False):
            Xt = torch.from_numpy(Xm)
            yt = torch.from_numpy(y)
            return DataLoader(TensorDataset(Xt, yt), batch_size=BATCH_SIZE, shuffle=shuffle)

        train_loader = to_loader(Xm_train, y_train, shuffle=True)
        val_loader   = to_loader(Xm_val, y_val) if Xm_val is not None else None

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
        Xm = extract_logmel_batch(X)
        self.model.eval()
        Xt = torch.from_numpy(Xm).to(DEVICE)
        with torch.no_grad():
            preds = self.model(Xt).argmax(1).cpu().numpy()
        return preds


def factory(seed):    return LSTMWrapper(seed)
def train_fn(m, Xtr, ytr, Xv, yv): return m.fit(Xtr, ytr, Xv, yv)
def predict_fn(m, X):              return m.predict(X)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    print(f"\nDevice: {DEVICE}")

    result = evaluate_model(
        name="lstm",
        factory=factory,
        train_fn=train_fn,
        predict_fn=predict_fn,
        seeds=args.seeds,
        notes=(
            f"LSTM(hidden={LSTM_HIDDEN}, layers={LSTM_LAYERS}) on log-mel frames. "
            f"Input: {40}-band log-mel, STFT win=200/hop=80/n_fft=256. "
            f"Last hidden state → Dropout(0.3) → Linear(10). "
            f"Adam lr={LR}, weight_decay={WEIGHT_DECAY}, batch={BATCH_SIZE}, "
            f"max {MAX_EPOCHS} epochs, early stop patience={PATIENCE} on val_acc. "
            f"Device: {DEVICE}. "
            f"Speaker-independent split: train [jackson,nicolas,theo,yweweler], "
            f"val [george], test [lucas]."
        ),
    )
    save_result(result)
    append_to_results_log(
        result,
        hypothesis=(
            "Does explicit sequential processing (LSTM) on mel-spectrogram frames "
            "outperform a CNN on raw waveform? Sets the sequential-model bar for "
            "the wave network."
        ),
        interpretation="(fill in after running)",
    )
