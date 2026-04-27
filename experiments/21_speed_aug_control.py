"""
Experiment 21: Speed-augmentation control for mel_cnn.

Hypothesis
----------
The Exp 19 finding ("oscillator+CNN beats mel+CNN by +18 pts under time-stretch")
has an obvious confound: the comparison was unfair to mel because mel never saw
stretched audio during training. This experiment runs the strongest-possible
control: train mel_cnn with speed augmentation matching the EXACT test rates,
then evaluate on the same stretched test sets.

Two possible outcomes:
  (a) aug-mel matches osc_cnn at all stretch rates → oscillator's "structural
      invariance" is essentially free data augmentation. Bounds the contribution
      to the ergonomic / "no augmentation needed" framing — small but real.
  (b) aug-mel still loses to osc_cnn by ≥5 pts at extreme rates → structural
      advantage is real beyond the obvious control. Tier-2 paper trajectory.

Strongest possible control: training rates = test rates = [0.7, 0.85, 1.0, 1.15, 1.3].
If aug-mel can't match osc here, weaker aug definitely cannot.

Reuses Exp 19's stretched test cache. Adds train-side stretching cache.
"""

import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, Dataset
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import librosa
except ImportError:
    raise SystemExit("librosa required. .venv/bin/pip install librosa")

from scripts.speech_commands import load_split as sc_load, N_CLASSES, N_SAMPLES, SR
from experiments.sc_logmel_features import extract_logmel_batch as sc_mel, N_FRAMES
from scripts.eval import save_result, append_to_results_log

DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS         = [0, 1, 2, 3, 4]
STRETCH_RATES = [0.7, 0.85, 1.0, 1.15, 1.3]   # train aug AND test rates (deliberate match)

CACHE_DIR_TR = Path(__file__).resolve().parent.parent / "data" / "exp21_aug_train"
CACHE_DIR_TR.mkdir(parents=True, exist_ok=True)
CACHE_DIR_TE = Path(__file__).resolve().parent.parent / "data" / "exp19_stretched"
FIGURES_DIR  = Path(__file__).resolve().parent.parent / "results" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

HYPOTHESIS = (
    "Does mel_cnn match osc_cnn on time-warped test data when given speed "
    "augmentation matching the test rates? If yes, oscillator's invariance "
    "is essentially free data augmentation. If no, structural advantage is real."
)


# ── Stretching utilities (same as Exp 19) ─────────────────────────────────────

def _stretch_one(x: np.ndarray, rate: float, target_len: int = N_SAMPLES) -> np.ndarray:
    if rate == 1.0:
        return x.astype(np.float32, copy=True)
    out = librosa.effects.time_stretch(x.astype(np.float32), rate=rate)
    if len(out) >= target_len:
        return out[:target_len].astype(np.float32, copy=False)
    return np.pad(out, (0, target_len - len(out))).astype(np.float32, copy=False)


def stretch_split_audio(X: np.ndarray, rate: float, label: str) -> np.ndarray:
    cache = CACHE_DIR_TR / f"{label}_rate_{rate:.2f}.npy"
    if cache.exists():
        return np.load(cache)
    print(f"  stretching {label} @ rate={rate:.2f} ({len(X)} clips)...")
    out = np.stack([_stretch_one(x, rate) for x in X]).astype(np.float32)
    np.save(cache, out)
    return out


def precompute_aug_mels(X: np.ndarray, label: str, rates) -> dict:
    """Compute mel features for X at each rate. Caches each rate's mels to disk."""
    out = {}
    for rate in rates:
        mel_cache = CACHE_DIR_TR / f"{label}_mel_rate_{rate:.2f}.npy"
        if mel_cache.exists():
            out[rate] = torch.tensor(np.load(mel_cache))
            continue
        Xs = stretch_split_audio(X, rate, label)
        Xm = sc_mel(Xs)
        np.save(mel_cache, Xm)
        out[rate] = torch.tensor(Xm)
        del Xs   # free memory
    return out


# ── Augmented dataset: random rate per clip per epoch ─────────────────────────

class AugMelDataset(Dataset):
    """Each __getitem__ returns mel features for a randomly-chosen rate."""
    def __init__(self, mels_by_rate: dict, y: np.ndarray, rng_seed: int = 0):
        self.mels_by_rate = mels_by_rate
        self.rates = list(mels_by_rate.keys())
        self.y = torch.tensor(y, dtype=torch.long)
        self._rng = np.random.default_rng(rng_seed)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        rate = self._rng.choice(self.rates)
        # mels are (B, T, n_mel); add channel dim for 2D conv
        return self.mels_by_rate[rate][idx].unsqueeze(0).float(), self.y[idx]


# ── Model (same MelCNN as Exp 13/19/20) ───────────────────────────────────────

class MelCNN(nn.Module):
    def __init__(self, n_classes=N_CLASSES, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )
    def forward(self, x):
        return self.net(x)


# ── Train + multi-rate eval ───────────────────────────────────────────────────

def train_with_aug_then_eval(seed, mels_tr_by_rate, y_tr, Xm_v, y_v,
                              Xm_te_by_rate, y_te,
                              max_epochs=60, patience=10, batch_size=256):
    torch.manual_seed(seed); np.random.seed(seed)

    tr_ds = AugMelDataset(mels_tr_by_rate, y_tr, rng_seed=seed)
    tr_ld = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0)

    def to_img(xm): return xm.unsqueeze(1).float()
    v_ld = DataLoader(TensorDataset(to_img(Xm_v), torch.tensor(y_v)),
                      batch_size=512, shuffle=False)

    model   = MelCNN().to(DEVICE)
    opt     = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched   = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=4, factor=0.5,
                                                          min_lr=1e-5)
    loss_fn = nn.CrossEntropyLoss()

    best_val, best_state, p_cnt = -1.0, None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in tr_ld:
            opt.zero_grad()
            loss_fn(model(xb.to(DEVICE)), yb.to(DEVICE)).backward()
            opt.step()

        model.eval()
        c = t = 0
        with torch.no_grad():
            for xb, yb in v_ld:
                c += (model(xb.to(DEVICE)).argmax(1).cpu() == yb).sum().item()
                t += len(yb)
        val_acc = c / t
        sched.step(1 - val_acc)

        if val_acc > best_val:
            best_val, best_state, p_cnt = val_acc, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            p_cnt += 1
            if p_cnt >= patience:
                break
        if epoch % 5 == 0:
            print(f"    ep {epoch:3d}: val={val_acc:.4f}  best={best_val:.4f}")

    model.load_state_dict(best_state)
    model.eval()

    rate_accs = {}
    with torch.no_grad():
        for rate in STRETCH_RATES:
            Xm_te = Xm_te_by_rate[rate]
            te_ld = DataLoader(TensorDataset(to_img(Xm_te), torch.tensor(y_te)),
                               batch_size=512, shuffle=False)
            c = t = 0
            for xb, yb in te_ld:
                c += (model(xb.to(DEVICE)).argmax(1).cpu() == yb).sum().item()
                t += len(yb)
            rate_accs[rate] = c / t

    return float(best_val), rate_accs, epoch


# ── Plot vs Exp 19 references ─────────────────────────────────────────────────

def plot_with_exp19(seed_results, out_path):
    import json
    fig, ax = plt.subplots(figsize=(7, 5))

    # Load Exp 19 references for comparison
    import glob
    exp19_files = {p.split("exp19_")[1].split("_")[0] +
                   ("_2d" if "_2d" in p else ""): p
                   for p in glob.glob(str(Path(out_path).parent.parent / "exp19_*.json"))}

    rates = STRETCH_RATES

    # Exp 21 — aug-mel
    means = np.array([np.mean([sr["rate_accs"][r] for sr in seed_results]) for r in rates])
    stds  = np.array([np.std ([sr["rate_accs"][r] for sr in seed_results], ddof=1) for r in rates])
    ax.plot(rates, means, "-o", color="#2ca02c", linewidth=2.5, label="mel + speed-aug (Exp 21)")
    ax.fill_between(rates, means - stds, means + stds, alpha=0.15, color="#2ca02c")

    # Reference lines from Exp 19
    refs = [("mel_cnn", "#1f77b4", "mel + 2D CNN (Exp 19, no aug)"),
            ("osc_cnn", "#d62728", "oscillator + 1D CNN (Exp 19)")]
    for short, color, label in refs:
        candidates = glob.glob(str(Path(out_path).parent.parent / f"exp19_{short}_*.json"))
        candidates = [c for c in candidates if "_2d" not in c]
        if not candidates:
            continue
        with open(sorted(candidates)[-1]) as f:
            d = json.load(f)
        m = [d["rate_acc_mean"][f"{r:.2f}"] for r in rates]
        ax.plot(rates, m, "--o", color=color, alpha=0.8, label=label)

    ax.axvline(1.0, ls=":", color="k", alpha=0.3)
    ax.set_xlabel("speech rate multiplier (>1 = faster)")
    ax.set_ylabel("test accuracy")
    ax.set_title("Exp 21 — does speed augmentation close the time-warp gap?")
    ax.legend(loc="lower center")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    print(f"  saved {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = p.parse_args()

    print(f"Device: {DEVICE}")
    print(f"Seeds: {args.seeds}")
    print(f"Stretch rates (train aug + test): {STRETCH_RATES}")

    print("\nLoading SC data...")
    X_tr, y_tr, _ = sc_load("train")
    X_v,  y_v,  _ = sc_load("val")
    X_te, y_te, _ = sc_load("test")
    print(f"  train {X_tr.shape}, val {X_v.shape}, test {X_te.shape}")

    print("\nPrecomputing speed-augmented train mels at each rate (cached)...")
    mels_tr_by_rate = precompute_aug_mels(X_tr, "train", STRETCH_RATES)

    print("Computing val mel (rate=1.0 only — val is unaugmented)...")
    Xm_v = torch.tensor(sc_mel(X_v))

    print("Loading stretched test sets from Exp 19 cache + computing mels...")
    Xm_te_by_rate = {}
    for rate in STRETCH_RATES:
        cache = CACHE_DIR_TE / f"X_te_rate_{rate:.2f}.npy"
        if not cache.exists():
            raise SystemExit(f"Missing Exp 19 cache: {cache}. Run Exp 19 first.")
        X_te_stretched = np.load(cache)
        Xm_te_by_rate[rate] = torch.tensor(sc_mel(X_te_stretched))

    seed_results = []
    for seed in args.seeds:
        print(f"\n  seed {seed}:")
        bv, ra, ep = train_with_aug_then_eval(
            seed, mels_tr_by_rate, y_tr, Xm_v, y_v, Xm_te_by_rate, y_te
        )
        print(f"    val={bv:.4f}  rate_accs=" +
              "  ".join(f"{r:.2f}={ra[r]:.4f}" for r in STRETCH_RATES) +
              f"  (ep {ep})")
        seed_results.append({"seed": seed, "val_acc": bv, "rate_accs": ra,
                              "stopped_epoch": ep})

    # ── Summarize ───────────────────────────────────────────────────────────
    by_rate = {r: [sr["rate_accs"][r] for sr in seed_results] for r in STRETCH_RATES}
    val_accs = [sr["val_acc"] for sr in seed_results]
    headline = by_rate[1.0]
    summary = {
        "name": "exp21_mel_cnn_speedaug",
        "val_acc_mean":  float(np.mean(val_accs)),
        "val_acc_std":   float(np.std(val_accs, ddof=1)) if len(val_accs) > 1 else 0.0,
        "test_acc_mean": float(np.mean(headline)),
        "test_acc_std":  float(np.std(headline, ddof=1)) if len(headline) > 1 else 0.0,
        "test_acc_min":  float(np.min(headline)),
        "test_acc_max":  float(np.max(headline)),
        "n_seeds":       len(seed_results),
        "seed_results":  seed_results,
        "rate_acc_mean": {f"{r:.2f}": float(np.mean(by_rate[r])) for r in STRETCH_RATES},
        "rate_acc_std":  {f"{r:.2f}":
                          float(np.std(by_rate[r], ddof=1)) if len(by_rate[r]) > 1 else 0.0
                          for r in STRETCH_RATES},
        "stretch_rates": STRETCH_RATES,
        "timestamp":     datetime.now().isoformat(timespec="seconds"),
        "notes": (f"mel_cnn trained with speed augmentation (uniform rate sampling from "
                  f"{STRETCH_RATES} per clip per epoch); evaluated on Exp 19's stretched "
                  f"test sets at the same rates. Strongest possible aug control."),
    }
    save_result(summary)
    append_to_results_log(summary, hypothesis=HYPOTHESIS,
                          interpretation="(fill in after running)")

    plot_with_exp19(seed_results, FIGURES_DIR / "exp21_speedaug_vs_exp19.png")

    # ── Print summary ───────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"EXP 21 — mel_cnn with speed augmentation")
    print(f"{'='*60}")
    print(f"  {'rate':>6}  {'aug-mel':>8}  {'mel(E19)':>9}  {'osc(E19)':>9}  {'gap_aug→osc':>12}")
    print("  " + "-" * 58)

    # Reference Exp 19 numbers for printout
    e19_mel = {0.7: 0.4092, 0.85: 0.4944, 1.0: 0.8468, 1.15: 0.5349, 1.3: 0.4716}
    e19_osc = {0.7: 0.5884, 0.85: 0.6875, 1.0: 0.8977, 1.15: 0.7124, 1.3: 0.6730}
    for r in STRETCH_RATES:
        m_aug = float(np.mean(by_rate[r]))
        gap   = e19_osc[r] - m_aug
        print(f"  {r:>6.2f}  {m_aug:>8.4f}  {e19_mel[r]:>9.4f}  {e19_osc[r]:>9.4f}  {gap:>+12.4f}")

    print()
    print("Reading the gap_aug→osc column:")
    print("  positive = osc still beats aug-mel → structural advantage real")
    print("  ≤0 or near 0 = aug-mel matches osc → advantage was free augmentation")
