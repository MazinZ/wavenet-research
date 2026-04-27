"""
Experiment 20: Physical robustness — additive noise + reverberation.

Hypothesis
----------
Oscillator features should be more robust than mel/raw to two natural corruptions
of speech:

  1. Broadband additive noise. Oscillators band-pass at modulation frequencies
     0.8–48 Hz; broadband noise spreads its AM energy uniformly, so most noise
     energy falls outside the oscillator's bandpass. Mel/raw integrate noise
     across all temporal frequencies.

  2. Reverberation. Reverb temporally smears mel features. Oscillators with
     finite Q encode SUSTAINED AM rates — reverb extends the modulation
     envelope but preserves the ground-truth resonant peak.

Predict (most → least robust): osc+CNN  <  mel+CNN  <  raw+CNN.

Models: same three as Exp 19 (raw+CNN, mel+CNN, osc+1D-CNN). Train on clean
audio, evaluate on test corrupted at multiple levels.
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import fftconvolve

from scripts.speech_commands import load_split as sc_load, N_CLASSES, N_SAMPLES, SR
from experiments.sc_logmel_features import extract_logmel_batch as sc_mel, N_FRAMES
from scripts.eval import save_result, append_to_results_log
from models.wave_net import WaveNetwork

DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS    = [0, 1, 2, 3, 4]
N        = 200
SIGMA_IDX = 50

# Corruption levels
SNR_DB_LEVELS = [None, 20, 15, 10, 5, 0]   # None = clean
RT60_LEVELS   = [0.0, 0.2, 0.5, 1.0]        # seconds

WAVE_KWARGS = dict(
    N=N, omega_lo=0.5, omega_hi=3.0, gamma=0.1,
    sigma_in=0.1, K=5, eta_hebb=0.005, eta_hom=0.1,
    target_act=0.1, w_decay=0.005, ridge_alpha=1.0,
    hebbian=False, homeostasis=False, random_coupling=False, tanh_units=False,
)

CACHE_DIR   = Path(__file__).resolve().parent.parent / "data" / "exp20_corrupted"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR = Path(__file__).resolve().parent.parent / "results" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

HYPOTHESIS = (
    "Oscillator front-end is more robust than mel/raw to broadband additive "
    "noise (oscillators bandpass at AM frequencies — most noise energy falls "
    "outside) and to reverberation (high-Q oscillators encode sustained AM "
    "rates, reverb-extended envelopes preserve the ground-truth modulation "
    "peak). Test: train all three on clean; evaluate on corrupted test."
)


# ── Corruption: additive Gaussian noise at target SNR ────────────────────────

def add_noise_one(x: np.ndarray, snr_db: float, rng: np.random.RandomState) -> np.ndarray:
    """Add Gaussian noise to per-clip target SNR (dB)."""
    sig_pow = float(np.mean(x ** 2))
    if sig_pow < 1e-10:
        return x.astype(np.float32, copy=True)
    noise_pow = sig_pow / (10 ** (snr_db / 10))
    noise = rng.randn(len(x)).astype(np.float32) * np.sqrt(noise_pow)
    return (x + noise).astype(np.float32)


def corrupt_with_noise(X_te: np.ndarray, snr_db, seed: int = 0) -> np.ndarray:
    """Cached: full test set with additive noise at given SNR."""
    if snr_db is None:
        return X_te.astype(np.float32, copy=False)
    cache = CACHE_DIR / f"noise_snr_{snr_db}_seed{seed}.npy"
    if cache.exists():
        return np.load(cache)
    rng = np.random.RandomState(seed)
    out = np.stack([add_noise_one(x, snr_db, rng) for x in X_te]).astype(np.float32)
    np.save(cache, out)
    return out


# ── Corruption: synthetic reverberation ──────────────────────────────────────

def synth_rir(rt60: float, sr: int = SR, rng: np.random.RandomState = None) -> np.ndarray:
    """Exponentially-decaying-noise RIR. RT60 = time for 60 dB decay."""
    if rt60 <= 0:
        return np.array([1.0], dtype=np.float32)
    if rng is None:
        rng = np.random.RandomState(0)
    n = int(round(3 * rt60 * sr))
    t = np.arange(n) / sr
    decay = np.exp(-6.9078 * t / rt60).astype(np.float32)   # ln(1000)/RT60
    rir = (rng.randn(n).astype(np.float32) * decay)
    rir /= np.max(np.abs(rir)) + 1e-8
    return rir


def reverb_one(x: np.ndarray, rir: np.ndarray, target_len: int = N_SAMPLES) -> np.ndarray:
    """Convolve with RIR, normalize peak to original, truncate to target_len."""
    y = fftconvolve(x, rir, mode="full")
    peak_in  = float(np.max(np.abs(x))) + 1e-8
    peak_out = float(np.max(np.abs(y))) + 1e-8
    y = (y * (peak_in / peak_out)).astype(np.float32)
    if len(y) >= target_len:
        return y[:target_len]
    return np.pad(y, (0, target_len - len(y))).astype(np.float32)


def corrupt_with_reverb(X_te: np.ndarray, rt60: float, seed: int = 0) -> np.ndarray:
    """Cached: full test set convolved with one RIR for given RT60."""
    if rt60 == 0.0:
        return X_te.astype(np.float32, copy=False)
    cache = CACHE_DIR / f"reverb_rt60_{rt60:.1f}_seed{seed}.npy"
    if cache.exists():
        return np.load(cache)
    rng = np.random.RandomState(seed)
    rir = synth_rir(rt60, SR, rng)
    out = np.stack([reverb_one(x, rir) for x in X_te]).astype(np.float32)
    np.save(cache, out)
    return out


# ── Frequency-neighbor recurrent matrix ──────────────────────────────────────

def make_freq_neighbor_W_rec(N_, sigma_idx, spectral_radius=0.5):
    idx  = np.arange(N_)
    diff = (idx[:, None] - idx[None, :]).astype(np.float32)
    W    = np.exp(-diff ** 2 / (2 * sigma_idx ** 2))
    np.fill_diagonal(W, 0.0)
    sr = np.max(np.abs(np.linalg.eigvals(W)))
    if sr > 0:
        W *= spectral_radius / sr
    return torch.tensor(W)


# ── Models (same as Exp 19) ──────────────────────────────────────────────────

class CNN1D_Raw(nn.Module):
    def __init__(self, n_classes=N_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 160, stride=16, padding=0), nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 10, stride=1, padding=0),  nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 64, 5,  stride=1, padding=0),  nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(64, n_classes),
        )
    def forward(self, x):
        return self.net(x.unsqueeze(1))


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


class OscillatorCNN(nn.Module):
    def __init__(self, n_osc=N, n_classes=N_CLASSES, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_osc, 32, kernel_size=5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 64, kernel_size=3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )
    def forward(self, x):
        return self.net(x)


class OscillatorCNN2D(nn.Module):
    """2D CNN over oscillogram. Input: (B, 1, N_osc, T). Parameter-matched to MelCNN."""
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


# ── Oscillator trajectory extraction ─────────────────────────────────────────

def osc_trajectories(osc_model, Xm: torch.Tensor, batch_size=256) -> torch.Tensor:
    out = torch.empty(len(Xm), N, N_FRAMES)
    for s in range(0, len(Xm), batch_size):
        e = min(s + batch_size, len(Xm))
        with torch.no_grad():
            states, _ = osc_model.forward(Xm[s:e].to(DEVICE))
        out[s:e] = states.permute(0, 2, 1).cpu()
    return out


# ── Train + multi-corruption eval ────────────────────────────────────────────

def train_then_eval(model, tr_loader, v_loader, eval_loaders_by_level,
                    max_epochs=60, patience=10, lr=1e-3, wd=1e-4):
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=4, factor=0.5,
                                                         min_lr=1e-5)
    loss_fn = nn.CrossEntropyLoss()

    best_val, best_state, p_cnt = -1.0, None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            opt.zero_grad()
            loss_fn(model(xb.to(DEVICE)), yb.to(DEVICE)).backward()
            opt.step()

        model.eval()
        c = t = 0
        with torch.no_grad():
            for xb, yb in v_loader:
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

    level_accs = {}
    with torch.no_grad():
        for level, loader in eval_loaders_by_level.items():
            c = t = 0
            for xb, yb in loader:
                c += (model(xb.to(DEVICE)).argmax(1).cpu() == yb).sum().item()
                t += len(yb)
            level_accs[level] = c / t

    return float(best_val), level_accs, epoch


# ── Per-model runners ────────────────────────────────────────────────────────

def _level_loaders_raw(X_te_by_level, y_te):
    return {lvl: DataLoader(TensorDataset(torch.tensor(X_te_by_level[lvl]),
                                          torch.tensor(y_te)),
                            batch_size=512, shuffle=False, num_workers=2)
            for lvl in X_te_by_level}


def _level_loaders_mel(Xm_te_by_level, y_te):
    def to_img(xm): return xm.unsqueeze(1).float()
    return {lvl: DataLoader(TensorDataset(to_img(Xm_te_by_level[lvl]),
                                          torch.tensor(y_te)),
                            batch_size=512, shuffle=False)
            for lvl in Xm_te_by_level}


def _level_loaders_traj(traj_by_level, y_te):
    return {lvl: DataLoader(TensorDataset(traj_by_level[lvl], torch.tensor(y_te)),
                            batch_size=512, shuffle=False)
            for lvl in traj_by_level}


def run_raw_cnn(seed, X_tr, y_tr, X_v, y_v, X_te_by_level, y_te, batch_size=256):
    torch.manual_seed(seed); np.random.seed(seed)
    tr_ld = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
                       batch_size=batch_size, shuffle=True, num_workers=2)
    v_ld  = DataLoader(TensorDataset(torch.tensor(X_v), torch.tensor(y_v)),
                       batch_size=512, shuffle=False, num_workers=2)
    eval_lds = _level_loaders_raw(X_te_by_level, y_te)
    return train_then_eval(CNN1D_Raw().to(DEVICE), tr_ld, v_ld, eval_lds)


def run_mel_cnn(seed, Xm_tr, y_tr, Xm_v, y_v, Xm_te_by_level, y_te, batch_size=256):
    torch.manual_seed(seed); np.random.seed(seed)
    def to_img(xm): return xm.unsqueeze(1).float()
    tr_ld = DataLoader(TensorDataset(to_img(Xm_tr), torch.tensor(y_tr)),
                       batch_size=batch_size, shuffle=True)
    v_ld  = DataLoader(TensorDataset(to_img(Xm_v), torch.tensor(y_v)),
                       batch_size=512, shuffle=False)
    eval_lds = _level_loaders_mel(Xm_te_by_level, y_te)
    return train_then_eval(MelCNN().to(DEVICE), tr_ld, v_ld, eval_lds)


def run_osc_cnn(seed, Xm_tr, y_tr, Xm_v, y_v, Xm_te_by_level, y_te, batch_size=256):
    torch.manual_seed(seed); np.random.seed(seed)
    osc = WaveNetwork(seed=seed, **WAVE_KWARGS).to(DEVICE)
    osc.W_rec = make_freq_neighbor_W_rec(N, sigma_idx=SIGMA_IDX, spectral_radius=0.5).to(DEVICE)

    print(f"    extracting trajectories (train/val)...")
    Tr_traj = osc_trajectories(osc, Xm_tr)
    V_traj  = osc_trajectories(osc, Xm_v)
    print(f"    extracting trajectories (test, {len(Xm_te_by_level)} levels)...")
    Te_traj_by_level = {lvl: osc_trajectories(osc, Xm_te_by_level[lvl])
                        for lvl in Xm_te_by_level}

    tr_ld = DataLoader(TensorDataset(Tr_traj, torch.tensor(y_tr)),
                       batch_size=batch_size, shuffle=True)
    v_ld  = DataLoader(TensorDataset(V_traj, torch.tensor(y_v)),
                       batch_size=512, shuffle=False)
    eval_lds = _level_loaders_traj(Te_traj_by_level, y_te)
    return train_then_eval(OscillatorCNN().to(DEVICE), tr_ld, v_ld, eval_lds)


def run_osc_cnn_2d(seed, Xm_tr, y_tr, Xm_v, y_v, Xm_te_by_level, y_te, batch_size=256):
    """2D CNN over oscillogram, parameter-matched to MelCNN."""
    torch.manual_seed(seed); np.random.seed(seed)
    osc = WaveNetwork(seed=seed, **WAVE_KWARGS).to(DEVICE)
    osc.W_rec = make_freq_neighbor_W_rec(N, sigma_idx=SIGMA_IDX, spectral_radius=0.5).to(DEVICE)

    print(f"    extracting trajectories (train/val)...")
    Tr_traj = osc_trajectories(osc, Xm_tr).unsqueeze(1)
    V_traj  = osc_trajectories(osc, Xm_v).unsqueeze(1)
    print(f"    extracting trajectories (test, {len(Xm_te_by_level)} levels)...")
    Te_traj_by_level = {lvl: osc_trajectories(osc, Xm_te_by_level[lvl]).unsqueeze(1)
                        for lvl in Xm_te_by_level}

    tr_ld = DataLoader(TensorDataset(Tr_traj, torch.tensor(y_tr)),
                       batch_size=batch_size, shuffle=True)
    v_ld  = DataLoader(TensorDataset(V_traj, torch.tensor(y_v)),
                       batch_size=512, shuffle=False)
    eval_lds = _level_loaders_traj(Te_traj_by_level, y_te)
    return train_then_eval(OscillatorCNN2D().to(DEVICE), tr_ld, v_ld, eval_lds)


# ── Plotting ─────────────────────────────────────────────────────────────────

def plot_curves(all_results, levels, x_label, x_extract, title, out_path):
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {"raw_cnn": "#888", "mel_cnn": "#1f77b4",
              "osc_cnn": "#d62728", "osc_cnn_2d": "#9467bd"}
    labels = {"raw_cnn":   "raw + 1D CNN",
              "mel_cnn":   "mel + 2D CNN",
              "osc_cnn":   "oscillator + 1D CNN",
              "osc_cnn_2d": "oscillator + 2D CNN"}
    xs = [x_extract(lvl) for lvl in levels]
    for name, seed_results in all_results.items():
        means = np.array([np.mean([sr["level_accs"][l] for sr in seed_results]) for l in levels])
        stds  = np.array([np.std ([sr["level_accs"][l] for sr in seed_results], ddof=1)
                          if len(seed_results) > 1 else 0.0 for l in levels])
        ax.plot(xs, means, "-o", color=colors.get(name), label=labels.get(name, name))
        ax.fill_between(xs, means - stds, means + stds, alpha=0.15, color=colors.get(name))
    ax.set_xlabel(x_label)
    ax.set_ylabel("test accuracy")
    ax.set_title(title)
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    print(f"  saved {out_path}")


# ── Summarize ────────────────────────────────────────────────────────────────

def summarize(name, corruption, levels, seed_results):
    by_level = {l: [sr["level_accs"][l] for sr in seed_results] for l in levels}
    val_accs = [sr["val_acc"] for sr in seed_results]
    clean_level = levels[0]                       # convention: clean is first
    headline = by_level[clean_level]
    return {
        "name": f"exp20_{name}_{corruption}",
        "val_acc_mean": float(np.mean(val_accs)),
        "val_acc_std":  float(np.std(val_accs, ddof=1)) if len(val_accs) > 1 else 0.0,
        "test_acc_mean": float(np.mean(headline)),
        "test_acc_std":  float(np.std(headline, ddof=1)) if len(headline) > 1 else 0.0,
        "test_acc_min":  float(np.min(headline)),
        "test_acc_max":  float(np.max(headline)),
        "n_seeds":       len(seed_results),
        "seed_results":  seed_results,
        "level_acc_mean": {str(l): float(np.mean(by_level[l])) for l in levels},
        "level_acc_std":  {str(l): float(np.std(by_level[l], ddof=1)) if len(by_level[l]) > 1 else 0.0
                           for l in levels},
        "levels": [str(l) for l in levels],
        "corruption": corruption,
        "timestamp":  datetime.now().isoformat(timespec="seconds"),
        "notes": (f"Trained on clean SC; eval on test corrupted with {corruption} "
                  f"at levels {levels}."),
    }


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--models", nargs="+",
                   default=["raw_cnn", "mel_cnn", "osc_cnn", "osc_cnn_2d"],
                   choices=["raw_cnn", "mel_cnn", "osc_cnn", "osc_cnn_2d"])
    p.add_argument("--corruptions", nargs="+",
                   default=["noise", "reverb"],
                   choices=["noise", "reverb"])
    args = p.parse_args()

    print(f"Device: {DEVICE}")
    print(f"Seeds: {args.seeds}")
    print(f"Models: {args.models}")
    print(f"Corruptions: {args.corruptions}")

    print("\nLoading SC data...")
    X_tr, y_tr, _ = sc_load("train")
    X_v,  y_v,  _ = sc_load("val")
    X_te, y_te, _ = sc_load("test")
    print(f"  train {X_tr.shape}, val {X_v.shape}, test {X_te.shape}")

    Xm_tr = torch.tensor(sc_mel(X_tr))
    Xm_v  = torch.tensor(sc_mel(X_v))

    final_results = {}

    for corruption in args.corruptions:
        print(f"\n{'#'*60}\n# Corruption: {corruption}\n{'#'*60}")

        if corruption == "noise":
            levels = SNR_DB_LEVELS
            print("Building noisy test sets at SNR levels:", levels)
            X_te_by_level = {lvl: corrupt_with_noise(X_te, lvl) for lvl in levels}
        elif corruption == "reverb":
            levels = RT60_LEVELS
            print("Building reverberant test sets at RT60 levels:", levels)
            X_te_by_level = {lvl: corrupt_with_reverb(X_te, lvl) for lvl in levels}
        else:
            raise ValueError(corruption)

        Xm_te_by_level = {lvl: torch.tensor(sc_mel(X_te_by_level[lvl])) for lvl in levels}

        all_results = {}
        for model_name in args.models:
            print(f"\n{'='*60}\n{model_name} ({corruption})\n{'='*60}")
            seed_results = []
            for seed in args.seeds:
                print(f"\n  seed {seed}:")
                if model_name == "raw_cnn":
                    bv, la, ep = run_raw_cnn(seed, X_tr, y_tr, X_v, y_v, X_te_by_level, y_te)
                elif model_name == "mel_cnn":
                    bv, la, ep = run_mel_cnn(seed, Xm_tr, y_tr, Xm_v, y_v, Xm_te_by_level, y_te)
                elif model_name == "osc_cnn":
                    bv, la, ep = run_osc_cnn(seed, Xm_tr, y_tr, Xm_v, y_v, Xm_te_by_level, y_te)
                elif model_name == "osc_cnn_2d":
                    bv, la, ep = run_osc_cnn_2d(seed, Xm_tr, y_tr, Xm_v, y_v, Xm_te_by_level, y_te)
                else:
                    raise ValueError(model_name)
                print(f"    val={bv:.4f}  level_accs=" +
                      "  ".join(f"{l}={la[l]:.4f}" for l in levels) +
                      f"  (ep {ep})")
                seed_results.append({"seed": seed, "val_acc": bv, "level_accs": la,
                                      "stopped_epoch": ep})

            summary = summarize(model_name, corruption, levels, seed_results)
            save_result(summary)
            append_to_results_log(summary, hypothesis=HYPOTHESIS,
                                  interpretation="(fill in after running)")
            all_results[model_name] = seed_results

        final_results[corruption] = all_results

        # Plot
        if len(all_results) >= 2:
            if corruption == "noise":
                plot_curves(
                    all_results, levels,
                    x_label="SNR (dB) — leftmost = clean",
                    x_extract=lambda l: 35 if l is None else l,
                    title="Exp 20 — accuracy vs additive WGN SNR",
                    out_path=FIGURES_DIR / "exp20_noise_curves.png",
                )
            elif corruption == "reverb":
                plot_curves(
                    all_results, levels,
                    x_label="RT60 (s) — 0 = anechoic",
                    x_extract=lambda l: float(l),
                    title="Exp 20 — accuracy vs reverb RT60",
                    out_path=FIGURES_DIR / "exp20_reverb_curves.png",
                )

    # ── Combined summary table ──────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("EXP 20 SUMMARY")
    print(f"{'='*60}")
    for corruption, all_results in final_results.items():
        if corruption == "noise":
            levels = SNR_DB_LEVELS
        else:
            levels = RT60_LEVELS
        print(f"\n  Corruption: {corruption}")
        header = "    model         " + "  ".join(f"{str(l):>6}" for l in levels)
        print(header)
        print("    " + "-" * (len(header) - 4))
        for name, seed_results in all_results.items():
            row = f"    {name:<13}"
            for l in levels:
                vals = [sr["level_accs"][l] for sr in seed_results]
                row += f"  {np.mean(vals):>6.4f}"
            print(row)
