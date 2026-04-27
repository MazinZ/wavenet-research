"""
Experiment 19: Time-warp invariance of oscillator vs mel vs raw front-ends.

Hypothesis
----------
A global time-stretch (pitch-preserving, phase-vocoder) shifts the temporal AM
rates of speech by 1/rate. Because oscillators are log-spaced in modulation
frequency, this AM-rate shift becomes a TRANSLATION along the oscillator-index
axis of the (N_osc, T) oscillogram. Mel features (formant frequencies) are
preserved by the phase vocoder, so mel sees only a time-axis stretch, not a
freq-axis translation. Raw waveform sees an arbitrary time warp.

Prediction (most → least time-warp robust):
  oscillator + 1D CNN  <  mel + 2D CNN  <  raw + 1D CNN
  (oscillator+2D CNN, once Exp 18 lands, should be even flatter than 1D)

Falsifiable: train all three on 1.0× audio, evaluate on test sets stretched at
rates [0.7, 0.85, 1.0, 1.15, 1.3]. The shape of accuracy degradation curves IS
the result.

Convention: rate > 1.0 = faster speech (output shorter); rate < 1.0 = slower
(output longer). Stretched audio is pad-or-truncated to N_SAMPLES so all models
receive identical input length — slow audio loses tail content equally for all.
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

try:
    import librosa
except ImportError:
    raise SystemExit(
        "librosa is required for Experiment 19. Install with:\n"
        "  .venv/bin/pip install librosa"
    )

from scripts.speech_commands import load_split as sc_load, N_CLASSES, N_SAMPLES, SR
from experiments.sc_logmel_features import extract_logmel_batch as sc_mel, N_FRAMES
from scripts.eval import save_result, append_to_results_log
from models.wave_net import WaveNetwork

DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS         = [0, 1, 2, 3, 4]
N             = 200
SIGMA_IDX     = 50
STRETCH_RATES = [0.7, 0.85, 1.0, 1.15, 1.3]   # >1.0 = faster speech (librosa convention)

WAVE_KWARGS = dict(
    N=N, omega_lo=0.5, omega_hi=3.0, gamma=0.1,
    sigma_in=0.1, K=5, eta_hebb=0.005, eta_hom=0.1,
    target_act=0.1, w_decay=0.005, ridge_alpha=1.0,
    hebbian=False, homeostasis=False, random_coupling=False, tanh_units=False,
)

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "exp19_stretched"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR = Path(__file__).resolve().parent.parent / "results" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

HYPOTHESIS = (
    "Log-spaced oscillator features convert global time-stretch into a "
    "translation along the oscillator-index axis. Test: train raw+CNN, mel+CNN, "
    "and oscillator+1D-CNN on 1.0× SC audio; evaluate on test audio stretched "
    "at rates in [0.7, 1.3]. Predict: oscillator degrades least, raw degrades most."
)


# ── Time-stretch + caching ────────────────────────────────────────────────────

def _stretch_one(x: np.ndarray, rate: float, target_len: int = N_SAMPLES) -> np.ndarray:
    """Phase-vocoder time-stretch, then pad-or-truncate to target_len."""
    if rate == 1.0:
        out = x.astype(np.float32, copy=True)
    else:
        out = librosa.effects.time_stretch(x.astype(np.float32), rate=rate)
    if len(out) >= target_len:
        return out[:target_len].astype(np.float32, copy=False)
    return np.pad(out, (0, target_len - len(out))).astype(np.float32, copy=False)


def stretch_test_audio(X_te: np.ndarray, rate: float) -> np.ndarray:
    """Cached stretched test audio, (N, 16000) float32."""
    cache = CACHE_DIR / f"X_te_rate_{rate:.2f}.npy"
    if cache.exists():
        return np.load(cache)
    print(f"    stretching test audio @ rate={rate:.2f} ({len(X_te)} clips)...")
    out = np.stack([_stretch_one(x, rate) for x in X_te]).astype(np.float32)
    np.save(cache, out)
    return out


# ── Frequency-neighbor recurrent matrix (from Exp 11/12) ──────────────────────

def make_freq_neighbor_W_rec(N_, sigma_idx, spectral_radius=0.5):
    idx  = np.arange(N_)
    diff = (idx[:, None] - idx[None, :]).astype(np.float32)
    W    = np.exp(-diff ** 2 / (2 * sigma_idx ** 2))
    np.fill_diagonal(W, 0.0)
    sr = np.max(np.abs(np.linalg.eigvals(W)))
    if sr > 0:
        W *= spectral_radius / sr
    return torch.tensor(W)


# ── Models (copied from Exps 08, 12, 13 — self-contained per project policy) ──

class CNN1D_Raw(nn.Module):
    """Raw waveform 1D CNN — Exp 08."""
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
        return self.net(x.unsqueeze(1))   # (B, 16000) → (B, 1, 16000)


class MelCNN(nn.Module):
    """2D CNN on mel spectrogram — Exp 13. Input: (B, 1, 98, 40)."""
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
    """1D CNN on oscillogram (oscillators-as-channels) — Exp 12. Input: (B, N, T)."""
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
    """2D CNN on oscillogram (oscillogram-as-image). Input: (B, 1, N_osc, T) = (B, 1, 200, 98).

    The key architecture for the time-warp hypothesis: 2D conv is translation-equivariant
    along BOTH the oscillator-index axis (where time-stretch shows up as a shift, due to
    log-spacing of ω) and the time axis. Same channel widths and depth as MelCNN —
    parameter-matched so the comparison isolates the equivariance effect, not capacity.
    """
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


# ── Oscillator trajectory extraction ──────────────────────────────────────────

def osc_trajectories(osc_model, Xm: torch.Tensor, batch_size=256) -> torch.Tensor:
    """(B, T, n_mel) → (B, N, T) on CPU (held until eval)."""
    out = torch.empty(len(Xm), N, N_FRAMES)
    for s in range(0, len(Xm), batch_size):
        e = min(s + batch_size, len(Xm))
        with torch.no_grad():
            states, _ = osc_model.forward(Xm[s:e].to(DEVICE))   # (b, T, N)
        out[s:e] = states.permute(0, 2, 1).cpu()
    return out


# ── Generic train + multi-rate eval loop ──────────────────────────────────────

def train_then_eval(
    model: nn.Module,
    tr_loader, v_loader,
    eval_loaders_by_rate: dict,        # rate → DataLoader
    max_epochs=60, patience=10, lr=1e-3, wd=1e-4,
):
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

    rate_accs = {}
    with torch.no_grad():
        for rate, loader in eval_loaders_by_rate.items():
            c = t = 0
            for xb, yb in loader:
                c += (model(xb.to(DEVICE)).argmax(1).cpu() == yb).sum().item()
                t += len(yb)
            rate_accs[rate] = c / t

    return float(best_val), rate_accs, epoch


# ── Per-model runners ─────────────────────────────────────────────────────────

def run_raw_cnn(seed, X_tr, y_tr, X_v, y_v, X_te_by_rate, y_te, batch_size=256):
    torch.manual_seed(seed); np.random.seed(seed)
    tr_ld = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
                       batch_size=batch_size, shuffle=True, num_workers=2)
    v_ld  = DataLoader(TensorDataset(torch.tensor(X_v),  torch.tensor(y_v)),
                       batch_size=512, shuffle=False, num_workers=2)
    eval_lds = {
        rate: DataLoader(
            TensorDataset(torch.tensor(X_te_by_rate[rate]), torch.tensor(y_te)),
            batch_size=512, shuffle=False, num_workers=2)
        for rate in STRETCH_RATES
    }
    model = CNN1D_Raw().to(DEVICE)
    return train_then_eval(model, tr_ld, v_ld, eval_lds)


def run_mel_cnn(seed, Xm_tr, y_tr, Xm_v, y_v, Xm_te_by_rate, y_te, batch_size=256):
    torch.manual_seed(seed); np.random.seed(seed)
    def to_img(xm): return xm.unsqueeze(1).float()
    tr_ld = DataLoader(TensorDataset(to_img(Xm_tr), torch.tensor(y_tr)),
                       batch_size=batch_size, shuffle=True)
    v_ld  = DataLoader(TensorDataset(to_img(Xm_v), torch.tensor(y_v)),
                       batch_size=512, shuffle=False)
    eval_lds = {
        rate: DataLoader(
            TensorDataset(to_img(Xm_te_by_rate[rate]), torch.tensor(y_te)),
            batch_size=512, shuffle=False)
        for rate in STRETCH_RATES
    }
    model = MelCNN().to(DEVICE)
    return train_then_eval(model, tr_ld, v_ld, eval_lds)


def run_osc_cnn(seed, Xm_tr, y_tr, Xm_v, y_v, Xm_te_by_rate, y_te, batch_size=256):
    torch.manual_seed(seed); np.random.seed(seed)
    osc = WaveNetwork(seed=seed, **WAVE_KWARGS).to(DEVICE)
    osc.W_rec = make_freq_neighbor_W_rec(N, sigma_idx=SIGMA_IDX, spectral_radius=0.5).to(DEVICE)

    print(f"    extracting osc trajectories (train/val)...")
    Tr_traj = osc_trajectories(osc, Xm_tr)
    V_traj  = osc_trajectories(osc, Xm_v)
    print(f"    extracting osc trajectories (test, {len(STRETCH_RATES)} rates)...")
    Te_traj_by_rate = {rate: osc_trajectories(osc, Xm_te_by_rate[rate]) for rate in STRETCH_RATES}

    tr_ld = DataLoader(TensorDataset(Tr_traj, torch.tensor(y_tr)),
                       batch_size=batch_size, shuffle=True)
    v_ld  = DataLoader(TensorDataset(V_traj,  torch.tensor(y_v)),
                       batch_size=512, shuffle=False)
    eval_lds = {
        rate: DataLoader(TensorDataset(Te_traj_by_rate[rate], torch.tensor(y_te)),
                         batch_size=512, shuffle=False)
        for rate in STRETCH_RATES
    }
    model = OscillatorCNN().to(DEVICE)
    return train_then_eval(model, tr_ld, v_ld, eval_lds)


def run_osc_cnn_2d(seed, Xm_tr, y_tr, Xm_v, y_v, Xm_te_by_rate, y_te, batch_size=256):
    """2D CNN over oscillogram — the architecture that should benefit most from
    log-tonotopy time-warp invariance (translation-equivariant along oscillator axis)."""
    torch.manual_seed(seed); np.random.seed(seed)
    osc = WaveNetwork(seed=seed, **WAVE_KWARGS).to(DEVICE)
    osc.W_rec = make_freq_neighbor_W_rec(N, sigma_idx=SIGMA_IDX, spectral_radius=0.5).to(DEVICE)

    print(f"    extracting osc trajectories (train/val)...")
    Tr_traj = osc_trajectories(osc, Xm_tr).unsqueeze(1)   # (B, 1, N, T)
    V_traj  = osc_trajectories(osc, Xm_v).unsqueeze(1)
    print(f"    extracting osc trajectories (test, {len(STRETCH_RATES)} rates)...")
    Te_traj_by_rate = {rate: osc_trajectories(osc, Xm_te_by_rate[rate]).unsqueeze(1)
                       for rate in STRETCH_RATES}

    tr_ld = DataLoader(TensorDataset(Tr_traj, torch.tensor(y_tr)),
                       batch_size=batch_size, shuffle=True)
    v_ld  = DataLoader(TensorDataset(V_traj,  torch.tensor(y_v)),
                       batch_size=512, shuffle=False)
    eval_lds = {
        rate: DataLoader(TensorDataset(Te_traj_by_rate[rate], torch.tensor(y_te)),
                         batch_size=512, shuffle=False)
        for rate in STRETCH_RATES
    }
    model = OscillatorCNN2D().to(DEVICE)
    return train_then_eval(model, tr_ld, v_ld, eval_lds)


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_degradation(all_results: dict, out_path: Path):
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {"raw_cnn": "#888", "mel_cnn": "#1f77b4",
              "osc_cnn": "#d62728", "osc_cnn_2d": "#9467bd"}
    labels = {"raw_cnn":   "raw + 1D CNN",
              "mel_cnn":   "mel + 2D CNN",
              "osc_cnn":   "oscillator + 1D CNN",
              "osc_cnn_2d": "oscillator + 2D CNN"}
    for name, seed_results in all_results.items():
        rates = STRETCH_RATES
        means = np.array([np.mean([sr["rate_accs"][r] for sr in seed_results]) for r in rates])
        stds  = np.array([np.std ([sr["rate_accs"][r] for sr in seed_results], ddof=1)
                          if len(seed_results) > 1 else 0.0 for r in rates])
        ax.plot(rates, means, "-o", color=colors.get(name, None), label=labels.get(name, name))
        ax.fill_between(rates, means - stds, means + stds, alpha=0.15,
                        color=colors.get(name, None))
    ax.axvline(1.0, ls=":", color="k", alpha=0.4, label="train rate (1.0×)")
    ax.set_xlabel("speech rate multiplier (>1 = faster)")
    ax.set_ylabel("test accuracy")
    ax.set_title("Exp 19 — accuracy vs speech-rate stretch (train: 1.0× only)")
    ax.legend(loc="lower center")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    print(f"  saved {out_path}")


# ── Summarize seed_results into the standard project schema ───────────────────

def summarize(name, seed_results):
    by_rate = {r: [sr["rate_accs"][r] for sr in seed_results] for r in STRETCH_RATES}
    val_accs = [sr["val_acc"] for sr in seed_results]
    # Standard fields use rate=1.0 as the "test_acc" headline
    headline = by_rate[1.0]
    summary = {
        "name": f"exp19_{name}",
        "val_acc_mean":  float(np.mean(val_accs)),
        "val_acc_std":   float(np.std(val_accs, ddof=1)) if len(val_accs) > 1 else 0.0,
        "test_acc_mean": float(np.mean(headline)),
        "test_acc_std":  float(np.std(headline, ddof=1)) if len(headline) > 1 else 0.0,
        "test_acc_min":  float(np.min(headline)),
        "test_acc_max":  float(np.max(headline)),
        "n_seeds": len(seed_results),
        "seed_results": seed_results,
        "rate_acc_mean": {f"{r:.2f}": float(np.mean(by_rate[r])) for r in STRETCH_RATES},
        "rate_acc_std":  {f"{r:.2f}":
                          float(np.std(by_rate[r], ddof=1)) if len(by_rate[r]) > 1 else 0.0
                          for r in STRETCH_RATES},
        "stretch_rates": STRETCH_RATES,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "notes": (f"Trained on 1.0× SC train, evaluated on test stretched at rates "
                  f"{STRETCH_RATES} via librosa phase vocoder; pad/truncate to {N_SAMPLES}."),
    }
    return summary


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--models", nargs="+",
                   default=["raw_cnn", "mel_cnn", "osc_cnn", "osc_cnn_2d"],
                   choices=["raw_cnn", "mel_cnn", "osc_cnn", "osc_cnn_2d"])
    p.add_argument("--rates", nargs="+", type=float, default=None,
                   help="override STRETCH_RATES")
    args = p.parse_args()

    if args.rates is not None:
        STRETCH_RATES = args.rates  # type: ignore  # noqa: F811

    print(f"Device: {DEVICE}")
    print(f"Stretch rates: {STRETCH_RATES}")
    print(f"Seeds: {args.seeds}, models: {args.models}")
    print(f"\nReference (Exp 12/13/08, no stretch):")
    print(f"  raw+CNN     81.2% ± 0.8%")
    print(f"  mel+CNN     85.2% ± 0.5%")
    print(f"  osc+1DCNN   90.1% ± 0.2%")

    print("\nLoading SC data...")
    X_tr, y_tr, _ = sc_load("train")
    X_v,  y_v,  _ = sc_load("val")
    X_te, y_te, _ = sc_load("test")
    print(f"  train {X_tr.shape}, val {X_v.shape}, test {X_te.shape}")

    print("Stretching test audio at each rate (cached)...")
    X_te_by_rate = {r: stretch_test_audio(X_te, r) for r in STRETCH_RATES}

    print("Extracting mel features for train/val + each stretched test...")
    Xm_tr = torch.tensor(sc_mel(X_tr))
    Xm_v  = torch.tensor(sc_mel(X_v))
    Xm_te_by_rate = {r: torch.tensor(sc_mel(X_te_by_rate[r])) for r in STRETCH_RATES}

    all_results = {}

    for model_name in args.models:
        print(f"\n{'='*60}\n{model_name}\n{'='*60}")
        seed_results = []
        for seed in args.seeds:
            print(f"\n  seed {seed}:")
            if model_name == "raw_cnn":
                bv, ra, ep = run_raw_cnn(seed, X_tr, y_tr, X_v, y_v, X_te_by_rate, y_te)
            elif model_name == "mel_cnn":
                bv, ra, ep = run_mel_cnn(seed, Xm_tr, y_tr, Xm_v, y_v, Xm_te_by_rate, y_te)
            elif model_name == "osc_cnn":
                bv, ra, ep = run_osc_cnn(seed, Xm_tr, y_tr, Xm_v, y_v, Xm_te_by_rate, y_te)
            elif model_name == "osc_cnn_2d":
                bv, ra, ep = run_osc_cnn_2d(seed, Xm_tr, y_tr, Xm_v, y_v, Xm_te_by_rate, y_te)
            else:
                raise ValueError(model_name)
            print(f"    val={bv:.4f}  rate_accs=" +
                  "  ".join(f"{r:.2f}={ra[r]:.4f}" for r in STRETCH_RATES) +
                  f"  (ep {ep})")
            seed_results.append({"seed": seed, "val_acc": bv, "rate_accs": ra,
                                  "stopped_epoch": ep})

        summary = summarize(model_name, seed_results)
        save_result(summary)
        append_to_results_log(summary, hypothesis=HYPOTHESIS,
                              interpretation="(fill in after running)")
        all_results[model_name] = seed_results

    # ── Plot degradation curves ───────────────────────────────────────────────
    if len(all_results) >= 2:
        plot_degradation(all_results, FIGURES_DIR / "exp19_degradation_curves.png")

    # ── Print summary table ───────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"EXP 19 SUMMARY — accuracy by stretch rate")
    print(f"{'='*60}")
    header = "  model         " + "  ".join(f"{r:>6.2f}" for r in STRETCH_RATES)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for name, seed_results in all_results.items():
        row = f"  {name:<13}"
        for r in STRETCH_RATES:
            vals = [sr["rate_accs"][r] for sr in seed_results]
            row += f"  {np.mean(vals):.4f}"
        print(row)

    print("\nDegradation (Δ vs 1.0×):")
    for name, seed_results in all_results.items():
        ref = np.mean([sr["rate_accs"][1.0] for sr in seed_results])
        worst = min(np.mean([sr["rate_accs"][r] for sr in seed_results])
                    for r in STRETCH_RATES if r != 1.0)
        print(f"  {name:<13}  best={ref:.4f}  worst={worst:.4f}  Δ={ref - worst:+.4f}")
