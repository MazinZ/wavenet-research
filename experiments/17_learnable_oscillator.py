"""
Experiment 17: End-to-end gradient training of oscillator natural frequencies.

The key question: when gradient descent optimizes the oscillator's natural
frequencies ω while keeping the ODE structure (damped harmonic oscillator),
what frequencies does it discover?

Three possible outcomes:
  (a) ω stays near log-spaced initialization → log-spacing is already optimal
  (b) ω clusters at specific frequencies → phonetic feature detectors emerge
  (c) ω spreads / shifts → gradient finds a different auditory filterbank

The oscillator ODE remains fixed:
  ẍ + 2γω ẋ + ω²x = I(t) + W_rec @ x
But ω is now a learnable parameter. W_in is dynamically scaled by ω²
(preserving the equilibrium-amplitude normalization). W_rec stays fixed (σ=50).

Comparison:
  Exp 12 (fixed ω): 90.1% ± 0.2%
  Exp 17 (learned ω): ?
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

from scripts.speech_commands import load_split as sc_load, N_CLASSES
from experiments.sc_logmel_features import extract_logmel_batch as sc_mel
from scripts.eval import save_result, append_to_results_log

DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS    = [0, 1, 2, 3, 4]
N        = 200
N_FRAMES = 98
SIGMA_IDX = 50
GAMMA     = 0.1
K         = 5          # ODE sub-steps per frame
SIGMA_IN  = 0.1

FIGURES_DIR = Path(__file__).resolve().parent.parent / "results" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

HYPOTHESIS = (
    "When gradient descent optimizes oscillator natural frequencies ω (keeping ODE "
    "structure fixed), what frequency distribution does it discover? Does it stay "
    "near log-spaced initialization, cluster at phonetically meaningful frequencies, "
    "or find a fundamentally different filterbank? Does accuracy improve over fixed ω?"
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


def get_omega_hz(log_omega_param, hop_sec=0.01):
    """Convert log_omega parameter to Hz."""
    omega = torch.exp(log_omega_param).detach().cpu().numpy()
    return omega / (2 * np.pi * hop_sec)


# ── Learnable oscillator ──────────────────────────────────────────────────────

class LearnableOscillator(nn.Module):
    """
    Damped harmonic oscillator bank with learnable natural frequencies ω.
    Backpropagates through ODE steps — ω is a gradient-trainable parameter.

    ω is parameterized as log_omega to ensure positivity.
    W_in_raw is fixed random; effective W_in = W_in_raw * ω² (dynamic scaling).
    W_rec is fixed σ=50 Gaussian coupling.
    """
    def __init__(self, N=200, n_mel=40, seed=0,
                 omega_lo=0.5, omega_hi=3.0,
                 gamma=GAMMA, sigma_in=SIGMA_IN, K=K):
        super().__init__()
        self.N      = N
        self.n_mel  = n_mel
        self.gamma  = gamma
        self.K      = K
        self.dt     = 1.0 / K

        # Learnable log_omega — initialized to log-spaced values
        omega_init = np.exp(np.linspace(np.log(omega_lo), np.log(omega_hi), N))
        self.log_omega = nn.Parameter(
            torch.tensor(np.log(omega_init), dtype=torch.float32)
        )

        # Fixed random W_in (not scaled — scaling applied dynamically via ω²)
        rng = np.random.default_rng(seed)
        W_in_raw = (rng.standard_normal((N, n_mel)) * sigma_in).astype(np.float32)
        self.register_buffer("W_in_raw", torch.tensor(W_in_raw))

        # Fixed W_rec (σ=50 Gaussian)
        W_rec = make_freq_neighbor_W_rec(N, sigma_idx=SIGMA_IDX)
        self.register_buffer("W_rec", W_rec)

    def forward(self, Xm: torch.Tensor):
        """
        Xm: (B, T, n_mel) — mel spectrogram
        Returns: states (B, T, N) — oscillator positions at each frame
        """
        B, T, _ = Xm.shape
        device  = Xm.device

        omega    = torch.exp(self.log_omega)           # (N,) — always positive
        omega_sq = omega ** 2                          # (N,)
        damp     = 2.0 * self.gamma * omega            # (N,)

        # Dynamic W_in: scale raw weights by ω² to normalize equilibrium amplitude
        W_in = self.W_in_raw * omega_sq.unsqueeze(1)  # (N, n_mel)

        x = torch.zeros(B, self.N, device=device)
        v = torch.zeros(B, self.N, device=device)

        x_history = []
        for t in range(T):
            u       = Xm[:, t, :]                     # (B, n_mel)
            I       = u @ W_in.T                      # (B, N)
            coupling = x @ self.W_rec.T               # (B, N)

            for _ in range(self.K):
                force = -omega_sq * x - damp * v + I + coupling
                v = v + self.dt * force
                x = x + self.dt * v
            x = x.clamp(-20.0, 20.0)
            x_history.append(x)

        return torch.stack(x_history, dim=1)           # (B, T, N)

    def get_omega_hz(self, hop_sec=0.01):
        omega = torch.exp(self.log_omega).detach().cpu().numpy()
        return omega / (2 * np.pi * hop_sec)


# ── CNN readout (same as Exp 12) ──────────────────────────────────────────────

class OscillatorCNN(nn.Module):
    def __init__(self, n_osc=200, n_classes=35, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_osc, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x)


class LearnableOscillatorCNN(nn.Module):
    """Joint model: learnable oscillator + CNN readout."""
    def __init__(self, N=200, n_mel=40, n_classes=35, seed=0):
        super().__init__()
        self.oscillator = LearnableOscillator(N=N, n_mel=n_mel, seed=seed)
        self.cnn        = OscillatorCNN(n_osc=N, n_classes=n_classes)

    def forward(self, Xm):
        states = self.oscillator(Xm)          # (B, T, N)
        traj   = states.permute(0, 2, 1)      # (B, N, T)
        return self.cnn(traj)

    def param_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Training ──────────────────────────────────────────────────────────────────

def train(Xm_tr, y_tr, Xm_v, y_v, Xm_te, y_te, seed,
          max_epochs=100, patience=15, batch_size=128):
    torch.manual_seed(seed)

    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    y_v_t  = torch.tensor(y_v,  dtype=torch.long)
    y_te_t = torch.tensor(y_te, dtype=torch.long)

    tr_ld = DataLoader(TensorDataset(Xm_tr, y_tr_t),
                       batch_size=batch_size, shuffle=True, drop_last=False)
    v_ld  = DataLoader(TensorDataset(Xm_v, y_v_t),
                       batch_size=batch_size, shuffle=False)
    te_ld = DataLoader(TensorDataset(Xm_te, y_te_t),
                       batch_size=batch_size, shuffle=False)

    model   = LearnableOscillatorCNN(N=N, seed=seed, n_classes=N_CLASSES).to(DEVICE)
    # Separate LRs: oscillator frequencies learn slower than CNN
    opt = torch.optim.Adam([
        {"params": model.oscillator.log_omega, "lr": 1e-4},
        {"params": model.cnn.parameters(),     "lr": 1e-3},
    ], weight_decay=1e-4)
    sched   = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5,
                                                          factor=0.5, min_lr=1e-6)
    loss_fn = nn.CrossEntropyLoss()

    best_val, best_state, patience_cnt = -1.0, None, 0
    omega_history = [model.oscillator.get_omega_hz().copy()]

    for epoch in range(1, max_epochs + 1):
        model.train()
        for Xm_b, yb in tr_ld:
            opt.zero_grad()
            logits = model(Xm_b.to(DEVICE))
            loss_fn(logits, yb.to(DEVICE)).backward()
            # Clip gradient on log_omega to prevent large frequency jumps
            nn.utils.clip_grad_norm_(model.oscillator.log_omega, max_norm=1.0)
            opt.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for Xm_b, yb in v_ld:
                correct += (model(Xm_b.to(DEVICE)).argmax(1).cpu() == yb).sum().item()
                total   += len(yb)
        val_acc = correct / total
        sched.step(1 - val_acc)

        omega_history.append(model.oscillator.get_omega_hz().copy())

        if val_acc > best_val:
            best_val     = val_acc
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                break

        if epoch % 10 == 0:
            omega = model.oscillator.get_omega_hz()
            print(f"    ep {epoch:3d}: val={val_acc:.4f}  best={best_val:.4f}  "
                  f"ω=[{omega.min():.1f},{omega.max():.1f}] Hz")

    model.load_state_dict(best_state)
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for Xm_b, yb in te_ld:
            correct += (model(Xm_b.to(DEVICE)).argmax(1).cpu() == yb).sum().item()
            total   += len(yb)

    return float(best_val), float(correct / total), epoch, model, np.array(omega_history)


# ── Analysis figures ──────────────────────────────────────────────────────────

def plot_omega_evolution(omega_history, seed, omega_init_hz):
    """Show how learned frequencies evolve during training."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Left: initial vs final frequency distribution
    omega_final = omega_history[-1]
    ax1.scatter(np.arange(N), omega_init_hz, s=4, alpha=0.5, label="Initial (log-spaced)", color="blue")
    ax1.scatter(np.arange(N), omega_final,   s=4, alpha=0.5, label="Learned", color="red")
    ax1.set_xlabel("Oscillator index")
    ax1.set_ylabel("Natural frequency (Hz)")
    ax1.set_title(f"Initial vs learned frequencies (seed {seed})")
    ax1.legend()

    # Right: histogram comparison
    ax2.hist(omega_init_hz, bins=30, alpha=0.5, label="Initial", color="blue", density=True)
    ax2.hist(omega_final,   bins=30, alpha=0.5, label="Learned", color="red",  density=True)
    ax2.set_xlabel("Natural frequency (Hz)")
    ax2.set_ylabel("Density")
    ax2.set_title(f"Frequency distribution: initial vs learned (seed {seed})")
    ax2.legend()

    plt.tight_layout()
    out = FIGURES_DIR / f"exp17_omega_evolution_seed{seed}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    return out


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    dummy = LearnableOscillatorCNN()
    print(f"LearnableOscillatorCNN total params: {dummy.param_count():,}")
    print(f"  of which log_omega: {N} (learnable frequencies)")
    print(f"\nReference: Exp 12 fixed ω → 90.1% ± 0.2%")

    # Initial omega in Hz for reference
    omega_init = np.exp(np.linspace(np.log(0.5), np.log(3.0), N))
    omega_init_hz = omega_init / (2 * np.pi * 0.01)
    print(f"Initial ω range: {omega_init_hz.min():.1f}–{omega_init_hz.max():.1f} Hz (log-spaced)")

    print("\nLoading SC data...")
    X_tr, y_tr, _ = sc_load("train")
    X_v,  y_v,  _ = sc_load("val")
    X_te, y_te, _ = sc_load("test")

    print("Extracting mel features...")
    Xm_tr = torch.tensor(sc_mel(X_tr))
    Xm_v  = torch.tensor(sc_mel(X_v))
    Xm_te = torch.tensor(sc_mel(X_te))

    results       = []
    all_omega_final = []

    for seed in SEEDS:
        print(f"\n  seed {seed}:")
        torch.manual_seed(seed); np.random.seed(seed)

        mv, mt, ep, model, omega_hist = train(
            Xm_tr, y_tr, Xm_v, y_v, Xm_te, y_te, seed=seed)

        omega_final = omega_hist[-1]
        all_omega_final.append(omega_final)
        plot_omega_evolution(omega_hist, seed, omega_init_hz)

        results.append({
            "seed": seed, "val_acc": mv, "test_acc": mt,
            "stopped_epoch": ep,
            "omega_final_mean_hz": float(omega_final.mean()),
            "omega_final_std_hz":  float(omega_final.std()),
            "omega_final_min_hz":  float(omega_final.min()),
            "omega_final_max_hz":  float(omega_final.max()),
        })
        print(f"    val={mv:.4f}  test={mt:.4f}  (ep {ep})")
        print(f"    learned ω: [{omega_final.min():.1f}, {omega_final.max():.1f}] Hz "
              f"(init: [{omega_init_hz.min():.1f}, {omega_init_hz.max():.1f}] Hz)")

    # Summary figure: all seeds overlaid
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Learned oscillator frequencies — all seeds", fontsize=12)
    colors = plt.cm.tab10(np.linspace(0, 1, len(SEEDS)))
    for i, (omega_f, seed) in enumerate(zip(all_omega_final, SEEDS)):
        ax1.plot(np.sort(omega_f), np.linspace(0, 1, N),
                 color=colors[i], lw=1.5, label=f"seed {seed}")
    ax1.plot(np.sort(omega_init_hz), np.linspace(0, 1, N),
             "k--", lw=2, label="Initial (log-spaced)")
    ax1.set_xlabel("Frequency (Hz)"); ax1.set_ylabel("Cumulative fraction")
    ax1.set_title("CDF: initial vs learned (all seeds)"); ax1.legend(fontsize=8)

    for i, (omega_f, seed) in enumerate(zip(all_omega_final, SEEDS)):
        ax2.hist(omega_f, bins=30, alpha=0.3, color=colors[i], density=True)
    ax2.hist(omega_init_hz, bins=30, alpha=0, edgecolor="black",
             lw=2, histtype="step", density=True, label="Initial")
    ax2.set_xlabel("Frequency (Hz)"); ax2.set_ylabel("Density")
    ax2.set_title("Frequency histogram: all seeds"); ax2.legend()

    plt.tight_layout()
    out = FIGURES_DIR / "exp17_omega_all_seeds.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSummary figure: {out}")

    vals  = [r["val_acc"]  for r in results]
    tests = [r["test_acc"] for r in results]
    summary = {
        "name": "sc_learnable_oscillator_cnn",
        "val_acc_mean":  float(np.mean(vals)),
        "val_acc_std":   float(np.std(vals, ddof=1)),
        "test_acc_mean": float(np.mean(tests)),
        "test_acc_std":  float(np.std(tests, ddof=1)),
        "test_acc_min":  float(np.min(tests)),
        "test_acc_max":  float(np.max(tests)),
        "n_seeds": len(results),
        "seed_results": results,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "notes": (f"Learnable ω (log_omega param, lr=1e-4) + OscillatorCNN (lr=1e-3). "
                  f"W_in scaled by ω², W_rec fixed σ={SIGMA_IDX}. batch=128. SC."),
    }
    save_result(summary)
    append_to_results_log(summary, hypothesis=HYPOTHESIS,
                          interpretation="(fill in after running)")

    print(f"\n{'='*60}")
    print(f"RESULT: {summary['test_acc_mean']:.4f} ± {summary['test_acc_std']:.4f}")
    print(f"vs Exp 12 fixed ω:  90.1%  (Δ={summary['test_acc_mean']-0.9014:+.4f})")
