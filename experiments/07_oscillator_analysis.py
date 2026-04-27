"""
Experiment 07: What are the oscillators actually computing?

The pure oscillator reservoir (ablation_no_hebb, W_rec=0) hits 48.2% on FSDD —
better than CNN/LSTM with zero gradient training. Why?

Hypothesis: log-spaced oscillators implement a temporal modulation filterbank.
Each oscillator resonates at its natural frequency ω_i, extracting the energy in
the mel input that fluctuates at that temporal rate. The x² power feature is the
amplitude modulation (AM) spectrum of the mel input. Ridge readout learns which
AM frequencies discriminate digit classes.

This analysis characterizes:
  1. Per-oscillator discriminability: F-statistic (one-way ANOVA, factor=digit label)
     vs. oscillator frequency — which temporal modulation rates carry most class info.
  2. Per-digit AM spectrum: mean x² power vs. oscillator frequency, per digit class.
  3. Cross-seed stability: does the discriminability pattern hold across random W_in seeds?
  4. Mel-band contribution: which mel bands drive the most discriminative oscillators?

Oscillator frequency conversion:
  ω (rad/frame) → Hz = ω × frame_rate / (2π) = ω × 100 / (2π) ≈ ω × 15.92 Hz
  Range: ω ∈ [0.5, 3.0] → [7.96, 47.7] Hz (temporal modulation frequency)

Phonetic temporal modulation ranges (from auditory neuroscience literature):
  Syllabic:  ~2–8 Hz    (sentence/syllable rhythm)
  Phonemic: ~8–20 Hz    (phoneme transitions, formant trajectories)
  Fine:     ~20–50 Hz   (sub-phonemic detail, voice onset, aspiration)
"""

import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from scripts.fsdd import load_split
from experiments.logmel_features import extract_logmel_batch
from models.wave_net import WaveNetwork

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS  = [0, 1, 2, 3, 4]
N      = 200

WAVE_KWARGS = dict(
    N=N, omega_lo=0.5, omega_hi=3.0, gamma=0.1,
    sigma_in=0.1, K=5, eta_hebb=0.005, eta_hom=0.1,
    target_act=0.1, w_decay=0.005, ridge_alpha=1.0,
    hebbian=False, homeostasis=False, random_coupling=False, tanh_units=False,
)

OMEGA_TO_HZ = 100.0 / (2 * np.pi)  # rad/frame → Hz (at 100 frames/s)

DIGIT_NAMES = ["zero", "one", "two", "three", "four",
               "five", "six", "seven", "eight", "nine"]

FIGURE_DIR = Path(__file__).resolve().parent.parent / "results" / "figures"
FIGURE_DIR.mkdir(exist_ok=True)


# ── Oscillator frequencies ────────────────────────────────────────────────────

def get_omega_hz(N, omega_lo, omega_hi):
    omega_rad = np.logspace(np.log10(omega_lo), np.log10(omega_hi), N)
    return omega_rad, omega_rad * OMEGA_TO_HZ


# ── Data loading ──────────────────────────────────────────────────────────────

def load_all_data():
    print("Loading data...")
    X_tr, y_tr, _ = load_split("train")
    X_v,  y_v,  _ = load_split("val")
    X_te, y_te, _ = load_split("test")

    Xm_all = torch.tensor(extract_logmel_batch(
        np.concatenate([X_tr, X_v, X_te])
    ))
    y_all = torch.tensor(np.concatenate([y_tr, y_v, y_te]))
    print(f"  Total: {len(y_all)} examples, {Xm_all.shape}")
    return Xm_all, y_all.numpy()


# ── Feature extraction ────────────────────────────────────────────────────────

def extract_power_features(model, Xm, batch_size=128):
    """Return (n_examples, N) mean-power features."""
    loader = DataLoader(
        TensorDataset(Xm, torch.zeros(len(Xm))),
        batch_size=batch_size, shuffle=False,
    )
    all_power = []
    with torch.no_grad():
        for Xm_b, _ in loader:
            states, mask = model.forward(Xm_b.to(DEVICE))
            B, T, N = states.shape
            power = torch.zeros(B, N, device=states.device)
            for b in range(B):
                sp = states[b, mask[b]]
                if len(sp) > 0:
                    power[b] = sp.pow(2).mean(0)
            all_power.append(power.cpu().numpy())
    return np.concatenate(all_power)  # (n, N)


# ── Per-seed analysis ─────────────────────────────────────────────────────────

def run_seed_analysis(seed, Xm_all, y_all):
    model = WaveNetwork(seed=seed, **WAVE_KWARGS).to(DEVICE)
    power = extract_power_features(model, Xm_all)  # (n, N)

    # Per-class mean power
    n_classes = 10
    class_mean = np.zeros((n_classes, N))
    for c in range(n_classes):
        mask = (y_all == c)
        class_mean[c] = power[mask].mean(0)

    # Per-oscillator F-statistic (one-way ANOVA)
    f_stats = np.zeros(N)
    for i in range(N):
        groups = [power[y_all == c, i] for c in range(n_classes)]
        f_stats[i], _ = stats.f_oneway(*groups)

    # W_in norm per oscillator (how much mel input each oscillator receives)
    win_norm = model.W_in.cpu().numpy()  # (N, 40)

    return class_mean, f_stats, win_norm


# ── Main analysis ─────────────────────────────────────────────────────────────

def main():
    Xm_all, y_all = load_all_data()
    omega_rad, omega_hz = get_omega_hz(N, omega_lo=0.5, omega_hi=3.0)

    print(f"\nRunning analysis across {len(SEEDS)} seeds...")
    all_class_means = []
    all_f_stats = []
    all_win_norms = []

    for seed in SEEDS:
        print(f"  seed {seed}...")
        cm, fs, wn = run_seed_analysis(seed, Xm_all, y_all)
        all_class_means.append(cm)
        all_f_stats.append(fs)
        all_win_norms.append(wn)

    # Average across seeds
    class_mean_avg = np.mean(all_class_means, axis=0)   # (10, N)
    f_stat_avg     = np.mean(all_f_stats,     axis=0)   # (N,)
    f_stat_std     = np.std(all_f_stats,      axis=0)

    print(f"\nOscillator frequency range: {omega_hz[0]:.1f}–{omega_hz[-1]:.1f} Hz")
    print(f"Max F-statistic: {f_stat_avg.max():.1f} at "
          f"ω={omega_hz[f_stat_avg.argmax()]:.1f} Hz")

    top_k = np.argsort(f_stat_avg)[::-1][:10]
    print("\nTop 10 most discriminative oscillator frequencies:")
    for rank, idx in enumerate(top_k):
        print(f"  #{rank+1}: ω={omega_hz[idx]:.1f} Hz (F={f_stat_avg[idx]:.1f})")

    # ── Figure 1: Discriminability curve ─────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.plot(omega_hz, f_stat_avg, color="#2563eb", lw=2, label="mean F (5 seeds)")
    ax.fill_between(omega_hz,
                    f_stat_avg - f_stat_std,
                    f_stat_avg + f_stat_std,
                    alpha=0.2, color="#2563eb", label="±1 SD across seeds")

    # Phonetic modulation rate bands
    bands = [
        (2,  8,  "#f59e0b", "syllabic\n2–8 Hz"),
        (8,  20, "#10b981", "phonemic\n8–20 Hz"),
        (20, 50, "#ef4444", "sub-phonemic\n20–50 Hz"),
    ]
    for lo, hi, color, label in bands:
        ax.axvspan(lo, hi, alpha=0.07, color=color)
        mid = (lo + hi) / 2
        ymax = ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else f_stat_avg.max()
        ax.text(mid, f_stat_avg.max() * 1.02, label, ha="center",
                fontsize=8, color=color)

    ax.set_xlabel("Oscillator frequency (Hz)")
    ax.set_ylabel("F-statistic (digit discriminability)")
    ax.set_title("Per-oscillator digit discriminability\nvs. temporal modulation frequency")
    ax.legend(fontsize=9)
    ax.set_xlim(omega_hz[0], omega_hz[-1])
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())

    # ── Figure 2: Per-digit AM spectrum heatmap ───────────────────────────────
    ax = axes[1]
    # Normalize each digit's spectrum by its own max for display
    cm_norm = class_mean_avg / (class_mean_avg.max(axis=1, keepdims=True) + 1e-8)

    im = ax.imshow(cm_norm, aspect="auto", origin="upper",
                   extent=[omega_hz[0], omega_hz[-1], 9.5, -0.5],
                   cmap="viridis")
    ax.set_yticks(range(10))
    ax.set_yticklabels(DIGIT_NAMES)
    ax.set_xlabel("Oscillator frequency (Hz)")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_title("Temporal AM spectrum per digit class\n(row-normalized mean x² power)")
    plt.colorbar(im, ax=ax, label="Normalized power")

    fig.tight_layout()
    out_path = FIGURE_DIR / "07a_discriminability_and_amspectrum.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {out_path}")
    plt.close(fig)

    # ── Figure 3: Digit tuning curves (individual) ────────────────────────────
    # 10 subplots — one per digit — showing mean ± sem power vs. oscillator freq
    fig, axes = plt.subplots(2, 5, figsize=(18, 7), sharey=False)
    axes = axes.flatten()

    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for c in range(10):
        ax = axes[c]
        # Per-seed mean power for this class
        per_seed_power = np.array([
            all_class_means[s][c] for s in range(len(SEEDS))
        ])  # (n_seeds, N)
        mean_c = per_seed_power.mean(0)
        sem_c  = per_seed_power.std(0) / np.sqrt(len(SEEDS))

        ax.fill_between(omega_hz, mean_c - sem_c, mean_c + sem_c,
                        alpha=0.3, color=colors[c])
        ax.plot(omega_hz, mean_c, color=colors[c], lw=1.5)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_title(f'"{DIGIT_NAMES[c]}" ({c})', fontsize=10)
        ax.set_xlabel("Freq (Hz)", fontsize=8)
        if c % 5 == 0:
            ax.set_ylabel("Mean x² power", fontsize=8)

    fig.suptitle("Temporal AM spectrum per digit class\n(mean ± SEM across 5 seeds)",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    out_path = FIGURE_DIR / "07b_digit_tuning_curves.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")
    plt.close(fig)

    # ── Figure 4: Cross-seed stability ────────────────────────────────────────
    # Show F-statistic for each seed separately to check consistency
    fig, ax = plt.subplots(figsize=(10, 4))
    seed_colors = plt.cm.Set2(np.linspace(0, 1, len(SEEDS)))
    for s, seed in enumerate(SEEDS):
        ax.plot(omega_hz, all_f_stats[s], alpha=0.5, lw=1,
                color=seed_colors[s], label=f"seed {seed}")
    ax.plot(omega_hz, f_stat_avg, color="black", lw=2.5,
            label="mean", zorder=10)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Oscillator frequency (Hz)")
    ax.set_ylabel("F-statistic")
    ax.set_title("Cross-seed stability of discriminability\n(each line = different random W_in)")
    ax.legend(fontsize=9, ncol=3)
    ax.set_xlim(omega_hz[0], omega_hz[-1])
    fig.tight_layout()
    out_path = FIGURE_DIR / "07c_cross_seed_stability.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")
    plt.close(fig)

    # ── Figure 5: Ridge weight magnitudes by oscillator frequency ─────────────
    # Train Ridge on full dataset for interpretability (all 3000 examples)
    from sklearn.linear_model import RidgeClassifier
    from sklearn.preprocessing import StandardScaler

    print("\nFitting Ridge on all data (for weight analysis)...")
    # Use seed 0 power features (representative)
    seed0_model = WaveNetwork(seed=0, **WAVE_KWARGS).to(DEVICE)
    power_all = extract_power_features(seed0_model, Xm_all)  # (n, N)
    # Only mean-power features (first N columns) for frequency analysis
    sc = StandardScaler()
    power_scaled = sc.fit_transform(power_all)
    clf = RidgeClassifier(alpha=1.0)
    clf.fit(power_scaled, y_all)
    # coef_: (10, N) — weight for each oscillator per digit class
    coef = clf.coef_  # (10, N)
    coef_abs_mean = np.abs(coef).mean(0)  # (N,) — mean importance per oscillator

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    ax = axes[0]
    ax.plot(omega_hz, coef_abs_mean, color="#7c3aed", lw=2)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Oscillator frequency (Hz)")
    ax.set_ylabel("Mean |Ridge weight| across digit classes")
    ax.set_title("Ridge readout weight magnitude\nvs. oscillator frequency (seed 0, power features)")
    ax.set_xlim(omega_hz[0], omega_hz[-1])

    ax = axes[1]
    # Per-class weight signed — which freq does each digit "want"?
    im = ax.imshow(coef, aspect="auto", origin="upper",
                   extent=[omega_hz[0], omega_hz[-1], 9.5, -0.5],
                   cmap="RdBu_r",
                   vmin=-np.abs(coef).max(), vmax=np.abs(coef).max())
    ax.set_yticks(range(10))
    ax.set_yticklabels(DIGIT_NAMES)
    ax.set_xlabel("Oscillator frequency (Hz)")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_title("Signed Ridge weights per digit class\n(red=positive, blue=negative)")
    plt.colorbar(im, ax=ax, label="Ridge weight")

    fig.tight_layout()
    out_path = FIGURE_DIR / "07d_ridge_weights.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")
    plt.close(fig)

    # ── Summary stats ─────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("ANALYSIS SUMMARY")
    print("="*60)

    # Correlation between F-statistic and Ridge weight magnitude
    rho, pval = stats.spearmanr(f_stat_avg, coef_abs_mean)
    print(f"\nSpearman r(F-stat, Ridge |weight|) = {rho:.3f}  (p={pval:.2e})")
    print("  → High r: discriminative oscillators get large readout weights")

    # Which frequency band is most discriminative?
    band_masks = {
        "syllabic (2–8 Hz)":       (omega_hz >= 2)  & (omega_hz < 8),
        "phonemic (8–20 Hz)":      (omega_hz >= 8)  & (omega_hz < 20),
        "sub-phonemic (20–50 Hz)": (omega_hz >= 20) & (omega_hz <= 50),
    }
    print("\nMean F-statistic by band:")
    for name, mask in band_masks.items():
        if mask.any():
            print(f"  {name}: {f_stat_avg[mask].mean():.2f} ± {f_stat_avg[mask].std():.2f}")

    # Per-digit peak modulation frequency
    print("\nPeak discriminative frequency per digit:")
    for c in range(10):
        per_seed = np.array([all_class_means[s][c] for s in range(len(SEEDS))])
        mean_c = per_seed.mean(0)
        peak_hz = omega_hz[mean_c.argmax()]
        print(f"  {DIGIT_NAMES[c]:>8}: peak AM power at {peak_hz:.1f} Hz")


if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    main()
