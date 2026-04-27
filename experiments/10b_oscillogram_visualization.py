"""
Experiment 10b: Oscillogram visualization — what does the oscillator see?

Creates the paper intuition figure showing what information the oscillator
extracts vs a standard mel spectrogram.

Three panels:
  A. Mel spectrogram vs oscillogram for 4 FSDD digits (zero, one, five, nine)
  B. Coupling effect: same utterance with σ=0, σ=20, σ=50
  C. Speaker invariance: same digit from two speakers (jackson vs nicolas)

The oscillogram is the (N_osc × T) matrix of x²(t) — power at each
oscillator frequency over time. This is the exact input the Exp 12 CNN reads.
"""

import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from scripts.fsdd import load_split, FSDD_RECORDINGS, parse_filename, SAMPLE_RATE
from experiments.logmel_features import extract_logmel_batch
from models.wave_net import WaveNetwork

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FIGURES_DIR = Path(__file__).resolve().parent.parent / "results" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

N        = 200
OMEGA_LO = 0.5
OMEGA_HI = 3.0
HOP_SEC  = 0.01  # 10ms per frame

WAVE_KWARGS = dict(
    N=N, omega_lo=OMEGA_LO, omega_hi=OMEGA_HI, gamma=0.1,
    sigma_in=0.1, K=5, eta_hebb=0.005, eta_hom=0.1,
    target_act=0.1, w_decay=0.005, ridge_alpha=1.0,
    hebbian=False, homeostasis=False, random_coupling=False, tanh_units=False,
)

DIGIT_NAMES = ["zero", "one", "two", "three", "four",
               "five", "six", "seven", "eight", "nine"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_omega_hz(N, omega_lo, omega_hi, hop_sec=HOP_SEC):
    """Log-spaced oscillator frequencies in Hz."""
    omegas = np.exp(np.linspace(np.log(omega_lo), np.log(omega_hi), N))
    return omegas / (2 * np.pi * hop_sec)


def make_freq_neighbor_W_rec(N, sigma_idx, spectral_radius=0.5):
    idx  = np.arange(N)
    diff = (idx[:, None] - idx[None, :]).astype(np.float32)
    W    = np.exp(-diff ** 2 / (2 * sigma_idx ** 2))
    np.fill_diagonal(W, 0.0)
    sr = np.max(np.abs(np.linalg.eigvals(W)))
    if sr > 0:
        W *= spectral_radius / sr
    return torch.tensor(W)


def get_oscillogram(mel_batch, sigma_idx=0, seed=0):
    """
    Run frozen oscillator on mel batch, return power trajectories.
    mel_batch: (B, T, n_mel) tensor
    Returns: (B, N, T) numpy — oscillator power (x²) at each freq × time
    """
    model = WaveNetwork(seed=seed, **WAVE_KWARGS).to(DEVICE)
    if sigma_idx > 0:
        W_rec = make_freq_neighbor_W_rec(N, sigma_idx).to(DEVICE)
        model.W_rec = W_rec
    with torch.no_grad():
        states, _ = model.forward(mel_batch.to(DEVICE))  # (B, T, N)
    power = (states ** 2).cpu().numpy()                   # (B, T, N)
    return power.transpose(0, 2, 1)                       # (B, N, T)


def load_fsdd_by_digit_speaker(digit, speaker):
    """Load all wav files for a given digit+speaker from FSDD recordings."""
    from scripts.fsdd import load_wav_16bit_pcm, normalize_length
    files = sorted(FSDD_RECORDINGS.glob(f"{digit}_{speaker}_*.wav"))
    if not files:
        raise FileNotFoundError(f"No files for digit={digit}, speaker={speaker}")
    x = load_wav_16bit_pcm(files[0])
    x = normalize_length(x)
    return x, files[0].name


# ── Figure A: Mel vs Oscillogram for 4 digits ─────────────────────────────────

def make_figure_a():
    """Side-by-side mel spectrogram vs oscillogram for 4 FSDD digits."""
    digits    = [0, 1, 5, 9]
    speaker   = "jackson"
    sigma_idx = 50

    wavs, labels = [], []
    for d in digits:
        x, fname = load_fsdd_by_digit_speaker(d, speaker)
        wavs.append(x)
        labels.append(DIGIT_NAMES[d])

    X = np.stack(wavs)
    Xm = torch.tensor(extract_logmel_batch(X))   # (4, T, 40)
    osc = get_oscillogram(Xm, sigma_idx=sigma_idx) # (4, N, T)
    mel = Xm.numpy()                               # (4, T, 40)

    omega_hz = get_omega_hz(N, OMEGA_LO, OMEGA_HI)
    T        = mel.shape[1]
    t_axis   = np.arange(T) * HOP_SEC

    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    fig.suptitle("Mel spectrogram vs Oscillogram — 4 FSDD digits (speaker: jackson)",
                 fontsize=13, y=1.01)

    for col, (d_idx, label) in enumerate(zip(range(4), labels)):
        # Row 0: mel spectrogram
        ax = axes[0, col]
        ax.imshow(mel[d_idx].T, aspect="auto", origin="lower",
                  extent=[0, t_axis[-1], 0, 40], cmap="magma")
        ax.set_title(f'"{label}"', fontsize=12)
        ax.set_xlabel("Time (s)" if col == 0 else "")
        ax.set_ylabel("Mel bin" if col == 0 else "")
        if col > 0:
            ax.set_yticks([])

        # Row 1: oscillogram (log power)
        ax = axes[1, col]
        osc_db = np.log1p(osc[d_idx])
        ax.imshow(osc_db, aspect="auto", origin="lower",
                  extent=[0, t_axis[-1], omega_hz[0], omega_hz[-1]], cmap="inferno")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Osc. freq (Hz)" if col == 0 else "")
        if col > 0:
            ax.set_yticks([])

    axes[0, 0].set_ylabel("Mel bin\n(acoustic freq)")
    axes[1, 0].set_ylabel("Osc. freq (Hz)\n(modulation freq)")

    fig.text(0.01, 0.75, "Mel\nspectrogram", fontsize=10, va="center",
             ha="left", color="dimgray")
    fig.text(0.01, 0.27, "Oscillogram\n(σ=50)", fontsize=10, va="center",
             ha="left", color="dimgray")

    plt.tight_layout()
    out = FIGURES_DIR / "exp10b_mel_vs_oscillogram.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


# ── Figure B: Coupling effect (σ=0, 20, 50) ───────────────────────────────────

def make_figure_b():
    """Show how coupling bandwidth shapes the oscillogram."""
    digit   = 9   # "nine" — clear temporal modulation
    speaker = "jackson"
    sigmas  = [0, 20, 50]
    labels  = ["No coupling (σ=0)", "Narrow (σ=20)", "Optimal (σ=50)"]

    x, _ = load_fsdd_by_digit_speaker(digit, speaker)
    X    = np.stack([x])
    Xm   = torch.tensor(extract_logmel_batch(X))   # (1, T, 40)

    omega_hz = get_omega_hz(N, OMEGA_LO, OMEGA_HI)
    T        = Xm.shape[1]
    t_axis   = np.arange(T) * HOP_SEC

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle(f'Coupling bandwidth effect — FSDD digit "nine" (jackson)',
                 fontsize=12)

    for ax, sigma, label in zip(axes, sigmas, labels):
        osc    = get_oscillogram(Xm, sigma_idx=sigma)  # (1, N, T)
        osc_db = np.log1p(osc[0])
        im = ax.imshow(osc_db, aspect="auto", origin="lower",
                       extent=[0, t_axis[-1], omega_hz[0], omega_hz[-1]],
                       cmap="inferno")
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("Time (s)")
        if ax is axes[0]:
            ax.set_ylabel("Oscillator freq (Hz)")
        else:
            ax.set_yticks([])
        plt.colorbar(im, ax=ax, label="log(1+x²)")

    plt.tight_layout()
    out = FIGURES_DIR / "exp10b_coupling_effect.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


# ── Figure C: Speaker invariance ──────────────────────────────────────────────

def make_figure_c():
    """Same digit, two speakers — oscillogram vs mel."""
    digit    = 0  # "zero" — long vowel, distinctive
    speakers = ["jackson", "nicolas"]
    sigma    = 50

    wavs = []
    for sp in speakers:
        x, _ = load_fsdd_by_digit_speaker(digit, sp)
        wavs.append(x)

    X    = np.stack(wavs)
    Xm   = torch.tensor(extract_logmel_batch(X))
    osc  = get_oscillogram(Xm, sigma_idx=sigma)   # (2, N, T)
    mel  = Xm.numpy()                              # (2, T, 40)

    omega_hz = get_omega_hz(N, OMEGA_LO, OMEGA_HI)
    T        = mel.shape[1]
    t_axis   = np.arange(T) * HOP_SEC

    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    fig.suptitle('Speaker invariance — FSDD digit "zero"', fontsize=12)
    row_labels = ["Mel spectrogram", "Oscillogram (σ=50)"]
    col_labels = [f"Speaker: {sp}" for sp in speakers]

    for col, sp in enumerate(speakers):
        # Mel
        ax = axes[0, col]
        ax.imshow(mel[col].T, aspect="auto", origin="lower",
                  extent=[0, t_axis[-1], 0, 40], cmap="magma")
        ax.set_title(col_labels[col], fontsize=11)
        ax.set_xlabel("Time (s)")
        if col == 0:
            ax.set_ylabel("Mel bin")
        else:
            ax.set_yticks([])

        # Oscillogram
        ax = axes[1, col]
        osc_db = np.log1p(osc[col])
        ax.imshow(osc_db, aspect="auto", origin="lower",
                  extent=[0, t_axis[-1], omega_hz[0], omega_hz[-1]],
                  cmap="inferno")
        ax.set_xlabel("Time (s)")
        if col == 0:
            ax.set_ylabel("Osc. freq (Hz)")
        else:
            ax.set_yticks([])

    for row, label in enumerate(row_labels):
        axes[row, 0].annotate(label, xy=(0, 0.5), xytext=(-60, 0),
                              xycoords="axes fraction", textcoords="offset points",
                              fontsize=10, va="center", color="dimgray",
                              rotation=90)

    plt.tight_layout()
    out = FIGURES_DIR / "exp10b_speaker_invariance.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


# ── Figure D: Phase trajectories for 4 oscillators ────────────────────────────

def make_figure_d():
    """Plot x(t) time series for 4 representative oscillators during 'nine'."""
    digit   = 9
    speaker = "jackson"
    sigma   = 50

    x, _ = load_fsdd_by_digit_speaker(digit, speaker)
    X    = np.stack([x])
    Xm   = torch.tensor(extract_logmel_batch(X))

    model = WaveNetwork(seed=0, **WAVE_KWARGS).to(DEVICE)
    if sigma > 0:
        model.W_rec = make_freq_neighbor_W_rec(N, sigma).to(DEVICE)
    with torch.no_grad():
        states, _ = model.forward(Xm.to(DEVICE))  # (1, T, N)
    states = states[0].cpu().numpy()  # (T, N)

    omega_hz = get_omega_hz(N, OMEGA_LO, OMEGA_HI)
    T        = states.shape[0]
    t_axis   = np.arange(T) * HOP_SEC

    # Pick 4 oscillators: ~10 Hz, ~16 Hz, ~25 Hz, ~40 Hz
    target_hz = [10, 16, 25, 40]
    osc_idxs  = [int(np.argmin(np.abs(omega_hz - f))) for f in target_hz]

    fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    fig.suptitle(f'Oscillator trajectories during "nine" (jackson, σ=50)', fontsize=12)

    colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]
    for ax, idx, color in zip(axes, osc_idxs, colors):
        ax.plot(t_axis, states[:, idx], color=color, lw=1.2)
        ax.axhline(0, color="gray", lw=0.5, ls="--")
        ax.set_ylabel(f"{omega_hz[idx]:.0f} Hz", fontsize=10)
        ax.set_ylim(-0.8, 0.8)
        ax.spines[["top", "right"]].set_visible(False)

    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    out = FIGURES_DIR / "exp10b_phase_trajectories.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    print(f"Oscillator: N={N}, ω=[{OMEGA_LO},{OMEGA_HI}] rad/frame → "
          f"{get_omega_hz(N, OMEGA_LO, OMEGA_HI)[0]:.1f}–"
          f"{get_omega_hz(N, OMEGA_LO, OMEGA_HI)[-1]:.1f} Hz")
    print()

    print("Figure A: mel vs oscillogram (4 digits)...")
    make_figure_a()

    print("Figure B: coupling bandwidth effect...")
    make_figure_b()

    print("Figure C: speaker invariance...")
    make_figure_c()

    print("Figure D: phase trajectories...")
    make_figure_d()

    print("\nAll figures saved to results/figures/")
