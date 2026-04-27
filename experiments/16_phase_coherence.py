"""
Experiment 16: Phase coherence + cross-frequency coupling (CFC).

Analyzes whether the oscillator reservoir (σ=50) exhibits brain-like dynamics
during speech processing. Two measures:

(a) Phase Locking Value (PLV): do oscillator pairs lock phases more during speech
    than during silence? PLV(i,j) = |mean_t exp(i*(φ_i(t) - φ_j(t)))|
    Range [0, 1]: 0 = random, 1 = perfect lock.

(b) Cross-frequency coupling (CFC): does the phase of theta-range oscillators
    (~8-12 Hz) modulate the amplitude of gamma-range oscillators (~30-48 Hz)?
    Measure: mean vector length (MVL) of gamma amplitude weighted by theta phase.
    This is the oscillator analog of theta-gamma coupling in auditory cortex.

Dataset: FSDD (all splits pooled for analysis — not for classification).
Speech/silence separation: the WaveNetwork mask (mel energy > 0 = speech).

Reference: Giraud & Poeppel (2012) Nature Neuroscience — theta-gamma coupling
in auditory cortex during speech parsing.
"""

import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import numpy as np
import torch
from scipy.signal import hilbert
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.fsdd import load_split as fsdd_load
from experiments.logmel_features import extract_logmel_batch as fsdd_mel
from scripts.eval import save_result, append_to_results_log
from models.wave_net import WaveNetwork

DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N         = 200
SIGMA_IDX = 50
BATCH_SZ  = 64

WAVE_KWARGS = dict(
    N=N, omega_lo=0.5, omega_hi=3.0, gamma=0.1,
    sigma_in=0.1, K=5, eta_hebb=0.005, eta_hom=0.1,
    target_act=0.1, w_decay=0.005, ridge_alpha=1.0,
    hebbian=False, homeostasis=False, random_coupling=False, tanh_units=False,
)

FIGURES_DIR = Path(__file__).resolve().parent.parent / "results" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

HYPOTHESIS = (
    "Does the oscillator reservoir (σ=50) exhibit brain-like dynamical signatures "
    "during speech? Specifically: (a) higher pairwise phase coherence during speech "
    "than silence, and (b) cross-frequency coupling between theta-range (~8-12 Hz) "
    "oscillator phase and gamma-range (~30-48 Hz) oscillator amplitude."
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_omega_hz(N, omega_lo=0.5, omega_hi=3.0, hop_sec=0.01):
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


def extract_all_states(osc_model, Xm_all, batch_sz=BATCH_SZ):
    """
    Run oscillator on all examples in batches.
    Returns: states (n_examples, T, N), masks (n_examples, T)
    """
    n = Xm_all.shape[0]
    all_states, all_masks = [], []
    for start in range(0, n, batch_sz):
        Xm_b = Xm_all[start:start+batch_sz].to(DEVICE)
        with torch.no_grad():
            states, mask = osc_model.forward(Xm_b)
        all_states.append(states.cpu().numpy())
        all_masks.append(mask.cpu().numpy())
        if start % 500 == 0:
            print(f"  processed {start}/{n}...")
    return np.concatenate(all_states, axis=0), np.concatenate(all_masks, axis=0)


def instantaneous_phase_amplitude(signal_T):
    """
    signal_T: (T,) float — single oscillator over one utterance
    Returns: phase (T,), amplitude (T,)
    """
    analytic = hilbert(signal_T)
    return np.angle(analytic), np.abs(analytic)


# ── Phase Locking Value ────────────────────────────────────────────────────────

def compute_plv_matrix(states, masks, kind="speech"):
    """
    Compute N×N PLV matrix averaged over all examples.
    states: (n_examples, T, N)
    masks:  (n_examples, T) bool — True = speech frame
    kind: "speech" or "silence"
    """
    n_examples, T, N = states.shape
    # Accumulate sum of complex phasors across all frames of all examples
    plv_sum   = np.zeros((N, N), dtype=np.complex64)
    n_frames  = np.zeros((N, N), dtype=np.int64)

    for ex_idx in range(n_examples):
        if kind == "speech":
            frame_mask = masks[ex_idx]           # True = speech
        else:
            frame_mask = ~masks[ex_idx]          # True = silence

        frames = np.where(frame_mask)[0]
        if len(frames) < 5:
            continue

        traj = states[ex_idx]   # (T, N)

        # Compute instantaneous phase per oscillator
        phases = np.zeros((T, N), dtype=np.float32)
        for i in range(N):
            phases[:, i], _ = instantaneous_phase_amplitude(traj[:, i])

        # PLV: exp(j*(phi_i - phi_j)) for speech frames only
        ph = phases[frames, :]   # (n_speech_frames, N)
        # Outer difference of phases → complex phasors
        # Use broadcasting: (n_frames, N, 1) - (n_frames, 1, N)
        phasors = np.exp(1j * (ph[:, :, None] - ph[:, None, :]))  # (frames, N, N)
        plv_sum   += phasors.mean(axis=0)
        n_frames  += 1

    plv_sum /= max(n_frames.max(), 1)
    return np.abs(plv_sum).astype(np.float32)


# ── Cross-Frequency Coupling ───────────────────────────────────────────────────

def compute_cfc_matrix(states, masks, omega_hz,
                        theta_band=(8, 14), gamma_band=(28, 48)):
    """
    Compute CFC (mean vector length) for all theta-osc × gamma-osc pairs.
    Returns: (n_theta, n_gamma) matrix of MVL values (during speech).
    """
    theta_idx = np.where((omega_hz >= theta_band[0]) & (omega_hz <= theta_band[1]))[0]
    gamma_idx = np.where((omega_hz >= gamma_band[0]) & (omega_hz <= gamma_band[1]))[0]

    print(f"  Theta oscillators ({theta_band[0]}-{theta_band[1]} Hz): "
          f"{len(theta_idx)} (idx {theta_idx[0]}–{theta_idx[-1]}, "
          f"{omega_hz[theta_idx[0]]:.1f}–{omega_hz[theta_idx[-1]]:.1f} Hz)")
    print(f"  Gamma oscillators ({gamma_band[0]}-{gamma_band[1]} Hz): "
          f"{len(gamma_idx)} (idx {gamma_idx[0]}–{gamma_idx[-1]}, "
          f"{omega_hz[gamma_idx[0]]:.1f}–{omega_hz[gamma_idx[-1]]:.1f} Hz)")

    n_examples = states.shape[0]
    # MVL accumulator: for each (theta_i, gamma_j) pair
    mvl_sum = np.zeros((len(theta_idx), len(gamma_idx)), dtype=np.complex64)
    amp_sum = np.zeros((len(theta_idx), len(gamma_idx)), dtype=np.float32)
    count   = 0

    for ex_idx in range(n_examples):
        frames = np.where(masks[ex_idx])[0]
        if len(frames) < 5:
            continue

        traj = states[ex_idx]   # (T, N)

        # Extract phase of theta oscillators and amplitude of gamma oscillators
        theta_phases = np.zeros((len(frames), len(theta_idx)), dtype=np.float32)
        gamma_amps   = np.zeros((len(frames), len(gamma_idx)), dtype=np.float32)

        for ti, t_osc in enumerate(theta_idx):
            ph, _ = instantaneous_phase_amplitude(traj[:, t_osc])
            theta_phases[:, ti] = ph[frames]

        for gi, g_osc in enumerate(gamma_idx):
            _, amp = instantaneous_phase_amplitude(traj[:, g_osc])
            gamma_amps[:, gi] = amp[frames]

        # MVL: mean(A_gamma * exp(j * phi_theta)) over frames
        # Shape: (n_theta, n_frames) × (n_frames, n_gamma)
        phasors = np.exp(1j * theta_phases)   # (frames, n_theta)
        for ti in range(len(theta_idx)):
            for gi in range(len(gamma_idx)):
                weighted = gamma_amps[:, gi] * phasors[:, ti]
                mvl_sum[ti, gi] += weighted.mean()
                amp_sum[ti, gi] += gamma_amps[:, gi].mean()
        count += 1

    if count == 0:
        return np.zeros((len(theta_idx), len(gamma_idx)))

    mvl = np.abs(mvl_sum / count) / (amp_sum / count + 1e-8)
    return mvl.astype(np.float32), omega_hz[theta_idx], omega_hz[gamma_idx]


# ── Permutation baseline for PLV ──────────────────────────────────────────────

def plv_permutation_baseline(states, masks, n_perm=20, seed=42):
    """
    Estimate chance PLV by shuffling frame labels within each example.
    Returns: (N, N) mean PLV under permutation.
    """
    rng = np.random.default_rng(seed)
    plv_perm = np.zeros((N, N), dtype=np.float32)
    for _ in range(n_perm):
        # Shuffle mask within each example
        shuffled = np.array([rng.permutation(m) for m in masks])
        plv_perm += compute_plv_matrix(states, shuffled, kind="speech")
    return plv_perm / n_perm


# ── Figures ───────────────────────────────────────────────────────────────────

def plot_plv_comparison(plv_speech, plv_silence, omega_hz):
    """Figure: PLV heatmaps for speech vs silence + difference."""
    diff = plv_speech - plv_silence

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Pairwise Phase Locking Value — oscillator reservoir (σ=50, FSDD)",
                 fontsize=12)

    # Tick positions: label every ~10 Hz
    tick_hz  = [10, 15, 20, 25, 30, 35, 40, 45]
    tick_idx = [int(np.argmin(np.abs(omega_hz - f))) for f in tick_hz]
    tick_lbl = [f"{f}" for f in tick_hz]

    for ax, data, title, cmap, vrange in [
        (axes[0], plv_speech,  "Speech",          "hot",      (0, 0.6)),
        (axes[1], plv_silence, "Silence",          "hot",      (0, 0.6)),
        (axes[2], diff,        "Δ (speech−silence)", "RdBu_r", (-0.15, 0.15)),
    ]:
        im = ax.imshow(data, aspect="auto", origin="lower",
                       vmin=vrange[0], vmax=vrange[1], cmap=cmap)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(tick_idx); ax.set_xticklabels(tick_lbl, fontsize=7)
        ax.set_yticks(tick_idx); ax.set_yticklabels(tick_lbl, fontsize=7)
        ax.set_xlabel("Oscillator freq (Hz)")
        ax.set_ylabel("Oscillator freq (Hz)")
        plt.colorbar(im, ax=ax, shrink=0.8)

    plt.tight_layout()
    out = FIGURES_DIR / "exp16_plv_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def plot_cfc(mvl, theta_hz, gamma_hz):
    """Figure: Cross-frequency coupling heatmap."""
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(mvl.T, aspect="auto", origin="lower",
                   extent=[theta_hz[0], theta_hz[-1],
                           gamma_hz[0], gamma_hz[-1]],
                   cmap="hot", vmin=0)
    ax.set_xlabel("Theta oscillator phase (Hz)", fontsize=11)
    ax.set_ylabel("Gamma oscillator amplitude (Hz)", fontsize=11)
    ax.set_title("Cross-frequency coupling — theta phase → gamma amplitude\n"
                 "(oscillator reservoir σ=50, FSDD speech frames)", fontsize=11)
    plt.colorbar(im, ax=ax, label="Mean vector length (MVL)")
    plt.tight_layout()
    out = FIGURES_DIR / "exp16_cfc_heatmap.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def plot_plv_by_frequency(plv_speech, plv_silence, omega_hz):
    """Figure: Mean PLV as a function of frequency separation."""
    diff = plv_speech - plv_silence
    # Average PLV over pairs at the same frequency separation (in indices)
    separations = np.arange(1, N // 2)
    mean_speech  = [np.mean([plv_speech[i, i+s]  for i in range(N-s)]) for s in separations]
    mean_silence = [np.mean([plv_silence[i, i+s] for i in range(N-s)]) for s in separations]
    mean_diff    = np.array(mean_speech) - np.array(mean_silence)

    # Convert index separation to Hz separation (approximate)
    delta_oct = separations / N * np.log2(3.0 / 0.5)  # octave separation

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax1.plot(delta_oct, mean_speech,  label="Speech",  color="#d62728")
    ax1.plot(delta_oct, mean_silence, label="Silence", color="#1f77b4")
    ax1.set_ylabel("Mean PLV")
    ax1.legend()
    ax1.set_title("Phase coherence vs frequency separation (oscillator reservoir σ=50)")

    ax2.plot(delta_oct, mean_diff, color="#2ca02c")
    ax2.axhline(0, color="gray", lw=0.8, ls="--")
    ax2.set_ylabel("Δ PLV (speech − silence)")
    ax2.set_xlabel("Frequency separation (octaves)")
    ax2.fill_between(delta_oct, mean_diff, 0, alpha=0.3, color="#2ca02c")

    plt.tight_layout()
    out = FIGURES_DIR / "exp16_plv_vs_separation.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    omega_hz = get_omega_hz(N)
    print(f"Oscillator freq range: {omega_hz[0]:.1f}–{omega_hz[-1]:.1f} Hz\n")

    # Load all FSDD splits (pool for analysis — not for classification)
    print("Loading FSDD (all splits)...")
    all_X, all_y = [], []
    for split in ["train", "val", "test"]:
        X, y, _ = fsdd_load(split)
        all_X.append(X); all_y.append(y)
    X_all = np.concatenate(all_X, axis=0)
    y_all = np.concatenate(all_y, axis=0)
    print(f"  Total: {X_all.shape[0]} examples")

    print("Extracting mel features...")
    Xm_all = torch.tensor(fsdd_mel(X_all))

    print("Building oscillator model...")
    osc = WaveNetwork(seed=0, **WAVE_KWARGS).to(DEVICE)
    osc.W_rec = make_freq_neighbor_W_rec(N, SIGMA_IDX).to(DEVICE)

    print("Running oscillator on all examples...")
    states, masks = extract_all_states(osc, Xm_all)
    print(f"  states: {states.shape}, masks: {masks.shape}")

    n_speech_frames  = masks.sum()
    n_silence_frames = (~masks).sum()
    print(f"  Speech frames: {n_speech_frames}, Silence frames: {n_silence_frames}")

    # ── PLV analysis ──────────────────────────────────────────────────────────
    print("\nComputing PLV (speech)...")
    plv_speech  = compute_plv_matrix(states, masks, kind="speech")
    print("Computing PLV (silence)...")
    plv_silence = compute_plv_matrix(states, masks, kind="silence")

    plv_diff = plv_speech - plv_silence
    mean_plv_speech  = float(np.mean(plv_speech[np.triu_indices(N, k=1)]))
    mean_plv_silence = float(np.mean(plv_silence[np.triu_indices(N, k=1)]))
    mean_plv_diff    = float(np.mean(plv_diff[np.triu_indices(N, k=1)]))

    print(f"\n  Mean PLV (speech):  {mean_plv_speech:.4f}")
    print(f"  Mean PLV (silence): {mean_plv_silence:.4f}")
    print(f"  Mean Δ PLV:         {mean_plv_diff:+.4f}")

    # ── CFC analysis ──────────────────────────────────────────────────────────
    print("\nComputing cross-frequency coupling...")
    mvl, theta_hz, gamma_hz = compute_cfc_matrix(states, masks, omega_hz)
    mean_cfc = float(np.mean(mvl))
    max_cfc  = float(np.max(mvl))
    print(f"\n  Mean MVL: {mean_cfc:.4f}")
    print(f"  Max  MVL: {max_cfc:.4f}")

    # ── Figures ───────────────────────────────────────────────────────────────
    print("\nGenerating figures...")
    plot_plv_comparison(plv_speech, plv_silence, omega_hz)
    plot_cfc(mvl, theta_hz, gamma_hz)
    plot_plv_by_frequency(plv_speech, plv_silence, omega_hz)

    # ── Save results ──────────────────────────────────────────────────────────
    summary = {
        "name": "fsdd_phase_coherence",
        "mean_plv_speech":   mean_plv_speech,
        "mean_plv_silence":  mean_plv_silence,
        "mean_plv_diff":     mean_plv_diff,
        "mean_cfc_mvl":      mean_cfc,
        "max_cfc_mvl":       max_cfc,
        "n_examples":        int(X_all.shape[0]),
        "n_speech_frames":   int(n_speech_frames),
        "n_silence_frames":  int(n_silence_frames),
        "plv_speech_matrix": plv_speech.tolist(),
        "plv_silence_matrix": plv_silence.tolist(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "notes": f"PLV + CFC analysis. Oscillator σ={SIGMA_IDX}, N={N}. FSDD all splits pooled.",
    }
    save_result(summary)
    append_to_results_log(summary, hypothesis=HYPOTHESIS,
                          interpretation="(fill in after running)")

    print(f"\n{'='*60}")
    print(f"PLV speech vs silence: {mean_plv_speech:.4f} vs {mean_plv_silence:.4f} "
          f"(Δ={mean_plv_diff:+.4f})")
    print(f"CFC mean MVL: {mean_cfc:.4f}, max: {max_cfc:.4f}")
    print(f"\nFigures: results/figures/exp16_*.png")
