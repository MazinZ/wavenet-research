"""
Experiment 10: What does the MLP readout learn from frozen oscillator features?

Retrains the best-seed MLP (seed 4, val=65.3%) from Exp 09 on SC oscillator features
and asks: which temporal-modulation frequencies drive each of the 35 word classes?

If the frequency-class sensitivity structure matches known phonetics (stops/fricatives/
vowels separable in the modulation spectrum), the oscillator representation is capturing
linguistically meaningful temporal structure — without any gradient training on features.

Analysis:
  1. Per-class gradient attribution: mean |∂logit_c/∂x| → 35 × 200 freq sensitivity map
  2. Class clustering: hierarchical dendrogram over 35 class attribution vectors
  3. W1 SVD: top principal oscillator feature patterns used by the MLP
  4. Power vs phase: which half of the 400-D features (mean x², last x) carries more signal

Output: results/figures/exp10_*.png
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
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from scripts.speech_commands import load_split as sc_load, WORDS, N_CLASSES
from experiments.sc_logmel_features import extract_logmel_batch as sc_mel
from models.wave_net import WaveNetwork

DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED     = 4          # best val seed from Exp 09 (val=65.3%)
N        = 200
FIG_DIR  = Path(__file__).resolve().parent.parent / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

WAVE_KWARGS = dict(
    N=N, omega_lo=0.5, omega_hi=3.0, gamma=0.1,
    sigma_in=0.1, K=5, eta_hebb=0.005, eta_hom=0.1,
    target_act=0.1, w_decay=0.005, ridge_alpha=1.0,
    hebbian=False, homeostasis=False, random_coupling=False, tanh_units=False,
)

# Rough phonetic groupings for annotation
PHON_GROUP = {
    "backward":  "command", "forward":  "command", "follow":  "command",
    "go":        "command", "stop":     "command", "learn":   "command",
    "left":      "command", "right":    "command", "up":      "command",
    "down":      "command",
    "yes":       "affirmative", "no":   "affirmative",
    "on":        "toggle",  "off":      "toggle",
    "zero":      "digit",   "one":      "digit",   "two":     "digit",
    "three":     "digit",   "four":     "digit",   "five":    "digit",
    "six":       "digit",   "seven":    "digit",   "eight":   "digit",
    "nine":      "digit",
    "bed":       "name",    "bird":     "name",    "cat":     "name",
    "dog":       "name",    "happy":    "name",    "house":   "name",
    "marvin":    "name",    "sheila":   "name",    "tree":    "name",
    "visual":    "name",    "wow":      "name",
}
GROUP_COLOR = {
    "command":     "#4c72b0",
    "affirmative": "#dd8452",
    "toggle":      "#55a868",
    "digit":       "#c44e52",
    "name":        "#8172b2",
}


# ── MLP (identical to Exp 09) ─────────────────────────────────────────────────

class MLPReadout(nn.Module):
    def __init__(self, in_dim, n_classes, hidden=(512, 256), dropout=0.3):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(),
                       nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ── Feature extraction ────────────────────────────────────────────────────────

def extract_osc_features(model, Xm, batch_size=256):
    loader = DataLoader(TensorDataset(Xm, torch.zeros(len(Xm))),
                        batch_size=batch_size, shuffle=False)
    feats = []
    for Xm_b, _ in loader:
        states, mask = model.forward(Xm_b.to(DEVICE))
        feats.append(model.get_features(states, mask))
    return np.concatenate(feats)


# ── Train MLP and return model ────────────────────────────────────────────────

def train_mlp(tr_feat, y_tr, v_feat, y_v,
              n_classes, seed, max_epochs=100, patience=15):
    torch.manual_seed(seed)
    sc = StandardScaler()
    tr_f  = torch.tensor(sc.fit_transform(tr_feat), dtype=torch.float32)
    v_f   = torch.tensor(sc.transform(v_feat),      dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    y_v_t  = torch.tensor(y_v,  dtype=torch.long)

    tr_ld = DataLoader(TensorDataset(tr_f, y_tr_t), batch_size=512,
                       shuffle=True, drop_last=False)
    v_ld  = DataLoader(TensorDataset(v_f, y_v_t),   batch_size=1024, shuffle=False)

    model   = MLPReadout(tr_feat.shape[1], n_classes).to(DEVICE)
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
            best_val   = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                break
        if epoch % 20 == 0:
            print(f"    ep {epoch:3d}: val={val_acc:.4f}  best={best_val:.4f}")

    model.load_state_dict(best_state)
    print(f"  Trained MLP: best_val={best_val:.4f}  (stopped ep {epoch})")
    return model, sc


# ── Attribution analysis ──────────────────────────────────────────────────────

def compute_class_attributions(mlp, tr_f_scaled, y_tr, n_classes,
                               sample_per_class=150):
    """
    Returns (n_classes, in_dim) matrix.
    attribution[c, i] = mean |∂logit_c/∂x_i| over sampled training examples of class c.
    """
    mlp.eval()
    in_dim   = tr_f_scaled.shape[1]
    attrs    = np.zeros((n_classes, in_dim))
    rng      = np.random.RandomState(42)

    for c in range(n_classes):
        idx = np.where(y_tr == c)[0]
        if len(idx) > sample_per_class:
            idx = rng.choice(idx, sample_per_class, replace=False)
        x_c = tr_f_scaled[idx].clone().detach().to(DEVICE).requires_grad_(True)
        logits  = mlp(x_c)
        score   = logits[:, c].sum()
        score.backward()
        attrs[c] = x_c.grad.abs().mean(0).cpu().detach().numpy()

    return attrs  # (35, 400)


def get_omega_hz(N, omega_lo, omega_hi, hop_sec=0.01):
    """Log-spaced oscillator frequencies in Hz."""
    omega_rad = np.logspace(np.log10(omega_lo), np.log10(omega_hi), N)
    return omega_rad / (2 * np.pi * hop_sec)


# ── Figures ───────────────────────────────────────────────────────────────────

def plot_sensitivity_heatmap(attrs_power, freq_hz, words):
    """Fig 1: 35 × N_osc heatmap of power-feature sensitivity, sorted by freq."""
    fig, ax = plt.subplots(figsize=(14, 9))
    im = ax.imshow(attrs_power, aspect="auto", cmap="viridis",
                   extent=[freq_hz[0], freq_hz[-1], len(words) - 0.5, -0.5])
    ax.set_yticks(range(len(words)))
    ax.set_yticklabels(words, fontsize=7)
    ax.set_xlabel("Oscillator modulation frequency (Hz)")
    ax.set_title("Per-class gradient sensitivity to oscillator power features\n"
                 "(mean |∂logit_c / ∂x_i| over training examples of class c)")
    plt.colorbar(im, ax=ax, label="Mean |gradient|")
    plt.tight_layout()
    out = FIG_DIR / "exp10_sensitivity_heatmap.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved {out}")


def plot_class_clustering(attrs_power, words):
    """Fig 2: Hierarchical clustering of 35 classes by power-feature sensitivity."""
    # Cosine distances between class attribution vectors
    dists  = pdist(attrs_power, metric="cosine")
    Z      = linkage(dists, method="ward")

    fig, ax = plt.subplots(figsize=(14, 6))
    ddata = dendrogram(Z, labels=words, ax=ax, leaf_rotation=60, leaf_font_size=9,
                       color_threshold=0.6 * max(Z[:, 2]))
    ax.set_title("Hierarchical clustering of word classes by oscillator sensitivity profile\n"
                 "(cosine distance, Ward linkage)")
    ax.set_ylabel("Linkage distance")

    # Color tick labels by group
    for lbl in ax.get_xticklabels():
        word  = lbl.get_text()
        group = PHON_GROUP.get(word, "command")
        lbl.set_color(GROUP_COLOR[group])

    # Legend
    for grp, col in GROUP_COLOR.items():
        ax.plot([], [], color=col, linewidth=4, label=grp)
    ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    out = FIG_DIR / "exp10_class_clustering.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved {out}")


def plot_svd_components(mlp, freq_hz, n_components=6):
    """Fig 3: Top singular vectors of W1 (first linear layer), split power/phase."""
    W1 = mlp.net[0].weight.detach().cpu().numpy()  # (512, 400)
    U, S, Vt = np.linalg.svd(W1, full_matrices=False)

    fig, axes = plt.subplots(2, n_components, figsize=(16, 5), sharey=False)
    for k in range(n_components):
        v     = Vt[k]  # (400,)
        power = v[:len(freq_hz)]
        phase = v[len(freq_hz):]
        var_explained = (S[k] ** 2) / (S ** 2).sum() * 100

        axes[0, k].plot(freq_hz, power, lw=1.2, color="#4c72b0")
        axes[0, k].axhline(0, color="k", lw=0.5, ls="--")
        axes[0, k].set_title(f"SV {k+1}\n({var_explained:.1f}% var)", fontsize=9)
        axes[0, k].set_xlabel("Freq (Hz)", fontsize=7)
        if k == 0:
            axes[0, k].set_ylabel("W1 right-SV\n(power half)", fontsize=8)

        axes[1, k].plot(freq_hz, phase, lw=1.2, color="#dd8452")
        axes[1, k].axhline(0, color="k", lw=0.5, ls="--")
        axes[1, k].set_xlabel("Freq (Hz)", fontsize=7)
        if k == 0:
            axes[1, k].set_ylabel("W1 right-SV\n(phase half)", fontsize=8)

    fig.suptitle("Top singular vectors of MLP first layer W1 (400→512)\n"
                 "Each vector = a combination of oscillator features used by the readout",
                 fontsize=11)
    plt.tight_layout()
    out = FIG_DIR / "exp10_w1_svd.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved {out}")


def plot_power_vs_phase(attrs, freq_hz, words):
    """Fig 4: Power vs phase feature importance per class + overall comparison."""
    power_total = attrs[:, :len(freq_hz)].mean(1)   # (35,) — mean sensitivity to power
    phase_total = attrs[:, len(freq_hz):].mean(1)   # (35,) — mean sensitivity to phase

    order = np.argsort(power_total)[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left: per-class power vs phase importance
    x = np.arange(N_CLASSES)
    axes[0].barh(x, power_total[order], color="#4c72b0", alpha=0.8, label="Power (mean x²)")
    axes[0].barh(x, -phase_total[order], color="#dd8452", alpha=0.8, label="Phase (last x)")
    axes[0].set_yticks(x)
    axes[0].set_yticklabels([words[i] for i in order], fontsize=7)
    axes[0].axvline(0, color="k", lw=0.5)
    axes[0].set_xlabel("Mean |gradient| (positive=power, negative=phase)")
    axes[0].set_title("Power vs phase feature importance by class")
    axes[0].legend(fontsize=8)

    # Right: profile of top-6 most distinct classes (most unique sensitivity pattern)
    # "Distinct" = largest L2 distance from the mean attribution profile
    mean_attr = attrs[:, :len(freq_hz)].mean(0)
    distinctiveness = np.array([np.linalg.norm(attrs[c, :len(freq_hz)] - mean_attr)
                                for c in range(N_CLASSES)])
    top6 = np.argsort(distinctiveness)[::-1][:6]
    colors = plt.cm.tab10(np.linspace(0, 1, 6))
    for i, c in enumerate(top6):
        axes[1].plot(freq_hz, attrs[c, :len(freq_hz)],
                     label=words[c], lw=1.8, color=colors[i])
    axes[1].plot(freq_hz, mean_attr, color="k", lw=1.0, ls="--", label="class mean")
    axes[1].set_xlabel("Oscillator frequency (Hz)")
    axes[1].set_ylabel("Mean |gradient| (power features)")
    axes[1].set_title("6 most distinctive class frequency profiles\n"
                      "(largest deviation from class-mean attribution)")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    out = FIG_DIR / "exp10_power_vs_phase.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    print(f"Seed: {SEED}  (best val from Exp 09: 65.3%)")

    # ── Load data ─────────────────────────────────────────────────────────
    print("\nLoading SC data...")
    X_tr, y_tr, _ = sc_load("train")
    X_v,  y_v,  _ = sc_load("val")
    print(f"  train {X_tr.shape}, val {X_v.shape}")

    print("Extracting mel features...")
    Xm_tr = torch.tensor(sc_mel(X_tr))
    Xm_v  = torch.tensor(sc_mel(X_v))

    # ── Extract oscillator features ───────────────────────────────────────
    print("Extracting oscillator features...")
    torch.manual_seed(SEED); np.random.seed(SEED)
    osc_model = WaveNetwork(seed=SEED, **WAVE_KWARGS).to(DEVICE)
    tr_feat   = extract_osc_features(osc_model, Xm_tr)
    v_feat    = extract_osc_features(osc_model, Xm_v)
    print(f"  Features: {tr_feat.shape}")

    # ── Train MLP ─────────────────────────────────────────────────────────
    print("\nTraining MLP (seed 4)...")
    mlp, scaler = train_mlp(tr_feat, y_tr, v_feat, y_v,
                             n_classes=N_CLASSES, seed=SEED)

    # ── Scale training features for attribution ───────────────────────────
    tr_f_scaled = torch.tensor(scaler.transform(tr_feat), dtype=torch.float32)

    # ── Compute gradient attributions ─────────────────────────────────────
    print("\nComputing per-class gradient attributions...")
    mlp.eval()
    attrs = compute_class_attributions(mlp, tr_f_scaled, y_tr, N_CLASSES,
                                       sample_per_class=150)
    print(f"  Attribution matrix: {attrs.shape}  (classes × features)")

    # ── Oscillator frequencies ────────────────────────────────────────────
    freq_hz = get_omega_hz(N, omega_lo=0.5, omega_hi=3.0)
    print(f"  Oscillator range: {freq_hz[0]:.1f} – {freq_hz[-1]:.1f} Hz")

    # ── Print summary stats ───────────────────────────────────────────────
    attrs_power = attrs[:, :N]   # (35, 200) power features
    attrs_phase = attrs[:, N:]   # (35, 200) phase features
    power_frac = attrs_power.sum() / (attrs_power.sum() + attrs_phase.sum())
    print(f"\n  Power features carry {power_frac:.1%} of total gradient signal")
    print(f"  Phase features carry {1-power_frac:.1%} of total gradient signal")

    # Peak-sensitivity frequency per class
    peak_freq = freq_hz[attrs_power.argmax(1)]
    print(f"\n  Peak-sensitivity frequency per class:")
    for i, w in enumerate(WORDS):
        print(f"    {w:12s}: {peak_freq[i]:.1f} Hz")

    # ── Figures ───────────────────────────────────────────────────────────
    print("\nGenerating figures...")
    plot_sensitivity_heatmap(attrs_power, freq_hz, WORDS)
    plot_class_clustering(attrs_power, WORDS)
    plot_svd_components(mlp, freq_hz)
    plot_power_vs_phase(attrs, freq_hz, WORDS)

    print(f"\nDone. Figures in {FIG_DIR}/")
