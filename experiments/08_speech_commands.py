"""
Phase 3: Speech Commands scaling test.

Does the FSDD finding hold at scale?
  - FSDD:  2k train, 10 classes, oscillator=48.2% ≈ mel_mean+Ridge=48.0%
  - SC:   ~85k train, 35 classes — Ridge small-data advantage should evaporate

Models (all use Ridge readout unless noted):
  mel_mean    : mean mel frame per clip (40-D) — the surprisingly strong FSDD baseline
  mel_flat    : flattened mel spectrogram (98×40=3920-D) — max linear temporal info
  static_proj : frame-by-frame W·u, no dynamics (N=200, 400-D)
  oscillator  : pure oscillator reservoir (N=200, 400-D) — best FSDD model
  cnn_1d      : small 1D CNN on raw waveform — gradient-trained reference

5 seeds each (oscillator, static_proj vary by seed due to random W_in).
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
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler
from datetime import datetime

from scripts.speech_commands import load_split, N_CLASSES, SR
from scripts.eval import save_result, append_to_results_log
from experiments.sc_logmel_features import extract_logmel_batch, N_FRAMES, N_MELS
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

HYPOTHESES = {
    "sc_mel_mean": (
        "Does mel mean pooling + Ridge still match the oscillator on Speech Commands "
        "(35 classes, ~85k train)? On FSDD it tied at 48%. On harder data, Ridge's "
        "small-data efficiency should matter less — does the representation gap emerge?"
    ),
    "sc_mel_flat": (
        "Does preserving full temporal structure (flattened 98×40 mel) help over "
        "mel mean pooling at the SC scale? The 3920-D feature may be too high-dim "
        "for Ridge on 85k examples."
    ),
    "sc_static_proj": (
        "Does static random projection (no oscillator dynamics) match oscillator on SC? "
        "On FSDD, dynamics added +10 pts. Does this gap persist at scale?"
    ),
    "sc_oscillator": (
        "Does the pure oscillator reservoir (no coupling, no training) remain "
        "competitive with gradient-trained CNN on Speech Commands? "
        "This is the key scaling test of the FSDD Phase 2 finding."
    ),
    "sc_cnn_1d": (
        "What accuracy does a comparable-parameter CNN reach on Speech Commands? "
        "Sets the gradient-trained reference bar for the oscillator comparison."
    ),
}


# ── Data loading and mel extraction ──────────────────────────────────────────

def load_mel_data(verbose=True):
    if verbose: print("Loading Speech Commands splits...")
    X_tr, y_tr, _ = load_split("train")
    X_v,  y_v,  _ = load_split("val")
    X_te, y_te, _ = load_split("test")
    if verbose:
        print(f"  train {X_tr.shape}, val {X_v.shape}, test {X_te.shape}")

    if verbose: print("Extracting mel features...")
    Xm_tr = torch.tensor(extract_logmel_batch(X_tr))
    Xm_v  = torch.tensor(extract_logmel_batch(X_v))
    Xm_te = torch.tensor(extract_logmel_batch(X_te))
    if verbose:
        print(f"  mel: {Xm_tr.shape}")
    return (X_tr, y_tr, X_v, y_v, X_te, y_te,
            Xm_tr, y_tr, Xm_v, y_v, Xm_te, y_te)


# ── Ridge eval ────────────────────────────────────────────────────────────────

def ridge_eval(tr_feat, y_tr, v_feat, y_v, te_feat, y_te, alpha=1.0):
    sc  = StandardScaler()
    clf = RidgeClassifier(alpha=alpha)
    clf.fit(sc.fit_transform(tr_feat), y_tr)
    val_acc  = (clf.predict(sc.transform(v_feat))  == y_v).mean()
    test_acc = (clf.predict(sc.transform(te_feat)) == y_te).mean()
    return float(val_acc), float(test_acc)


# ── Feature extractors ────────────────────────────────────────────────────────

def mel_mean_features(Xm):
    """(B, T, 40) → (B, 40): mean over non-silent frames."""
    mask = (Xm.sum(-1) > 0)
    B = Xm.shape[0]
    out = np.zeros((B, Xm.shape[-1]), dtype=np.float32)
    for b in range(B):
        sp = Xm[b, mask[b]]
        if len(sp) > 0:
            out[b] = sp.numpy().mean(0)
    return out


def mel_flat_features(Xm):
    """(B, T, 40) → (B, T*40): flatten (no masking, full temporal structure)."""
    return Xm.reshape(len(Xm), -1).numpy()


def static_proj_features(W_in: np.ndarray, Xm: torch.Tensor, batch_size=512):
    """x(t) = W_in · u(t), features = [mean(x²), last(x)] over non-silent frames."""
    W = torch.tensor(W_in, device=DEVICE)
    mask = (Xm.sum(-1) > 0)
    N_osc = W.shape[0]
    out = np.zeros((len(Xm), 2 * N_osc), dtype=np.float32)
    for start in range(0, len(Xm), batch_size):
        sl = slice(start, start + batch_size)
        Xb = Xm[sl].to(DEVICE)
        mb = mask[sl]
        B = Xb.shape[0]
        for b in range(B):
            x_seq = Xb[b] @ W.T      # (T, N)
            sp = x_seq[mb[b]]
            if len(sp) > 0:
                out[start + b, :N_osc] = sp.pow(2).mean(0).cpu().numpy()
                out[start + b, N_osc:] = sp[-1].cpu().numpy()
    return out


def osc_features(model, Xm, batch_size=256):
    """Full oscillator dynamics → [mean(x²), last(x)] features."""
    loader = DataLoader(TensorDataset(Xm, torch.zeros(len(Xm))),
                        batch_size=batch_size, shuffle=False)
    feats = []
    for Xm_b, _ in loader:
        states, mask = model.forward(Xm_b.to(DEVICE))
        feats.append(model.get_features(states, mask))
    return np.concatenate(feats)


# ── CNN baseline ──────────────────────────────────────────────────────────────

class CNN1D(nn.Module):
    def __init__(self, n_classes=N_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 16000 → 1000 (stride 16)
            nn.Conv1d(1, 32, 160, stride=16, padding=0), nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2),   # → 500
            # Block 2
            nn.Conv1d(32, 64, 10, stride=1, padding=0), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2),   # → ~245
            # Block 3
            nn.Conv1d(64, 64, 5, stride=1, padding=0), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x.unsqueeze(1))  # (B, 1, 16000)


def train_cnn(X_tr_raw, y_tr, X_v_raw, y_v, X_te_raw, y_te, seed, max_epochs=60):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CNN1D(N_CLASSES).to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    tr_ds = TensorDataset(torch.tensor(X_tr_raw), torch.tensor(y_tr))
    v_ds  = TensorDataset(torch.tensor(X_v_raw),  torch.tensor(y_v))
    te_ds = TensorDataset(torch.tensor(X_te_raw), torch.tensor(y_te))
    tr_ld = DataLoader(tr_ds, batch_size=256, shuffle=True,  num_workers=2)
    v_ld  = DataLoader(v_ds,  batch_size=512, shuffle=False, num_workers=2)
    te_ld = DataLoader(te_ds, batch_size=512, shuffle=False, num_workers=2)

    best_val = -1.0
    best_state = None
    patience_cnt = 0
    PATIENCE = 10

    for epoch in range(1, max_epochs + 1):
        model.train()
        for Xb, yb in tr_ld:
            opt.zero_grad()
            loss_fn(model(Xb.to(DEVICE)), yb.to(DEVICE)).backward()
            opt.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for Xb, yb in v_ld:
                preds = model(Xb.to(DEVICE)).argmax(1).cpu()
                correct += (preds == yb).sum().item()
                total   += len(yb)
        val_acc = correct / total
        print(f"    epoch {epoch:2d}  val_acc={val_acc:.4f}")

        if val_acc > best_val:
            best_val   = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print(f"  early stop at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for Xb, yb in te_ld:
            preds = model(Xb.to(DEVICE)).argmax(1).cpu()
            correct += (preds == yb).sum().item()
            total   += len(yb)
    test_acc = correct / total
    return float(best_val), float(test_acc)


# ── Multi-seed runner ─────────────────────────────────────────────────────────

def run_ridge_variant(name, feat_fn, seeds, y_tr, y_v, y_te, **feat_kwargs):
    print(f"\n{'='*60}\n{name}\n{'='*60}")
    seed_results = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        tr_f, v_f, te_f = feat_fn(seed=seed, **feat_kwargs)
        va, ta = ridge_eval(tr_f, y_tr, v_f, y_v, te_f, y_te)
        print(f"  seed {seed}: val={va:.4f}  test={ta:.4f}")
        seed_results.append({"seed": seed, "val_acc": va, "test_acc": ta})
    return seed_results


def summarize(seed_results):
    vals  = [r["val_acc"]  for r in seed_results]
    tests = [r["test_acc"] for r in seed_results]
    return {
        "val_acc_mean":  float(np.mean(vals)),
        "val_acc_std":   float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan"),
        "test_acc_mean": float(np.mean(tests)),
        "test_acc_std":  float(np.std(tests, ddof=1)) if len(tests) > 1 else float("nan"),
        "test_acc_min":  float(np.min(tests)),
        "test_acc_max":  float(np.max(tests)),
        "n_seeds":       len(seed_results),
        "seed_results":  seed_results,
        "timestamp":     datetime.now().isoformat(timespec="seconds"),
    }


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+",
                        default=["sc_mel_mean", "sc_mel_flat",
                                 "sc_static_proj", "sc_oscillator",
                                 "sc_cnn_1d"])
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()

    print(f"Device: {DEVICE}")
    data = load_mel_data()
    X_tr_raw, y_tr, X_v_raw, y_v, X_te_raw, y_te = data[:6]
    Xm_tr, _, Xm_v, _, Xm_te, _ = data[6:]

    all_results = {}

    # ── mel_mean ─────────────────────────────────────────────────────────────
    if "sc_mel_mean" in args.variants:
        tr_f = mel_mean_features(Xm_tr)
        v_f  = mel_mean_features(Xm_v)
        te_f = mel_mean_features(Xm_te)
        va, ta = ridge_eval(tr_f, y_tr, v_f, y_v, te_f, y_te)
        print(f"\n[sc_mel_mean] val={va:.4f}  test={ta:.4f}")
        sr = [{"seed": 0, "val_acc": va, "test_acc": ta}]
        result = {"name": "sc_mel_mean", **summarize(sr),
                  "notes": "Ridge on 40-D mean mel (non-silent frames). Speech Commands 16kHz."}
        save_result(result)
        append_to_results_log(result, hypothesis=HYPOTHESES["sc_mel_mean"],
                              interpretation="(fill in after running)")
        all_results["sc_mel_mean"] = result

    # ── mel_flat ─────────────────────────────────────────────────────────────
    if "sc_mel_flat" in args.variants:
        tr_f = mel_flat_features(Xm_tr)
        v_f  = mel_flat_features(Xm_v)
        te_f = mel_flat_features(Xm_te)
        print(f"\n[sc_mel_flat] feature dim: {tr_f.shape[1]}")
        va, ta = ridge_eval(tr_f, y_tr, v_f, y_v, te_f, y_te)
        print(f"[sc_mel_flat] val={va:.4f}  test={ta:.4f}")
        sr = [{"seed": 0, "val_acc": va, "test_acc": ta}]
        result = {"name": "sc_mel_flat", **summarize(sr),
                  "notes": "Ridge on 3920-D flattened mel (98×40). Speech Commands 16kHz."}
        save_result(result)
        append_to_results_log(result, hypothesis=HYPOTHESES["sc_mel_flat"],
                              interpretation="(fill in after running)")
        all_results["sc_mel_flat"] = result

    # ── static_proj ───────────────────────────────────────────────────────────
    if "sc_static_proj" in args.variants:
        print(f"\n{'='*60}\nsc_static_proj\n{'='*60}")
        seed_results = []
        for seed in args.seeds:
            torch.manual_seed(seed); np.random.seed(seed)
            model = WaveNetwork(seed=seed, **WAVE_KWARGS).to(DEVICE)
            W_in = model.W_in.cpu().numpy()
            tr_f = static_proj_features(W_in, Xm_tr)
            v_f  = static_proj_features(W_in, Xm_v)
            te_f = static_proj_features(W_in, Xm_te)
            va, ta = ridge_eval(tr_f, y_tr, v_f, y_v, te_f, y_te)
            print(f"  seed {seed}: val={va:.4f}  test={ta:.4f}")
            seed_results.append({"seed": seed, "val_acc": va, "test_acc": ta})
        result = {"name": "sc_static_proj", **summarize(seed_results),
                  "notes": f"Ridge on 400-D static W_in projection (N={N}). No dynamics. Speech Commands 16kHz."}
        save_result(result)
        append_to_results_log(result, hypothesis=HYPOTHESES["sc_static_proj"],
                              interpretation="(fill in after running)")
        all_results["sc_static_proj"] = result

    # ── oscillator ────────────────────────────────────────────────────────────
    if "sc_oscillator" in args.variants:
        print(f"\n{'='*60}\nsc_oscillator\n{'='*60}")
        seed_results = []
        for seed in args.seeds:
            torch.manual_seed(seed); np.random.seed(seed)
            model = WaveNetwork(seed=seed, **WAVE_KWARGS).to(DEVICE)
            print(f"  seed {seed}: extracting features...")
            tr_f = osc_features(model, Xm_tr)
            v_f  = osc_features(model, Xm_v)
            te_f = osc_features(model, Xm_te)
            va, ta = ridge_eval(tr_f, y_tr, v_f, y_v, te_f, y_te)
            print(f"  seed {seed}: val={va:.4f}  test={ta:.4f}")
            seed_results.append({"seed": seed, "val_acc": va, "test_acc": ta})
        result = {"name": "sc_oscillator", **summarize(seed_results),
                  "notes": f"Ridge on 400-D oscillator features (N={N}, no coupling). Speech Commands 16kHz. omega=[0.5,3.0] rad/fr."}
        save_result(result)
        append_to_results_log(result, hypothesis=HYPOTHESES["sc_oscillator"],
                              interpretation="(fill in after running)")
        all_results["sc_oscillator"] = result

    # ── CNN ───────────────────────────────────────────────────────────────────
    if "sc_cnn_1d" in args.variants:
        print(f"\n{'='*60}\nsc_cnn_1d\n{'='*60}")
        seed_results = []
        for seed in args.seeds:
            print(f"\n  seed {seed}:")
            va, ta = train_cnn(X_tr_raw, y_tr, X_v_raw, y_v, X_te_raw, y_te, seed)
            print(f"  seed {seed}: val={va:.4f}  test={ta:.4f}")
            seed_results.append({"seed": seed, "val_acc": va, "test_acc": ta})
        n_params = sum(p.numel() for p in CNN1D().parameters())
        result = {"name": "sc_cnn_1d", **summarize(seed_results),
                  "notes": f"1D CNN on raw 16kHz waveform. {n_params:,} params. "
                           f"Dropout(0.3), weight_decay=1e-4. Speech Commands."}
        save_result(result)
        append_to_results_log(result, hypothesis=HYPOTHESES["sc_cnn_1d"],
                              interpretation="(fill in after running)")
        all_results["sc_cnn_1d"] = result

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("PHASE 3 — SPEECH COMMANDS SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Model':<22} {'test_acc':>10}  {'±':>6}")
    print(f"  {'-'*22}  {'-'*8}  {'-'*6}")
    for name, r in all_results.items():
        std_str = f"{r['test_acc_std']:.4f}" if not np.isnan(r["test_acc_std"]) else "  n/a"
        print(f"  {name:<22} {r['test_acc_mean']:>10.4f}  {std_str:>6}")
