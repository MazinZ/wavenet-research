"""
Phase 2: Wave network on FSDD.

Main experiment + 3 ablations run together under the same eval protocol.

Variants
--------
wave_net         : full model — oscillators + Hebbian coupling + homeostasis
ablation_no_hebb : W_rec frozen at 0 (pure oscillator reservoir, no coupling)
ablation_rand_W  : W_rec fixed random (oscillator-ESN; same structure, random coupling)
ablation_no_hom  : no homeostasis (h=1, θ=0 throughout)
ablation_tanh    : tanh units + Hebbian coupling (learned coupling, no oscillators)

These isolate the three claims:
  (1) Learned coupling helps over no coupling       (wave_net vs ablation_no_hebb)
  (2) Random coupling is worse than learned         (wave_net vs ablation_rand_W)
  (3) Oscillator structure helps over tanh units    (wave_net vs ablation_tanh)
  (4) Homeostasis helps                             (wave_net vs ablation_no_hom)

Training protocol (all variants)
---------------------------------
  N_EPOCHS epochs of Hebbian updates (where applicable).
  After each epoch: fast Ridge probe on training features → val_acc.
  Best-val checkpoint saved; at end: fit final readout, report test_acc.
  Repeat for 5 seeds.

Parameter budget
----------------
  N=200 oscillators:
    W_rec (Hebbian): 200×200 = 40,000 learned parameters
    Readout (Ridge): 400×10 = 4,000 learned parameters
    Total: ~44,000 — matches CNN baseline (44,650).
"""
import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts.eval import save_result, append_to_results_log
from scripts.fsdd import load_split
from experiments.logmel_features import extract_logmel_batch
from models.wave_net import WaveNetwork

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS  = [0, 1, 2, 3, 4]

# ── Hyperparameters ──────────────────────────────────────────────────────────
N          = 200
BATCH_SIZE = 64
N_EPOCHS   = 40
PATIENCE   = 12    # stop if val_acc doesn't improve for this many epochs

WAVE_KWARGS = dict(
    N          = N,
    omega_lo   = 0.5,   # 0.1 → integrator regime; 0.5 gives min restoring force
    omega_hi   = 3.0,
    gamma      = 0.1,
    sigma_in   = 0.1,
    K          = 5,
    eta_hebb   = 0.005,
    eta_hom    = 0.1,
    target_act = 0.1,
    w_decay    = 0.005,
    ridge_alpha= 1.0,
)

VARIANTS = {
    "wave_net": dict(hebbian=True,  homeostasis=True,  random_coupling=False, tanh_units=False),
    "ablation_no_hebb": dict(hebbian=False, homeostasis=False, random_coupling=False, tanh_units=False),
    "ablation_rand_W":  dict(hebbian=False, homeostasis=False, random_coupling=True,  tanh_units=False),
    "ablation_no_hom":  dict(hebbian=True,  homeostasis=False, random_coupling=False, tanh_units=False),
    "ablation_tanh":    dict(hebbian=True,  homeostasis=True,  random_coupling=False, tanh_units=True),
}

HYPOTHESES = {
    "wave_net": (
        "Do oscillators with Hebbian-learned coupling and homeostasis achieve "
        "competitive accuracy on speaker-independent FSDD? "
        "Must beat ESN (35.2%), should beat linear mel (41.6%)."
    ),
    "ablation_no_hebb": (
        "Ablation: does Hebbian coupling learning help over a pure oscillator "
        "reservoir (W_rec=0)? Isolates the contribution of coupling learning."
    ),
    "ablation_rand_W": (
        "Ablation: does structured oscillatory reservoir with random coupling "
        "(oscillator-ESN) improve over the tanh-ESN from baseline 5? "
        "Isolates the contribution of oscillator units."
    ),
    "ablation_no_hom": (
        "Ablation: does homeostatic gain control improve accuracy? "
        "Same model as wave_net but h=1, θ=0 fixed throughout."
    ),
    "ablation_tanh": (
        "Ablation: does Hebbian coupling on tanh units (learned-coupling ESN) "
        "match the full wave net? Isolates the contribution of oscillator structure."
    ),
}


# ── Data loading ─────────────────────────────────────────────────────────────

def load_mel_data():
    print("Loading data and extracting mel features...")
    X_tr, y_tr, _ = load_split("train")
    X_v,  y_v,  _ = load_split("val")
    X_te, y_te,  _ = load_split("test")
    Xm_tr = torch.tensor(extract_logmel_batch(X_tr))
    Xm_v  = torch.tensor(extract_logmel_batch(X_v))
    Xm_te = torch.tensor(extract_logmel_batch(X_te))
    y_tr  = torch.tensor(y_tr)
    y_v   = torch.tensor(y_v)
    y_te  = torch.tensor(y_te)
    print(f"  Train {Xm_tr.shape}, val {Xm_v.shape}, test {Xm_te.shape}")
    return Xm_tr, y_tr, Xm_v, y_v, Xm_te, y_te


def make_loader(Xm, y, shuffle=False):
    return DataLoader(
        TensorDataset(Xm, y),
        batch_size=BATCH_SIZE, shuffle=shuffle,
    )


# ── Per-epoch evaluation helper ───────────────────────────────────────────────

def collect_features(model, loader):
    """Run forward pass, return (features, y_true) numpy arrays."""
    all_feat, all_y = [], []
    for Xm_b, y_b in loader:
        states, mask = model.forward(Xm_b.to(DEVICE))
        all_feat.append(model.get_features(states, mask))
        all_y.append(y_b.numpy())
    return np.concatenate(all_feat), np.concatenate(all_y)


def quick_val_acc(model, Xm_tr, y_tr_np, Xm_v, y_v_np):
    """Fit Ridge on current train features, evaluate on val."""
    from sklearn.linear_model import RidgeClassifier
    from sklearn.preprocessing import StandardScaler

    tr_feat, _ = collect_features(model, make_loader(Xm_tr, torch.zeros(len(Xm_tr))))
    v_feat,  _ = collect_features(model, make_loader(Xm_v,  torch.zeros(len(Xm_v))))

    sc = StandardScaler()
    clf = RidgeClassifier(alpha=model.ridge_alpha)
    clf.fit(sc.fit_transform(tr_feat), y_tr_np)
    return (clf.predict(sc.transform(v_feat)) == y_v_np).mean()


# ── Single-seed training loop ─────────────────────────────────────────────────

def run_seed(variant_name, variant_flags, seed,
             Xm_tr, y_tr, Xm_v, y_v, Xm_te, y_te, verbose=True):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = WaveNetwork(seed=seed, **WAVE_KWARGS, **variant_flags).to(DEVICE)

    if verbose and seed == 0:
        res, ro = model.param_count()
        print(f"  Params: reservoir={res:,}  readout={ro:,}")

    y_tr_np = y_tr.numpy()
    y_v_np  = y_v.numpy()
    y_te_np = y_te.numpy()

    train_loader = make_loader(Xm_tr, y_tr, shuffle=True)

    best_val     = -1.0
    best_W_rec   = model.W_rec.clone()
    best_h       = model.h.clone()
    best_theta   = model.theta.clone()
    patience_cnt = 0

    for epoch in range(1, N_EPOCHS + 1):
        # ── Hebbian phase ────────────────────────────────────────────────
        all_states, all_masks = [], []
        for Xm_b, _ in train_loader:
            states, mask = model.forward(Xm_b.to(DEVICE))
            all_states.append(states.cpu())
            all_masks.append(mask.cpu())
        all_states = torch.cat(all_states, dim=0)
        all_masks  = torch.cat(all_masks,  dim=0)

        model.hebbian_update(all_states.to(DEVICE), all_masks.to(DEVICE))

        # ── Val probe ────────────────────────────────────────────────────
        val_acc = quick_val_acc(model, Xm_tr, y_tr_np, Xm_v, y_v_np)

        if verbose:
            print(f"    epoch {epoch:2d}  val_acc={val_acc:.4f}")

        if val_acc > best_val:
            best_val     = val_acc
            best_W_rec   = model.W_rec.clone()
            best_h       = model.h.clone()
            best_theta   = model.theta.clone()
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                if verbose:
                    print(f"  early stop at epoch {epoch}, best val={best_val:.4f}")
                break

    # ── Restore best checkpoint, fit final readout ────────────────────────
    model.W_rec  = best_W_rec.to(DEVICE)
    model.h      = best_h.to(DEVICE)
    model.theta  = best_theta.to(DEVICE)

    tr_feat, _ = collect_features(model, make_loader(Xm_tr, y_tr))
    v_feat,  _ = collect_features(model, make_loader(Xm_v,  y_v))
    te_feat, _ = collect_features(model, make_loader(Xm_te, y_te))

    model.fit_readout(tr_feat, y_tr_np)

    val_acc  = (model.predict_readout(v_feat)  == y_v_np).mean()
    test_acc = (model.predict_readout(te_feat) == y_te_np).mean()

    return float(val_acc), float(test_acc)


# ── Multi-seed evaluator ──────────────────────────────────────────────────────

def run_variant(variant_name, variant_flags, seeds,
                Xm_tr, y_tr, Xm_v, y_v, Xm_te, y_te):
    from datetime import datetime
    print(f"\n{'='*60}")
    print(f"Variant: {variant_name}")
    print(f"{'='*60}")

    seed_results = []
    for seed in seeds:
        print(f"\n  seed {seed}")
        val_acc, test_acc = run_seed(
            variant_name, variant_flags, seed,
            Xm_tr, y_tr, Xm_v, y_v, Xm_te, y_te,
            verbose=(seed == 0),
        )
        print(f"  → val_acc={val_acc:.4f}  test_acc={test_acc:.4f}")
        seed_results.append({"seed": seed, "val_acc": val_acc, "test_acc": test_acc})

    val_accs  = [r["val_acc"]  for r in seed_results]
    test_accs = [r["test_acc"] for r in seed_results]
    result = {
        "name":           variant_name,
        "timestamp":      datetime.now().isoformat(timespec="seconds"),
        "n_seeds":        len(seeds),
        "val_acc_mean":   float(np.mean(val_accs)),
        "val_acc_std":    float(np.std(val_accs, ddof=1)),
        "test_acc_mean":  float(np.mean(test_accs)),
        "test_acc_std":   float(np.std(test_accs, ddof=1)),
        "test_acc_min":   float(np.min(test_accs)),
        "test_acc_max":   float(np.max(test_accs)),
        "notes": (
            f"WaveNetwork N={N}, K=5, "
            f"omega=[{WAVE_KWARGS['omega_lo']},{WAVE_KWARGS['omega_hi']}] rad/fr, "
            f"gamma=0.1, sigma_in=0.1, eta_hebb={WAVE_KWARGS['eta_hebb']}, "
            f"eta_hom={WAVE_KWARGS['eta_hom']}, target_act={WAVE_KWARGS['target_act']}, "
            f"w_decay={WAVE_KWARGS['w_decay']}, ridge_alpha=1.0. "
            f"Variant flags: {variant_flags}. "
            f"N_EPOCHS={N_EPOCHS}, patience={PATIENCE}. "
            f"Device: {DEVICE}. "
            f"Speaker-independent split: train [jackson,nicolas,theo,yweweler], "
            f"val [george], test [lucas]."
        ),
        "seed_results": seed_results,
    }

    print(f"\n  {variant_name} summary:")
    print(f"    val_acc  = {result['val_acc_mean']:.4f} ± {result['val_acc_std']:.4f}")
    print(f"    test_acc = {result['test_acc_mean']:.4f} ± {result['test_acc_std']:.4f}"
          f"  (min {result['test_acc_min']:.4f}, max {result['test_acc_max']:.4f})")

    return result


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--variants", type=str, nargs="+",
                        default=list(VARIANTS.keys()),
                        help="Which variants to run (default: all)")
    parser.add_argument("--epochs", type=int, default=N_EPOCHS)
    args = parser.parse_args()

    N_EPOCHS = args.epochs  # allow override

    print(f"Device: {DEVICE}")
    Xm_tr, y_tr, Xm_v, y_v, Xm_te, y_te = load_mel_data()

    results = {}
    for vname in args.variants:
        if vname not in VARIANTS:
            print(f"Unknown variant: {vname}. Options: {list(VARIANTS.keys())}")
            continue
        result = run_variant(
            vname, VARIANTS[vname], args.seeds,
            Xm_tr, y_tr, Xm_v, y_v, Xm_te, y_te,
        )
        save_result(result)
        append_to_results_log(
            result,
            hypothesis=HYPOTHESES[vname],
            interpretation="(fill in after running)",
        )
        results[vname] = result

    # Final summary table
    print(f"\n{'='*60}")
    print("PHASE 2 SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Variant':<22} {'test_acc':>10}  {'±':>6}")
    print(f"  {'-'*22}  {'-'*8}  {'-'*6}")
    # Phase 1 reference line
    print(f"  {'[esn baseline]':<22} {'0.352':>10}  {'0.068':>6}")
    print(f"  {'[logreg_mel_flat]':<22} {'0.416':>10}  {'0.015':>6}")
    print(f"  {'[cnn_1d]':<22} {'0.463':>10}  {'0.028':>6}")
    print(f"  {'[lstm]':<22} {'0.478':>10}  {'0.058':>6}")
    print()
    for vname, r in results.items():
        print(f"  {vname:<22} {r['test_acc_mean']:>10.4f}  {r['test_acc_std']:>6.4f}")
