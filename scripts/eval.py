"""
Common evaluation harness. Every model — baseline or wave-net — goes through
this. Ensures identical splits, identical metrics, identical reporting format.

Usage:
    from scripts.eval import evaluate_model, save_result

    def my_model_factory(seed):
        return MyModel(seed=seed)

    def my_train_fn(model, X_train, y_train, X_val, y_val):
        model.fit(X_train, y_train)   # whatever the model's API is
        return model

    def my_predict_fn(model, X):
        return model.predict(X)

    result = evaluate_model(
        name="logreg_raw",
        factory=my_model_factory,
        train_fn=my_train_fn,
        predict_fn=my_predict_fn,
        seeds=[0, 1, 2, 3, 4],
    )
    save_result(result)
"""
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Any

import numpy as np

from scripts.fsdd import load_split

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True, parents=True)


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean())


def per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 10) -> Dict[int, float]:
    out = {}
    for c in range(n_classes):
        mask = y_true == c
        out[int(c)] = float((y_pred[mask] == c).mean()) if mask.any() else float("nan")
    return out


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 10) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def evaluate_model(
    name: str,
    factory: Callable[[int], Any],
    train_fn: Callable,
    predict_fn: Callable,
    seeds: List[int],
    notes: str = "",
) -> Dict:
    """Run model across multiple seeds, compute val/test metrics, return result dict."""
    print(f"\n=== Evaluating {name} ===")
    print(f"Loading data...")
    X_train, y_train, _ = load_split("train")
    X_val,   y_val,   _ = load_split("val")
    X_test,  y_test,  _ = load_split("test")
    print(f"Train {X_train.shape}, val {X_val.shape}, test {X_test.shape}")

    seed_results = []
    for seed in seeds:
        print(f"\n--- seed {seed} ---")
        t0 = time.time()
        np.random.seed(seed)
        model = factory(seed)
        model = train_fn(model, X_train, y_train, X_val, y_val)
        train_time = time.time() - t0

        t0 = time.time()
        y_val_pred  = predict_fn(model, X_val)
        y_test_pred = predict_fn(model, X_test)
        eval_time = time.time() - t0

        val_acc  = accuracy(y_val,  y_val_pred)
        test_acc = accuracy(y_test, y_test_pred)
        val_per_class  = per_class_accuracy(y_val,  y_val_pred)
        test_per_class = per_class_accuracy(y_test, y_test_pred)
        cm_test = confusion(y_test, y_test_pred)

        print(f"  val_acc = {val_acc:.4f}  test_acc = {test_acc:.4f}  "
              f"train_time = {train_time:.1f}s  eval_time = {eval_time:.1f}s")

        seed_results.append({
            "seed": seed,
            "val_acc": val_acc,
            "test_acc": test_acc,
            "val_per_class": val_per_class,
            "test_per_class": test_per_class,
            "confusion_test": cm_test.tolist(),
            "train_time_sec": train_time,
            "eval_time_sec": eval_time,
        })

    val_accs  = [r["val_acc"]  for r in seed_results]
    test_accs = [r["test_acc"] for r in seed_results]
    summary = {
        "name": name,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "n_seeds": len(seeds),
        "val_acc_mean":  float(np.mean(val_accs)),
        "val_acc_std":   float(np.std(val_accs, ddof=1) if len(val_accs) > 1 else 0.0),
        "test_acc_mean": float(np.mean(test_accs)),
        "test_acc_std":  float(np.std(test_accs, ddof=1) if len(test_accs) > 1 else 0.0),
        "test_acc_min":  float(np.min(test_accs)),
        "test_acc_max":  float(np.max(test_accs)),
        "notes": notes,
        "seed_results": seed_results,
    }

    print(f"\n=== {name} summary ===")
    print(f"  val_acc  = {summary['val_acc_mean']:.4f} ± {summary['val_acc_std']:.4f}")
    print(f"  test_acc = {summary['test_acc_mean']:.4f} ± {summary['test_acc_std']:.4f}  "
          f"(min {summary['test_acc_min']:.4f}, max {summary['test_acc_max']:.4f})")

    return summary


def save_result(result: Dict, filename: str = None) -> Path:
    if filename is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{result['name']}_{ts}.json"
    path = RESULTS_DIR / filename
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved result to {path}")
    return path


def append_to_results_log(result: Dict, hypothesis: str, interpretation: str):
    """Append a markdown-formatted entry to results/RESULTS.md."""
    log_path = RESULTS_DIR / "RESULTS.md"
    if not log_path.exists():
        log_path.write_text("# Results log\n\nOne entry per experiment, newest at top.\n\n---\n\n")

    existing = log_path.read_text()
    entry = f"""## {result['name']} — {result['timestamp']}

**Hypothesis**: {hypothesis}

**Method**: {result.get('notes', '(see code)')}

**Result**: test_acc = **{result['test_acc_mean']:.4f} ± {result['test_acc_std']:.4f}** \
(val_acc = {result['val_acc_mean']:.4f} ± {result['val_acc_std']:.4f}, n_seeds = {result['n_seeds']})

**Interpretation**: {interpretation}

---

"""
    # Insert after header
    header_end = existing.find("---\n\n") + len("---\n\n")
    new_content = existing[:header_end] + entry + existing[header_end:]
    log_path.write_text(new_content)
    print(f"Logged to {log_path}")
