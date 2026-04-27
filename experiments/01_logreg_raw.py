"""
Baseline 1: Sanity-floor linear classifier on raw 8000-sample waveform.

A linear classifier has no notion of frequency, time, or locality — just
8000 features per example. We expect this to do poorly (~15-25% on
speaker-independent FSDD); that's the point. Anything that can't beat
this is broken.

Why SGDClassifier(log_loss) over LogisticRegression: on dense 2000×8000
inputs, sklearn's lbfgs solver takes >5 min per fit at default tolerance
and ~3-4s at very loose tolerance. SGD finishes consistently in under a
minute and gets equivalent accuracy.

Speaker-independent split → must generalize to unseen voices.
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

from scripts.eval import evaluate_model, save_result, append_to_results_log


class LogRegRawModel:
    """SGD-based multinomial logistic regression on raw waveform.

    Single fixed alpha — at this accuracy regime sweeping isn't informative.
    """
    ALPHA = 1e-3
    MAX_ITER = 50

    def __init__(self, seed: int):
        self.seed = seed
        self.scaler = None
        self.clf = None

    def fit(self, X_train, y_train):
        self.scaler = StandardScaler()
        Xtr = self.scaler.fit_transform(X_train).astype(np.float32)
        self.clf = SGDClassifier(
            loss="log_loss", alpha=self.ALPHA,
            max_iter=self.MAX_ITER, tol=1e-3,
            random_state=self.seed,
        )
        self.clf.fit(Xtr, y_train)
        return self

    def predict(self, X):
        Xs = self.scaler.transform(X).astype(np.float32)
        return self.clf.predict(Xs)


def factory(seed):
    return LogRegRawModel(seed)


def train_fn(model, X_train, y_train, X_val, y_val):
    return model.fit(X_train, y_train)


def predict_fn(model, X):
    return model.predict(X)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    result = evaluate_model(
        name="logreg_raw",
        factory=factory,
        train_fn=train_fn,
        predict_fn=predict_fn,
        seeds=args.seeds,
        notes="SGDClassifier(log_loss) on raw 8000-sample waveform with "
              "StandardScaler. alpha=1e-3, max_iter=50. Speaker-independent "
              "split: train [jackson, nicolas, theo, yweweler], val [george], "
              "test [lucas].",
    )
    save_result(result)
    append_to_results_log(
        result,
        hypothesis="Sanity floor: how well can a linear classifier on raw "
                   "waveform classify FSDD with speaker-independent eval?",
        interpretation="(fill in after running based on observed test_acc)",
    )
