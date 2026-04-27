"""
Timing benchmark: mel extraction vs delta computation vs oscillator trajectory extraction.

Measures wall-clock cost of each front-end on a fixed batch to quantify the
compute overhead of oscillator preprocessing over mel and delta+mel baselines.
"""

import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import time
import numpy as np
import torch

from scripts.speech_commands import load_split as sc_load
from experiments.sc_logmel_features import extract_logmel_batch as sc_mel
from experiments.sc_logmel_features import N_FRAMES
from models.wave_net import WaveNetwork

DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N         = 200
SIGMA_IDX = 50
N_WARMUP  = 3
N_RUNS    = 20
BATCH     = 256

WAVE_KWARGS = dict(
    N=N, omega_lo=0.5, omega_hi=3.0, gamma=0.1,
    sigma_in=0.1, K=5, eta_hebb=0.005, eta_hom=0.1,
    target_act=0.1, w_decay=0.005, ridge_alpha=1.0,
    hebbian=False, homeostasis=False, random_coupling=False, tanh_units=False,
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


def compute_deltas(mel: np.ndarray, width: int = 2) -> np.ndarray:
    B, T, F = mel.shape
    delta = np.zeros_like(mel)
    for t in range(T):
        num = np.zeros((B, F), dtype=np.float32)
        denom = 0.0
        for n in range(1, width + 1):
            t_plus  = min(t + n, T - 1)
            t_minus = max(t - n, 0)
            num   += n * (mel[:, t_plus, :] - mel[:, t_minus, :])
            denom += 2 * n * n
        delta[:, t, :] = num / denom
    return delta


def time_fn(fn, n_warmup=N_WARMUP, n_runs=N_RUNS):
    for _ in range(n_warmup):
        fn()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return np.array(times)


if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    print(f"Batch size: {BATCH}, warmup: {N_WARMUP}, runs: {N_RUNS}\n")

    print("Loading SC data (train split)...")
    X_tr, _, _ = sc_load("train")
    X_batch = X_tr[:BATCH]

    # ── 1. Mel extraction (CPU, numpy) ────────────────────────────────────────
    print("Benchmarking mel extraction...")
    mel_times = time_fn(lambda: sc_mel(X_batch))
    mel_batch = sc_mel(X_batch)
    print(f"  mel:         {np.mean(mel_times)*1000:.1f} ± {np.std(mel_times)*1000:.1f} ms/batch")

    # ── 2. Delta computation (CPU, numpy) ─────────────────────────────────────
    print("Benchmarking delta+mel extraction...")
    def mel_and_delta():
        m = sc_mel(X_batch)
        d1 = compute_deltas(m)
        compute_deltas(d1)
    delta_times = time_fn(mel_and_delta)
    print(f"  mel+Δ+ΔΔ:   {np.mean(delta_times)*1000:.1f} ± {np.std(delta_times)*1000:.1f} ms/batch")

    # ── 3. Oscillator trajectory extraction (GPU) ─────────────────────────────
    print("Benchmarking oscillator trajectory extraction...")
    osc_model = WaveNetwork(seed=0, **WAVE_KWARGS).to(DEVICE)
    osc_model.W_rec = make_freq_neighbor_W_rec(N, SIGMA_IDX).to(DEVICE)
    Xm_gpu = torch.tensor(mel_batch).to(DEVICE)

    def osc_forward():
        with torch.no_grad():
            states, _ = osc_model.forward(Xm_gpu)
        return states

    osc_times = time_fn(osc_forward)
    print(f"  oscillator:  {np.mean(osc_times)*1000:.1f} ± {np.std(osc_times)*1000:.1f} ms/batch")

    # ── Summary ───────────────────────────────────────────────────────────────
    mel_mean   = np.mean(mel_times) * 1000
    delta_mean = np.mean(delta_times) * 1000
    osc_mean   = np.mean(osc_times) * 1000

    print(f"\n{'='*50}")
    print(f"Front-end timing summary (batch={BATCH}, {DEVICE})")
    print(f"{'='*50}")
    print(f"  mel extraction:      {mel_mean:6.1f} ms  (1.0×)")
    print(f"  mel + Δ + ΔΔ:       {delta_mean:6.1f} ms  ({delta_mean/mel_mean:.1f}×)")
    print(f"  oscillator (σ=50):  {osc_mean:6.1f} ms  ({osc_mean/mel_mean:.1f}×)")
    print(f"\nNote: mel/delta run on CPU (numpy); oscillator runs on {DEVICE}.")
    print(f"Oscillator overhead over mel: +{osc_mean - mel_mean:.1f} ms/batch "
          f"= {(osc_mean/mel_mean - 1)*100:.0f}% slower")
