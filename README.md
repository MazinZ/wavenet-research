# Wave Network Research

A research codebase for studying biologically-motivated audio front-ends — specifically, banks of log-spaced damped harmonic oscillators used as a drop-in replacement for the mel spectrogram on word classification tasks.

The implementation provides:

- A configurable wave-network module (`models/wave_net.py`) — N coupled damped oscillators with adjustable frequency range, damping (Q), input/recurrent coupling, and optional Hebbian + homeostatic learning rules
- Standardized data loaders for **Free Spoken Digit Dataset (FSDD)** and **Google Speech Commands v0.02**
- A shared evaluation harness (`scripts/eval.py`) used by every experiment for consistent splits, seeds, and metric reporting
- A growing collection of self-contained experiment scripts in `experiments/`

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Datasets are downloaded automatically on first use:

```bash
.venv/bin/python -c "from scripts.fsdd import load_split; load_split('train')"
.venv/bin/python -c "from scripts.speech_commands import load_split; load_split('train')"  # ~2.3 GB
```

Hardware: experiments are intended for a single GPU. Tested on RTX 5070 Ti (16 GB VRAM, Blackwell architecture) with PyTorch nightly + CUDA 12.8. Most scripts complete a single seed in 5–60 minutes.

## Repo layout

```
README.md                 # this file
requirements.txt
data/                     # datasets, gitignored — downloaded by loaders
scripts/
    fsdd.py               # FSDD downloader / loader
    speech_commands.py    # Speech Commands v0.02 downloader / loader
    eval.py               # shared eval harness (multi-seed, JSON output, RESULTS.md log)
models/
    wave_net.py           # coupled damped-oscillator network (frozen-ω + ablation flags)
experiments/              # one runnable script per claim
    01_logreg_raw.py      # baselines on FSDD
    02_logreg_mel.py
    03_cnn_1d.py
    04_lstm.py
    05_esn.py
    06_wave_net.py        # wave-net ablations
    07_oscillator_analysis.py
    07b_static_projection.py
    08_speech_commands.py # raw-waveform CNN on Speech Commands
    09_mlp_readout.py
    10_mlp_analysis.py
    10b_oscillogram_visualization.py
    11_freq_neighbor_coupling.py
    12_oscillator_cnn_readout.py
    13_mel_cnn_readout.py
    14_delta_mel_cnn.py
    15_oscillator_cnn_fsdd.py
    16_phase_coherence.py
    17_learnable_oscillator.py
    18_oscillogram_2d_cnn.py
    19_timewarp_invariance.py
    20_physical_robustness.py
    21_speed_aug_control.py
    sc_logmel_features.py # log-mel feature extractor (matched to oscillator frame rate)
results/                  # gitignored — per-experiment outputs
notebooks/                # exploratory analysis
```

## Running an experiment

Each experiment script is self-contained and runnable from the repo root:

```bash
.venv/bin/python experiments/06_wave_net.py
.venv/bin/python experiments/12_oscillator_cnn_readout.py
.venv/bin/python experiments/19_timewarp_invariance.py
```

By default each runs 5 seeds. CLI flags allow narrowing scope:

```bash
.venv/bin/python experiments/06_wave_net.py --variants ablation_no_hebb --seeds 0 1
```

All output is written to `results/` (JSON + figures) and appended to `results/RESULTS.md`.

## Wave-net configuration

The `WaveNetwork` class (`models/wave_net.py`) implements N coupled damped harmonic oscillators:

```
ẍ_i + 2γω_i ẋ_i + ω_i² x_i = I_i(t) + Σ_j W_rec[i,j] · x_j(t)
```

- **`omega_lo`, `omega_hi`**: log-spaced natural frequencies in rad/frame (1 frame = 10 ms)
- **`gamma`**: damping ratio (Q ≈ 1/(2γ))
- **`W_in`**: random fixed input coupling, ω²-scaled to equalize equilibrium amplitudes
- **`W_rec`**: recurrent coupling — zero (independent), random, frequency-neighbor Gaussian, or Hebbian-learned (depending on flags)
- **`hebbian`, `homeostasis`, `random_coupling`, `tanh_units`**: ablation flags

Integration is symplectic Euler with `K` sub-steps per input frame.

## Conventions

- Every experiment runs a minimum of 5 seeds. Single-seed numbers are not reportable.
- Metric reporting goes through `scripts/eval.py` to enforce consistent splits and aggregation.
- Each experiment script writes its hypothesis as a docstring and saves a JSON summary including `val_acc_mean`, `test_acc_mean`, per-seed details, and a configuration note.
- Negative results are saved alongside positive ones in `results/RESULTS.md`.

## License

MIT (see LICENSE — to be added).
