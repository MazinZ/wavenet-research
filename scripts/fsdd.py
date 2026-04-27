"""
Free Spoken Digit Dataset (FSDD) downloader and loader.

FSDD: ~3000 recordings of digits 0-9 spoken by 6 speakers, 8kHz wav files.
Source: https://github.com/Jakobovski/free-spoken-digit-dataset

Files are named <digit>_<speaker>_<index>.wav, e.g. 0_jackson_5.wav.

We define train/val/test by SPEAKER (speaker-independent eval) so the model
must generalize to unseen voices — this is the harder, more meaningful split.
"""

import os
import json
import hashlib
from pathlib import Path
from typing import Tuple, List

import numpy as np

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"
FSDD_DIR = DATA_ROOT / "fsdd"
FSDD_RECORDINGS = FSDD_DIR / "recordings"
FSDD_REPO_URL = "https://github.com/Jakobovski/free-spoken-digit-dataset.git"

# Speaker-independent splits.
# As of FSDD v1.0.10 there are 6 speakers: jackson, nicolas, theo, yweweler, george, lucas.
# Splits: 4 train, 1 val, 1 test. Documented for reproducibility.
SPEAKER_SPLITS = {
    "train": ["jackson", "nicolas", "theo", "yweweler"],
    "val":   ["george"],
    "test":  ["lucas"],
}

SAMPLE_RATE = 8000
TARGET_LENGTH = 8000   # 1 second; FSDD clips are < 1s, we'll right-pad with zeros


def download_fsdd():
    """Clone FSDD repo if not already present."""
    if FSDD_RECORDINGS.exists() and len(list(FSDD_RECORDINGS.glob("*.wav"))) > 100:
        print(f"FSDD already present at {FSDD_DIR} ({len(list(FSDD_RECORDINGS.glob('*.wav')))} files)")
        return
    DATA_ROOT.mkdir(exist_ok=True, parents=True)
    print(f"Cloning FSDD into {FSDD_DIR}...")
    os.system(f"git clone --depth 1 {FSDD_REPO_URL} {FSDD_DIR}")
    n = len(list(FSDD_RECORDINGS.glob("*.wav")))
    print(f"Done. {n} wav files.")


def parse_filename(fname: str) -> Tuple[int, str, int]:
    """Parse '0_jackson_5.wav' -> (digit, speaker, index)."""
    stem = Path(fname).stem
    parts = stem.split("_")
    if len(parts) != 3:
        raise ValueError(f"Unexpected FSDD filename: {fname}")
    digit = int(parts[0])
    speaker = parts[1]
    index = int(parts[2])
    return digit, speaker, index


def load_wav_16bit_pcm(path: Path) -> np.ndarray:
    """Load a 16-bit PCM mono WAV at 8kHz. Returns float32 in [-1, 1].

    Avoids scipy.io.wavfile dependency by parsing the WAV header directly.
    Handles only the common case (16-bit PCM mono) since FSDD is uniform.
    """
    with open(path, "rb") as f:
        data = f.read()
    # Minimal RIFF/WAVE parse
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE", f"Not a WAV: {path}"
    # Find 'fmt ' and 'data' chunks
    i = 12
    fmt_chunk = None
    data_chunk = None
    while i < len(data) - 8:
        chunk_id = data[i:i+4]
        chunk_sz = int.from_bytes(data[i+4:i+8], "little")
        if chunk_id == b"fmt ":
            fmt_chunk = data[i+8:i+8+chunk_sz]
        elif chunk_id == b"data":
            data_chunk = data[i+8:i+8+chunk_sz]
            break
        i += 8 + chunk_sz + (chunk_sz % 2)
    assert fmt_chunk is not None and data_chunk is not None
    audio_format = int.from_bytes(fmt_chunk[0:2], "little")
    n_channels = int.from_bytes(fmt_chunk[2:4], "little")
    sample_rate = int.from_bytes(fmt_chunk[4:8], "little")
    bits_per_sample = int.from_bytes(fmt_chunk[14:16], "little")
    assert audio_format == 1, f"Non-PCM WAV: {path}"
    assert n_channels == 1, f"Non-mono WAV: {path}"
    assert bits_per_sample == 16, f"Non-16bit WAV: {path}"
    samples = np.frombuffer(data_chunk, dtype=np.int16).astype(np.float32) / 32768.0
    if sample_rate != SAMPLE_RATE:
        # FSDD is 8kHz; if not, raise rather than silently resample
        raise ValueError(f"Expected {SAMPLE_RATE} Hz, got {sample_rate} Hz: {path}")
    return samples


def normalize_length(x: np.ndarray, target: int = TARGET_LENGTH) -> np.ndarray:
    """Right-pad with zeros or truncate so all samples are exactly `target` long."""
    if len(x) >= target:
        return x[:target]
    out = np.zeros(target, dtype=np.float32)
    out[:len(x)] = x
    return out


def load_split(split: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load a split. Returns (X, y, filenames):
    X: (n, TARGET_LENGTH) float32 in [-1, 1]
    y: (n,) int64 digit labels
    filenames: list of source file basenames (for debugging / qualitative)
    """
    assert split in SPEAKER_SPLITS, f"Unknown split: {split}"
    speakers = set(SPEAKER_SPLITS[split])
    files = sorted(FSDD_RECORDINGS.glob("*.wav"))
    X_list, y_list, fnames = [], [], []
    for f in files:
        try:
            digit, speaker, _ = parse_filename(f.name)
        except ValueError:
            continue
        if speaker not in speakers:
            continue
        x = load_wav_16bit_pcm(f)
        x = normalize_length(x)
        X_list.append(x)
        y_list.append(digit)
        fnames.append(f.name)
    X = np.stack(X_list)
    y = np.array(y_list, dtype=np.int64)
    return X, y, fnames


def dataset_info():
    """Print summary stats — useful sanity check."""
    info = {}
    for split in SPEAKER_SPLITS:
        X, y, _ = load_split(split)
        info[split] = {
            "n_samples": int(X.shape[0]),
            "shape": list(X.shape),
            "speakers": SPEAKER_SPLITS[split],
            "label_counts": {int(d): int((y == d).sum()) for d in range(10)},
            "amplitude_mean": float(np.abs(X).mean()),
            "amplitude_max":  float(np.abs(X).max()),
        }
    print(json.dumps(info, indent=2))
    return info


if __name__ == "__main__":
    download_fsdd()
    print("\nDataset summary:")
    dataset_info()
