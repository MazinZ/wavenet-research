"""
Google Speech Commands v0.02 loader.

35 word classes (no silence / unknown).
Official file-based splits: validation_list.txt and testing_list.txt
are included in the tar. Everything else is training.

Audio: 16 kHz, 1-second clips, zero-padded to 16000 samples.
"""

import tarfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from scipy.io import wavfile

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "speech_commands"
TAR_URL  = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
TAR_PATH = DATA_DIR / "speech_commands_v0.02.tar.gz"

# Sorted alphabetically so label indices are deterministic
WORDS = sorted([
    "backward", "bed", "bird", "cat", "dog", "down", "eight", "five",
    "follow", "forward", "four", "go", "happy", "house", "learn", "left",
    "marvin", "nine", "no", "off", "on", "one", "right", "seven", "sheila",
    "six", "stop", "three", "tree", "two", "up", "visual", "wow", "yes", "zero",
])
WORD2IDX = {w: i for i, w in enumerate(WORDS)}
N_CLASSES = len(WORDS)   # 35
SR        = 16000
N_SAMPLES = 16000        # 1 second, zero-pad shorter clips


def _ensure_extracted():
    """Download and extract if not already done."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    extracted_marker = DATA_DIR / "validation_list.txt"

    if not extracted_marker.exists():
        if not TAR_PATH.exists():
            print(f"Downloading Speech Commands v0.02 (~2.3 GB)...")
            urlretrieve(TAR_URL, TAR_PATH)
            print("  Done.")
        print("Extracting...")
        with tarfile.open(TAR_PATH) as tf:
            tf.extractall(DATA_DIR)
        print("  Done.")


def _load_split_files():
    """Return sets of relative paths (word/file.wav) for val and test splits."""
    with open(DATA_DIR / "validation_list.txt") as f:
        val_files = set(l.strip() for l in f if l.strip())
    with open(DATA_DIR / "testing_list.txt") as f:
        test_files = set(l.strip() for l in f if l.strip())
    return val_files, test_files


def _read_wav(path: Path) -> np.ndarray:
    """Load wav, return float32 array zero-padded to N_SAMPLES."""
    rate, data = wavfile.read(path)
    if data.ndim > 1:
        data = data[:, 0]
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    else:
        data = data.astype(np.float32)
    if len(data) < N_SAMPLES:
        data = np.pad(data, (0, N_SAMPLES - len(data)))
    else:
        data = data[:N_SAMPLES]
    return data


def load_split(split: str, cache=True):
    """
    Load Speech Commands split.

    Parameters
    ----------
    split : "train" | "val" | "test"
    cache : save/load numpy cache for speed

    Returns
    -------
    X : (n, 16000) float32
    y : (n,) int64
    words : list[str] — word label per example
    """
    assert split in ("train", "val", "test"), f"Unknown split: {split}"
    _ensure_extracted()

    cache_path = DATA_DIR / f"cache_{split}.npz"
    if cache and cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        return data["X"], data["y"], list(data["words"])

    val_files, test_files = _load_split_files()

    X, y, words = [], [], []
    for word in WORDS:
        word_dir = DATA_DIR / word
        if not word_dir.is_dir():
            continue
        for wav_path in sorted(word_dir.glob("*.wav")):
            rel = f"{word}/{wav_path.name}"
            if split == "val"   and rel not in val_files:  continue
            if split == "test"  and rel not in test_files: continue
            if split == "train" and (rel in val_files or rel in test_files): continue
            X.append(_read_wav(wav_path))
            y.append(WORD2IDX[word])
            words.append(word)

    X = np.stack(X).astype(np.float32)
    y = np.array(y, dtype=np.int64)

    if cache:
        np.savez(cache_path, X=X, y=y, words=np.array(words))
        print(f"  Cached {split} → {cache_path.name}")

    return X, y, words
