"""Read source-specific trial windows and prepare them for decoding."""

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

from .download import recording_path


@dataclass(frozen=True)
class Paradigm:
    name: str
    dataset: str
    fs: int
    channels: tuple[str, ...]
    labels: tuple[str, ...]
    frequencies: tuple[float, ...] = ()
    baseline: str = "CSP+LDA"

    @property
    def samples(self) -> int:
        return 2 * self.fs


FREQUENCIES = (
    9.25, 11.25, 13.25, 9.75, 11.75, 13.75,
    10.25, 12.25, 14.25, 10.75, 12.75, 14.75,
)

PARADIGMS = {
    "mi": Paradigm(
        "mi", "BCI Competition IV 2a session T", 250,
        ("Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz",
         "C2", "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz"),
        ("left_hand", "right_hand"),
    ),
    "ssvep": Paradigm(
        "ssvep", "Nakanishi2015", 256,
        ("PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2"),
        tuple(f"{freq:.2f} Hz" for freq in FREQUENCIES),
        frequencies=FREQUENCIES,
        baseline="CCA",
    ),
}


@dataclass(frozen=True)
class Trials:
    eeg: np.ndarray
    labels: np.ndarray
    subjects: np.ndarray
    blocks: np.ndarray
    source_trials: np.ndarray

    def select(self, indices: np.ndarray) -> "Trials":
        return Trials(
            self.eeg[indices], self.labels[indices], self.subjects[indices],
            self.blocks[indices], self.source_trials[indices],
        )


def read_mi(
    path: Path | BinaryIO, paradigm: Paradigm, *, start: float = 0.5, duration: float = 2.0,
) -> tuple[np.ndarray, ...]:
    runs = loadmat(path, variable_names=["data"], simplify_cells=True)["data"]
    source = getattr(path, "name", "uploaded MAT")
    windows, labels, blocks, source_trials = [], [], [], []
    task_run = 0
    offset = round((2 + start) * paradigm.fs)  # the cue starts 2 s after each trial begins
    samples = round(duration * paradigm.fs)
    for run in runs:
        starts = np.asarray(run["trial"]).reshape(-1)
        if not starts.size:  # the session also contains eye-movement calibration runs
            continue
        task_run += 1
        if int(run["fs"]) != paradigm.fs:
            raise ValueError(f"{source}: unexpected sampling rate")
        signal = run["X"]
        if signal.ndim != 2 or signal.shape[1] < len(paradigm.channels):
            raise ValueError(f"{source}: unexpected EEG channel count")
        classes = np.asarray(run["y"]).reshape(-1)
        artifacts = np.asarray(run["artifacts"]).reshape(-1)
        keep = np.flatnonzero(np.isin(classes, [1, 2]) & (artifacts == 0))
        for index in keep:
            first = int(starts[index]) - 1 + offset  # MATLAB -> zero-based indexing
            window = signal[first:first + samples, :len(paradigm.channels)].T
            if first < 0 or window.shape != (len(paradigm.channels), samples):
                raise ValueError(f"{source}: incomplete window in task run {task_run}")
            windows.append(window)
            labels.append(int(classes[index]) - 1)
            blocks.append(task_run)
            source_trials.append(index + 1)
    if not windows:
        raise ValueError(f"{source}: found no valid left/right trials")
    return np.asarray(windows), np.asarray(labels), np.asarray(blocks), np.asarray(source_trials)


def read_ssvep(path: Path, paradigm: Paradigm) -> tuple[np.ndarray, ...]:
    eeg = loadmat(path, variable_names=["eeg"])["eeg"]
    n_classes, n_channels, n_samples, n_blocks = eeg.shape
    if (n_classes, n_channels, n_samples, n_blocks) != (12, 8, 1114, 15):
        raise ValueError(f"{path.name}: unexpected Nakanishi2015 shape {eeg.shape}")
    onset = 39
    start = onset + round(0.135 * paradigm.fs)
    eeg = eeg[:, :, start:start + paradigm.samples, :]
    windows = eeg.transpose(3, 0, 1, 2).reshape(-1, n_channels, paradigm.samples)
    labels = np.tile(np.arange(n_classes), n_blocks)
    blocks = np.repeat(np.arange(1, n_blocks + 1), n_classes)
    return windows, labels, blocks, labels + 1


def load_subject(root: Path, paradigm: Paradigm, subject: int) -> Trials:
    path = recording_path(root, paradigm.name, subject)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run fetch for this paradigm first.")
    reader = read_mi if paradigm.name == "mi" else read_ssvep
    eeg, labels, blocks, source_trials = reader(path, paradigm)
    if not np.isfinite(eeg).all():
        raise ValueError(f"{path.name}: analysis windows contain non-finite samples")
    expected_classes = np.arange(len(paradigm.labels))
    if not np.array_equal(np.unique(labels), expected_classes):
        raise ValueError(f"{path.name}: at least one target class is missing after filtering")
    return Trials(
        np.ascontiguousarray(eeg, dtype=np.float32), labels,
        np.full(labels.shape, subject), blocks, source_trials,
    )


def load_subjects(root: Path, paradigm: Paradigm, subjects: tuple[int, ...]) -> Trials:
    data = [load_subject(root, paradigm, subject) for subject in subjects]
    return Trials(
        np.concatenate([item.eeg for item in data]),
        np.concatenate([item.labels for item in data]),
        np.concatenate([item.subjects for item in data]),
        np.concatenate([item.blocks for item in data]),
        np.concatenate([item.source_trials for item in data]),
    )


def preprocess(
    eeg: np.ndarray, paradigm: Paradigm, *, band: tuple[float, float] = (8, 30),
) -> np.ndarray:
    expected = (len(paradigm.channels), paradigm.samples)
    if eeg.ndim != 3 or eeg.shape[1:] != expected or not len(eeg):
        raise ValueError(f"{paradigm.name} expects a nonempty batch with per-trial shape {expected}")
    if not np.isfinite(eeg).all():
        raise ValueError("EEG input has NaN or infinite samples")
    if paradigm.name == "mi":
        bandpass = butter(4, band, fs=paradigm.fs, btype="bandpass", output="sos")
        eeg = sosfiltfilt(bandpass, eeg, axis=-1)
    # This transformation only uses the trial itself. Dataset-level scaling is train-only.
    return np.ascontiguousarray(eeg - eeg.mean(axis=-1, keepdims=True), dtype=np.float32)


def export_trial(root: Path, paradigm: Paradigm, subject: int, index: int) -> tuple[Path, str]:
    data = load_subject(root, paradigm, subject)
    if not 0 <= index < len(data.labels):
        raise ValueError(f"Trial index must be between 0 and {len(data.labels) - 1}")
    target = root / "trials" / f"{paradigm.name}_s{subject:02d}_trial{index:03d}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    label = paradigm.labels[data.labels[index]]
    np.savez_compressed(
        target, eeg=data.eeg[index], fs=paradigm.fs, channels=paradigm.channels,
        paradigm=paradigm.name, subject=subject, block=data.blocks[index],
        source_trial=data.source_trials[index], expected_label=label,
    )
    return target, label
