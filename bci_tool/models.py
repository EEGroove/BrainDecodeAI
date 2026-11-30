"""Compact EEG network and two paradigm-specific reference decoders."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import torch
from torch import nn

from .data import PARADIGMS, Paradigm, preprocess


class EEGNet(nn.Module):
    """EEGNet-style temporal, depthwise spatial and separable temporal convolutions."""

    def __init__(self, paradigm: Paradigm):
        super().__init__()
        width = 8
        features = 16
        channels = len(paradigm.channels)
        kernel = paradigm.fs // (4 if paradigm.name == "mi" else 2) | 1
        self.features = nn.Sequential(
            nn.Conv2d(1, width, (1, kernel), padding=(0, kernel // 2), bias=False),
            nn.BatchNorm2d(width),
            nn.Conv2d(width, features, (channels, 1), groups=width, bias=False),
            nn.BatchNorm2d(features),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(0.25),
            nn.Conv2d(features, features, (1, 17), padding=(0, 8), groups=features, bias=False),
            nn.Conv2d(features, features, 1, bias=False),
            nn.BatchNorm2d(features),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(0.25),
        )
        self.classifier = nn.Linear(features * (paradigm.samples // 32), len(paradigm.labels))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        features = self.features(values.unsqueeze(1))
        return self.classifier(features.flatten(1))


def probabilities(model: EEGNet, scale: torch.Tensor, values: np.ndarray) -> np.ndarray:
    with torch.inference_mode():
        inputs = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32)) / scale
        return torch.softmax(model(inputs), dim=1).numpy()


def fit_eegnet(
    x: np.ndarray, y: np.ndarray, paradigm: Paradigm, seed: int, epochs: int,
    *, on_epoch: Callable[[int, float], None] | None = None,
) -> tuple[EEGNet, torch.Tensor]:
    torch.manual_seed(seed)
    scale = torch.from_numpy(x.std(axis=(0, 2), dtype=np.float64).astype(np.float32))
    scale = scale.clamp_min(1e-6).reshape(1, -1, 1)
    inputs = torch.from_numpy(x) / scale
    labels = torch.as_tensor(y, dtype=torch.long)
    model = EEGNet(paradigm)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_function = nn.CrossEntropyLoss()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for indices in torch.randperm(len(labels)).split(64):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(inputs[indices]), labels[indices])
            loss.backward()
            optimizer.step()
            if on_epoch is not None:
                total_loss += float(loss.detach()) * indices.numel()
        if on_epoch is not None:
            on_epoch(epoch, total_loss / len(labels))
    return model.eval(), scale


class CSPLDA:
    def fit(self, x: np.ndarray, y: np.ndarray) -> "CSPLDA":
        covariances = x.astype(np.float64) @ x.astype(np.float64).transpose(0, 2, 1)
        trace = np.trace(covariances, axis1=1, axis2=2).clip(min=1e-12)
        covariances /= trace[:, None, None]
        averages = [covariances[y == label].mean(axis=0) for label in (0, 1)]
        channels = x.shape[1]
        regularizer = 0.05 * np.eye(channels) / channels
        left, right = [0.95 * avg + regularizer for avg in averages]
        _, filters = eigh(left, left + right)
        components = min(3, channels // 2)
        self.filters = np.column_stack((filters[:, :components], filters[:, -components:]))
        self.classifier = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        self.classifier.fit(self.features(x), y)
        return self

    def features(self, x: np.ndarray) -> np.ndarray:
        components = self.filters.T @ x
        variance = components.var(axis=-1).clip(min=1e-12)
        return np.log(variance / variance.sum(axis=1, keepdims=True))

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classifier.predict(self.features(x))

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.classifier.predict_proba(self.features(x))


class SSVEPCCA:
    def __init__(self, paradigm: Paradigm):
        time = np.arange(paradigm.samples) / paradigm.fs
        self.references = []
        for frequency in paradigm.frequencies:
            phase = 2 * np.pi * frequency * time[:, None] * np.arange(1, 4)
            signals = np.column_stack((np.sin(phase), np.cos(phase)))
            signals -= signals.mean(axis=0, keepdims=True)
            basis, _ = np.linalg.qr(signals)
            self.references.append(basis)
        self.references = np.stack(self.references)

    def predict(self, x: np.ndarray) -> np.ndarray:
        results = []
        for trial in x:
            centered = trial.T.astype(np.float64)
            centered -= centered.mean(axis=0, keepdims=True)
            basis, singular, _ = np.linalg.svd(centered, full_matrices=False)
            rank = np.count_nonzero(singular > singular[0] * 1e-9)
            if not rank:
                results.append(0)
                continue
            cross_corr = basis[:, :rank].T @ self.references
            scores = np.linalg.svd(cross_corr, compute_uv=False)[:, 0]
            results.append(int(scores.argmax()))
        return np.asarray(results)


def save_model(
    path: Path, model: EEGNet, scale: torch.Tensor, paradigm: Paradigm,
    train_subjects: list[int], test_subject: int,
) -> None:
    torch.save(
        {
            "format": 1, "paradigm": paradigm.name, "weights": model.state_dict(),
            "scale": scale, "train_subjects": train_subjects, "test_subject": test_subject,
        },
        path,
    )


def predict_npz(model_path: Path, input_path: Path) -> tuple[Paradigm, np.ndarray]:
    checkpoint = torch.load(model_path, weights_only=True, map_location="cpu")
    if checkpoint.get("format") != 1:
        raise ValueError("Unsupported model checkpoint format")
    paradigm = PARADIGMS[checkpoint["paradigm"]]
    with np.load(input_path, allow_pickle=False) as trial:
        if str(trial["paradigm"].item()) != paradigm.name:
            raise ValueError(f"The checkpoint is for {paradigm.name}, but the input uses a different paradigm")
        if trial["fs"].item() != paradigm.fs or tuple(trial["channels"].tolist()) != paradigm.channels:
            raise ValueError("The input sampling rate or channel order does not match the checkpoint")
        eeg = np.asarray(trial["eeg"], dtype=np.float32)
    batch = eeg[None, ...] if eeg.ndim == 2 else eeg
    model = EEGNet(paradigm)
    model.load_state_dict(checkpoint["weights"])
    return paradigm, probabilities(model.eval(), checkpoint["scale"], preprocess(batch, paradigm))
