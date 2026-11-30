"""Train on multiple participants and evaluate on entirely held-out participants."""

from collections.abc import Callable
import csv
from hashlib import file_digest
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np
import scipy
import sklearn
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits
import torch

from . import __version__
from .data import Paradigm, load_subjects, preprocess
from .download import recording_path
from .models import CSPLDA, SSVEPCCA, fit_eegnet, probabilities, save_model


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def inference_time(predict: Callable, eeg: np.ndarray) -> float:
    predict(eeg[:1])
    durations = []
    for index in range(min(36, len(eeg))):
        before = perf_counter()
        predict(eeg[index:index + 1])
        durations.append((perf_counter() - before) * 1000)
    return float(median(durations))


def run(
    root: Path, paradigm: Paradigm, subjects: tuple[int, ...], holdouts: tuple[int, ...],
    name: str, epochs: int, seed: int, save_weights: bool,
) -> Path:
    if len(subjects) < 2 or any(subject not in subjects for subject in holdouts):
        raise ValueError("Use at least two subjects and select holdouts from those subjects.")
    if not 1 <= epochs <= 100:
        raise ValueError("Epochs must be in the range 1–100.")
    started = perf_counter()
    print(f"Reading {paradigm.dataset} | sample rate {paradigm.fs} Hz | {len(paradigm.channels)} channels", flush=True)
    trials = load_subjects(root, paradigm, subjects)
    eeg = preprocess(trials.eeg, paradigm)
    target = root / "runs" / name
    target.mkdir(parents=True, exist_ok=False)

    labels = np.arange(len(paradigm.labels))
    results, predictions = [], []
    confusion = {
        method: np.zeros((len(labels), len(labels)), dtype=np.int64)
        for method in ("majority", paradigm.baseline, "EEGNet")
    }
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        for holdout in holdouts:
            train = trials.subjects != holdout
            test = ~train
            remaining = sorted(set(trials.subjects[train].tolist()))
            x_train, y_train = eeg[train], trials.labels[train]
            x_test, y_test = eeg[test], trials.labels[test]
            fold_start = perf_counter()
            baseline = CSPLDA().fit(x_train, y_train) if paradigm.name == "mi" else SSVEPCCA(paradigm)
            model, scale = fit_eegnet(x_train, y_train, paradigm, seed + holdout, epochs)
            net_seconds = perf_counter() - fold_start

            def net_predict(values: np.ndarray) -> np.ndarray:
                return probabilities(model, scale, values)

            scores = net_predict(x_test)
            net = scores.argmax(axis=1)
            reference = baseline.predict(x_test)
            guess = np.full(y_test.shape, np.bincount(y_train).argmax())
            methods = {
                "majority": (guess, None),
                paradigm.baseline: (reference, inference_time(baseline.predict, x_test)),
                "EEGNet": (net, inference_time(net_predict, x_test)),
            }
            for method, (values, latency) in methods.items():
                results.append({
                    "paradigm": paradigm.name, "method": method, "test_subject": holdout,
                    "train_subjects": " ".join(map(str, remaining)),
                    "n_train": len(x_train), "n_test": len(x_test),
                    "balanced_accuracy": balanced_accuracy_score(y_test, values),
                    "macro_f1": f1_score(y_test, values, labels=labels, average="macro", zero_division=0),
                    "inference_ms": latency,
                })
                confusion[method] += confusion_matrix(y_test, values, labels=labels)

            for index, origin in enumerate(np.flatnonzero(test)):
                predictions.append({
                    "subject": holdout, "trial_index": index, "block": int(trials.blocks[origin]),
                    "source_trial": int(trials.source_trials[origin]),
                    "true_label": paradigm.labels[y_test[index]],
                    "baseline_label": paradigm.labels[reference[index]],
                    "eegnet_label": paradigm.labels[net[index]],
                    "eegnet_softmax": float(scores[index, net[index]]),
                })
            if save_weights:
                save_model(target / f"eegnet_s{holdout:02d}.pt", model, scale, paradigm, remaining, holdout)
            print(
                f"Held out S{holdout:02d} | train {len(x_train)}, test {len(x_test)} | "
                f"{paradigm.baseline} BA {balanced_accuracy_score(y_test, reference):.3f} | "
                f"EEGNet BA {balanced_accuracy_score(y_test, net):.3f} | fit {net_seconds:.1f}s",
                flush=True,
            )

    write_csv(target / "fold_metrics.csv", results)
    write_csv(target / "predictions.csv", predictions)
    for method, matrix in confusion.items():
        safe_method = method.replace("+", "_").lower()
        rows = [
            {"true_label": label, **dict(zip(paradigm.labels, matrix[index].tolist()))}
            for index, label in enumerate(paradigm.labels)
        ]
        write_csv(target / f"confusion_{safe_method}.csv", rows)

    errors = [row for row in predictions if row["true_label"] != row["eegnet_label"]]
    errors.sort(key=lambda row: row["eegnet_softmax"], reverse=True)
    digest = []
    for subject in subjects:
        source = recording_path(root, paradigm.name, subject)
        with source.open("rb") as stream:
            digest.append({"file": source.name, "sha256": file_digest(stream, "sha256").hexdigest()})
    details = {
        "tool_version": __version__, "paradigm": paradigm.name, "dataset": paradigm.dataset,
        "sampling_hz": paradigm.fs, "channels": paradigm.channels, "labels": paradigm.labels,
        "subjects": subjects, "holdouts": holdouts, "trials": len(eeg), "epochs": epochs,
        "seed": seed, "cpu_threads": 2, "checkpoint_saved": save_weights,
        "input_sha256": digest, "highest_score_errors": errors[:3],
        "runtime": {
            "python": platform.python_version(), "system": platform.system(),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__, "torch": str(torch.__version__),
        },
        "elapsed_seconds": round(perf_counter() - started, 3),
    }
    # A completed run has this final manifest. Partial runs retain a distinct run name.
    (target / "run.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(f"Completed | {len(predictions)} held-out predictions | {details['elapsed_seconds']:.1f}s", flush=True)
    print(f"Output: {target}", flush=True)
    return target
