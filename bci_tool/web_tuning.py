"""Select EEGNet hyperparameters using the outer training trials alone."""

from collections.abc import Callable
from itertools import product
from statistics import mean

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from .models import fit_eegnet, probabilities
from .web_study import SEED, Study, prepare


FOCUSES = {"both": "频段与训练轮数", "bands": "仅频段", "epochs": "仅训练轮数"}
INNER_FOLDS = 2


def candidates(base: dict, focus: str) -> list[dict]:
    if focus not in FOCUSES:
        raise ValueError("请选择有效的调参目标。")
    broad = (base["low"], base["high"])
    bands = (broad,) if focus == "epochs" else (broad, (8, 16))
    epochs = (8,) if focus == "bands" else (4, 8)
    return [
        {"low": low, "high": high, "epochs": count}
        for (low, high), count in product(bands, epochs)
    ]


def tuning_splits(study: Study, outer_train: np.ndarray) -> tuple[str, list[tuple[np.ndarray, np.ndarray]]]:
    labels = study.labels[outer_train]
    people = study.subjects[outer_train]
    mode, groups = ("受试者留出", people) if len(set(people)) > 1 else (
        "记录块留出", study.blocks[outer_train],
    )
    grouped = []
    for group in sorted(set(groups)):
        train = np.flatnonzero(groups != group)
        val = np.flatnonzero(groups == group)
        if len(np.unique(labels[train])) == len(np.unique(labels[val])) == 2:
            grouped.append((train, val))
        if len(grouped) == INNER_FOLDS:
            break
    if grouped:
        return mode, grouped
    if np.bincount(labels, minlength=2).min() < INNER_FOLDS:
        raise ValueError("外层训练组中每类至少需要两条试次，才能独立调参。")
    splitter = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED)
    return "试次分层", list(splitter.split(outer_train, labels))


def tune_eegnet(
    study: Study, base: dict, configs: list[dict], outer_train: np.ndarray,
    outer_test: np.ndarray, on_score: Callable[[int, dict], None],
) -> dict:
    if np.intersect1d(outer_train, outer_test).size:
        raise ValueError("内层调参数据含有外层测试试次。")
    scope, splits = tuning_splits(study, outer_train)
    labels = study.labels[outer_train]
    inner = []
    for train, val in splits:
        if np.intersect1d(train, val).size:
            raise ValueError("内层训练与验证试次存在重叠。")
        inner.append({"train_indices": outer_train[train].tolist(), "validation_indices": outer_train[val].tolist()})

    measured = []
    with threadpool_limits(limits=2):
        for index, config in enumerate(configs):
            eeg = prepare(study, {**base, **config}, indices=outer_train).eeg
            scores = []
            for train, val in splits:
                net, scale = fit_eegnet(eeg[train], labels[train], study.paradigm, SEED, config["epochs"])
                classes = probabilities(net, scale, eeg[val]).argmax(axis=1)
                scores.append(float(balanced_accuracy_score(labels[val], classes)))
            result = {**config, "inner_scores": scores, "mean_score": mean(scores)}
            measured.append(result)
            on_score(index + 1, result)
    winner = max(measured, key=lambda item: (item["mean_score"], -item["epochs"]))
    return {"strategy": scope, "splits": inner, "candidates": measured, "selected": winner}
