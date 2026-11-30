"""Import, preprocess and decode one local motor-imagery study."""

from dataclasses import dataclass, replace
from datetime import datetime
from io import BytesIO
from pathlib import Path
import re
from threading import Lock, Thread
from time import perf_counter
from typing import TYPE_CHECKING
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
import torch

from .data import PARADIGMS, Paradigm, preprocess, read_mi
from .download import fetch, recording_path
from .evaluation import inference_time
from .models import CSPLDA, EEGNet, fit_eegnet, probabilities

if TYPE_CHECKING:
    from .web_planner import Planner


MI = PARADIGMS["mi"]
SAMPLE_SUBJECTS = (1, 2, 3)
SEED = 20261120
LABELS = ("左手", "右手")
MAX_UPLOAD = 64 * 1024 * 1024
MAX_EEG_BYTES = 128 * 1024 * 1024


@dataclass(frozen=True)
class Study:
    name: str
    source: str
    paradigm: Paradigm
    eeg: np.ndarray
    labels: np.ndarray
    subjects: np.ndarray
    blocks: np.ndarray
    trials: np.ndarray

    def summary(self) -> dict:
        return {
            "name": self.name, "source": self.source, "fs": self.paradigm.fs,
            "channels": self.paradigm.channels, "trials": len(self.labels),
            "subjects": len(set(self.subjects)), "class_counts": np.bincount(self.labels, minlength=2).tolist(),
            "duration": self.eeg.shape[-1] / self.paradigm.fs,
            "max_start": (self.eeg.shape[-1] - self.paradigm.samples) / self.paradigm.fs,
        }

    def split_choices(self) -> tuple[str, list[str]]:
        for name, groups in (("受试者留出", self.subjects), ("记录块留出", self.blocks)):
            if len(set(groups)) > 1:
                choices = [
                    group for group in sorted(set(groups))
                    if len(np.unique(self.labels[groups == group])) == 2
                    and len(np.unique(self.labels[groups != group])) == 2
                ]
                return name, choices
        return "试次分层留出", ["20% 测试集"]


@dataclass(frozen=True)
class Prepared:
    eeg: np.ndarray
    start: float
    low: float
    high: float
    standardize: bool

    def options(self) -> dict:
        return {"start": self.start, "low": self.low, "high": self.high, "standardize": self.standardize}


@dataclass(frozen=True)
class Run:
    report: dict
    predictions: list[dict]
    net: EEGNet
    scale: torch.Tensor
    baseline: CSPLDA
    test_indices: np.ndarray


def from_mat(source, name: str, subject: str) -> Study:
    waves, labels, blocks, trials = read_mi(source, MI, start=0, duration=4)
    if not np.isfinite(waves).all() or np.bincount(labels, minlength=2).min() < 5:
        raise ValueError("MAT 需含有效脑电，每类至少需要 5 条有标签试次。")
    return Study(
        name, "BCI Competition IV 2a · MATLAB", MI, np.ascontiguousarray(waves, dtype=np.float32),
        labels, np.full(len(labels), subject), np.char.add("Run ", blocks.astype(str)), trials,
    )


def sample_study(root: Path, *, download: bool) -> Study:
    if download:
        fetch(root, "mi", SAMPLE_SUBJECTS)
    data = [
        from_mat(recording_path(root, "mi", sid), f"A{sid:02d}T.mat", f"S{sid:02d}")
        for sid in SAMPLE_SUBJECTS
    ]
    return Study(
        "BCI Competition IV 2a", "公开脑电示例 · S01–S03 · T 场次", MI,
        np.concatenate([item.eeg for item in data]),
        np.concatenate([item.labels for item in data]),
        np.concatenate([item.subjects for item in data]),
        np.concatenate([item.blocks for item in data]),
        np.concatenate([item.trials for item in data]),
    )


def string_vector(payload, key: str, length: int, default: str) -> np.ndarray:
    if key not in payload:
        return np.full(length, default)
    vector = payload[key]
    if vector.shape != (length,) or vector.dtype.kind not in "biufSU":
        raise ValueError(f"{key} 应是一维编号或名称数组，长度为 {length}。")
    values = np.char.strip(vector.astype(str))
    if any(not value or len(value) > 48 or any(ord(c) < 32 for c in value) for value in values):
        raise ValueError(f"{key} 中的名称须为 1 到 48 个可显示字符。")
    return values


def from_npz(content: bytes, name: str) -> Study:
    with ZipFile(BytesIO(content)) as archive:
        if sum(item.file_size for item in archive.infolist()) > MAX_EEG_BYTES:
            raise ValueError("解压后的 NPZ 超过 128 MB，请缩小数据集。")
    with np.load(BytesIO(content), allow_pickle=False) as payload:
        raw = payload["eeg"]
        if raw.ndim != 3 or raw.dtype.kind not in "iuf":
            raise ValueError("eeg 应为 [试次, 通道, 时间点] 的实数数组。")
        sample_rate = float(payload["fs"].item())
        if not sample_rate.is_integer() or not 64 <= sample_rate <= 1024:
            raise ValueError("fs 应为 64–1024 Hz 的整数采样率。")
        fs = int(sample_rate)
        count, channel_count, samples = raw.shape
        if not 10 <= count <= 4000 or not 2 <= channel_count <= 64 or not 2 * fs <= samples <= 20 * fs:
            raise ValueError("NPZ 支持 10–4000 条试次、2–64 个通道，每条至少 2 秒、最多 20 秒。")
        if raw.size * 4 > MAX_EEG_BYTES:
            raise ValueError("转换后的脑电数组超过 128 MB，请缩小数据集。")
        eeg = np.ascontiguousarray(raw, dtype=np.float32)
        if not np.isfinite(eeg).all():
            raise ValueError("脑电包含非有限数值。")
        aliases = {"0": 0, "0.0": 0, "left_hand": 0, "左手": 0,
                   "1": 1, "1.0": 1, "right_hand": 1, "右手": 1}
        codes = string_vector(payload, "labels", count, "")
        if any(code not in aliases for code in codes):
            raise ValueError("labels 必须包含两类，使用 0/1（左手/右手）或 left_hand/right_hand。")
        labels = np.asarray([aliases[code] for code in codes])
        if np.bincount(labels, minlength=2).min() < 5:
            raise ValueError("每类至少需要 5 条试次。")
        if "channels" in payload:
            channels = tuple(string_vector(payload, "channels", channel_count, ""))
            if len(set(channels)) != channel_count:
                raise ValueError("通道名称不可重复。")
        else:
            channels = tuple(f"Ch{i + 1:02d}" for i in range(channel_count))
        subjects = string_vector(payload, "subjects", count, "S01")
        blocks = string_vector(payload, "blocks", count, "Run 1")
        paradigm = replace(MI, fs=fs, channels=channels)
    return Study(name, "本地导入 · NPZ", paradigm, eeg, labels, subjects, blocks, np.arange(1, count + 1))


def uploaded_study(content: bytes, name: str) -> Study:
    extension = Path(name).suffix.lower()
    if extension == ".npz":
        return from_npz(content, name)
    if extension == ".mat":
        match = re.fullmatch(r"A(\d{2})[TE]\.mat", name, flags=re.I)
        subject = f"S{match[1]}" if match else "S01"
        return from_mat(BytesIO(content), name, subject)
    raise ValueError("请选择 BCI IV 2a 的 MAT 文件，或符合格式的带标签 NPZ 文件。")


def prepare(study: Study, body: dict, *, indices: np.ndarray | None = None) -> Prepared:
    fs = study.paradigm.fs
    start = float(body["start"])
    low, high = float(body["low"]), float(body["high"])
    standardize = body["standardize"]
    if not np.isfinite([start, low, high]).all() or type(standardize) is not bool:
        raise ValueError("请输入有效的预处理参数。")
    first = round(start * fs)
    stop = first + study.paradigm.samples
    if start < 0 or stop > study.eeg.shape[-1]:
        raise ValueError("所选起点后的数据须覆盖完整 2 秒，请提前起点。")
    if not 0 < low < high < fs / 2:
        raise ValueError(f"频率须满足 0 < 低截止 < 高截止 < {fs / 2:g} Hz。")
    trials = slice(None) if indices is None else indices
    eeg = preprocess(study.eeg[trials, :, first:stop], study.paradigm, band=(low, high))
    if standardize:
        scale = np.maximum(eeg.std(axis=-1, keepdims=True), 1e-6)
        eeg /= scale
    return Prepared(eeg, first / fs, low, high, standardize)


def split(study: Study, holdout: str) -> tuple[str, np.ndarray, np.ndarray]:
    method, choices = study.split_choices()
    if holdout not in choices:
        raise ValueError("请选择有效的留出组，训练与测试需要分别包含两类试次。")
    if method == "试次分层留出":
        train, test = train_test_split(np.arange(len(study.labels)), test_size=0.2,
                                       stratify=study.labels, random_state=SEED)
        return method, train, np.sort(test)
    groups = study.subjects if method == "受试者留出" else study.blocks
    return method, np.flatnonzero(groups != holdout), np.flatnonzero(groups == holdout)


def train_study(
    study: Study, prepared: Prepared, epochs: int, holdout: str, on_epoch,
    *, baseline_input: Prepared | None = None,
) -> Run:
    started = perf_counter()
    method, train, test = split(study, holdout)
    train_x, test_x = prepared.eeg[train], prepared.eeg[test]
    train_y, test_y = study.labels[train], study.labels[test]
    baseline_train, baseline_test = (train_x, test_x) if baseline_input is None else (
        baseline_input.eeg[train], baseline_input.eeg[test],
    )
    with threadpool_limits(limits=2):
        baseline = CSPLDA().fit(baseline_train, train_y)
        net, scale = fit_eegnet(train_x, train_y, study.paradigm, SEED, epochs, on_epoch=on_epoch)
        scores = probabilities(net, scale, test_x)
        predicted = scores.argmax(axis=1)
        csp = baseline.predict(baseline_test)
        metrics = []
        for name, preds, call, timed_input in (
            ("EEGNet", predicted, lambda eeg: probabilities(net, scale, eeg), test_x),
            ("CSP + LDA", csp, baseline.predict, baseline_test),
        ):
            metrics.append({
                "model": name, "accuracy": float(accuracy_score(test_y, preds)),
                "balanced_accuracy": float(balanced_accuracy_score(test_y, preds)),
                "macro_f1": float(f1_score(test_y, preds, labels=[0, 1], average="macro", zero_division=0)),
                "inference_ms": inference_time(call, timed_input),
                "matrix": confusion_matrix(test_y, preds, labels=[0, 1]).tolist(),
            })
    records = [
        {
            "trial": int(index), "subject": str(study.subjects[index]),
            "block": str(study.blocks[index]), "source_trial": int(study.trials[index]),
            "label": LABELS[test_y[position]], "eegnet": LABELS[predicted[position]],
            "csp_lda": LABELS[csp[position]], "score": float(scores[position, predicted[position]]),
        }
        for position, index in enumerate(test)
    ]
    report = {
        "completed": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data": study.summary(), "preprocessing": prepared.options(),
        "split": method, "holdout": holdout, "train_trials": len(train), "test_trials": len(test),
        "train_subjects": sorted(set(study.subjects[train])), "test_subjects": sorted(set(study.subjects[test])),
        "train_groups": sorted(set(study.blocks[train])) if method == "记录块留出" else [],
        "epochs": epochs, "seed": SEED, "elapsed_s": perf_counter() - started,
        "torch": str(torch.__version__), "metrics": metrics,
    }
    return Run(report, records, net, scale, baseline, test)


class Workspace:
    def __init__(self, root: Path, planner: "Planner | None" = None):
        self.root = root
        self.planner = planner
        self.lock = Lock()
        self.study = None
        self.prepared = None
        self.run = None
        self.job = {"status": "idle", "epoch": 0, "epochs": 0, "loss": []}
        self.agent = {"status": "idle"}
        self.agent_artifact = None

    def require_idle(self):
        if self.job["status"] == "running":
            raise ValueError("训练正在进行，请等待当前实验结束。")
        if self.agent["status"] == "running":
            raise ValueError("智能体正在运行，请等待当前实验结束。")

    def set_study(self, study: Study):
        self.study, self.prepared, self.run = study, None, None
        self.job = {"status": "idle", "epoch": 0, "epochs": 0, "loss": []}
        self.agent = {"status": "idle"}
        self.agent_artifact = None

    def snapshot(self) -> dict:
        if self.study:
            data = self.study.summary()
            data["split"], data["holdouts"] = self.study.split_choices()
        else:
            data = None
        return {
            "data": data, "prepared": self.prepared.options() if self.prepared else None,
            "job": self.job, "report": self.run.report if self.run else None,
            "predictions": self.run.predictions if self.run else [],
            "agent": self.agent, "agent_model": self.planner.model if self.planner else None,
        }

    def begin(self, epochs: int, holdout: str):
        self.require_idle()
        if not self.study or not self.prepared:
            raise ValueError("请先导入数据并运行信号预处理。")
        if type(epochs) is not int or not 1 <= epochs <= 30:
            raise ValueError("训练轮数可选 1–30。")
        study, prepared = self.study, self.prepared
        split(study, holdout)
        self.run = None
        self.job = {"status": "running", "epoch": 0, "epochs": epochs, "loss": []}

        def progress(epoch, loss):
            with self.lock:
                self.job = {**self.job, "epoch": epoch, "loss": [*self.job["loss"], loss]}

        def worker():
            try:
                run = train_study(study, prepared, epochs, holdout, progress)
            except Exception:
                import logging
                logging.exception("BrainDecode training failed")
                with self.lock:
                    self.job = {**self.job, "status": "error", "error": "训练失败。请检查数据与参数，并参考本地终端日志。"}
                return
            with self.lock:
                self.run = run
                self.job = {**self.job, "status": "done"}

        Thread(target=worker, daemon=True, name="brain-decode-train").start()
