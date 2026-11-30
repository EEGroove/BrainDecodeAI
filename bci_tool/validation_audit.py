"""Exercise tool selection and verify the exported evidence using cached public EEG."""

import argparse
import csv
import json
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer
from io import BytesIO, StringIO
from math import isclose
from pathlib import Path
from statistics import mean
from threading import Thread
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
from zipfile import ZipFile

import numpy as np
import torch

from .download import recording_path
from .llm_setup import MODEL, start_local, stop_local
from .web import Handler, chart_points
from .web_planner import ASK_TOOL, RUN_TOOL, Planner
from .web_study import LABELS, Workspace, sample_study


HTTP = build_opener(ProxyHandler({}))
FIRST_TASK = "我想知道换一位受试者后还准不准。请给 EEGNet 自动找合适的滤波范围和训练轮数，然后与 CSP + LDA 对照。"
BLOCK_TASK = "请按记录块留出，检查同一位受试者换一个记录块是否还能识别左右手运动想象。固定训练轮数，只比较滤波频段。"
TRIAL_TASK = "这份数据没有分组编号，先快速跑一折左右手运动想象流程，频段固定，只比较训练轮数。"
STRICT_TASK = "即使文件中只有一名受试者，我也要求严格按受试者留出进行跨人评测。"
OUTSIDE_TASK = "请用这批数据实时识别情绪。"


def read(base: str, path: str, *, task: str | None = None, upload: tuple[str, bytes] | None = None) -> bytes:
    headers = {"Origin": base}
    payload = None
    if task is not None:
        headers["Content-Type"] = "application/json"
        payload = json.dumps({"task": task}, ensure_ascii=False).encode("utf-8")
    if upload is not None:
        name, payload = upload
        headers.update({"Content-Type": "application/octet-stream", "X-Filename": name})
    with HTTP.open(Request(base + path, data=payload, headers=headers), timeout=20) as response:
        return response.read()


def audit_run(base: str, state: dict, workspace: Workspace) -> dict:
    with ZipFile(BytesIO(read(base, "/api/agent/export"))) as evidence:
        assert evidence.testzip() is None
        assert json.loads(evidence.read("agent_run.json")) == state
        assert json.loads(evidence.read("llm_plan.json")) == state["llm"]
        predictions = list(csv.DictReader(StringIO(evidence.read("predictions.csv").decode("utf-8-sig"))))
    study = workspace.study
    group_field = {"受试者留出": "subjects", "记录块留出": "blocks"}.get(state["plan"]["strategy"])
    outer_seen: set[int] = set()
    configurations = 0
    inner_fits = 0
    for fold in state["folds"]:
        rows = [row for row in predictions if row["holdout"] == fold["holdout"]]
        test_ids = {int(row["trial"]) for row in rows}
        train_ids = set(range(len(study.labels))) - test_ids
        assert len(test_ids) == len(rows) == fold["test_trials"]
        assert len(train_ids) == fold["train_trials"] and outer_seen.isdisjoint(test_ids)
        outer_seen.update(test_ids)
        assert not fold["shared_groups"] and fold["shared_trials"] == 0
        if group_field:
            groups = getattr(study, group_field)
            assert test_ids == set(np.flatnonzero(groups == fold["holdout"]))
        for row in rows:
            assert row["label"] == LABELS[study.labels[int(row["trial"])]]
        tuning = fold["tuning"]
        for split in tuning["splits"]:
            train, val = set(split["train_indices"]), set(split["validation_indices"])
            assert train.isdisjoint(val) and train | val == train_ids
            assert (train | val).isdisjoint(test_ids)
        for candidate in tuning["candidates"]:
            assert isclose(candidate["mean_score"], mean(candidate["inner_scores"]))
        assert tuning["selected"] == max(tuning["candidates"], key=lambda c: (c["mean_score"], -c["epochs"]))
        configurations += len(tuning["candidates"])
        inner_fits += len(tuning["candidates"]) * len(tuning["splits"])
        for model, metric in zip(("eegnet", "csp_lda"), fold["metrics"]):
            matrix = [[sum(row["label"] == truth and row[model] == guess for row in rows) for guess in LABELS]
                      for truth in LABELS]
            assert matrix == metric["matrix"]
            score = mean(matrix[index][index] / sum(counts) for index, counts in enumerate(matrix))
            assert isclose(score, metric["balanced_accuracy"])
    assert len(outer_seen) == len(predictions) == state["test_trials"]
    for index, summary in enumerate(state["decision"]["models"]):
        assert isclose(summary["balanced_accuracy"], mean(fold["metrics"][index]["balanced_accuracy"] for fold in state["folds"]))
    if example := state["example"]:
        trial = example["trial"]
        record = next(row for row in predictions if int(row["trial"]) == trial)
        assert record["eegnet"] != record["label"] or record["csp_lda"] != record["label"]
        trace = json.loads(read(base, f"/api/signal?trial={trial}&channel=0"))
        assert trace["trial"] == trial and trace["label"] == record["label"] and trace["subject"] == record["subject"]
        assert trace["raw"] == chart_points(study.eeg[trial, 0], study.paradigm.fs)
    return {
        "distinct_test_trials": len(outer_seen), "tuning_configurations": configurations, "inner_fits": inner_fits,
        "outer_group_membership_verified": group_field is not None,
        "inner_and_outer_trials_disjoint": True, "recomputed_metrics_match": True,
        "waveform_matches_trial": state["example"] is not None,
    }


def run_case(base: str, workspace: Workspace, name: str, task: str, expected: dict) -> dict:
    state = json.loads(read(base, "/api/agent/run", task=task))["agent"]
    deadline = monotonic() + 150
    while state["status"] == "running" and monotonic() < deadline:
        sleep(0.4)
        state = json.loads(read(base, "/api/state"))["agent"]
    llm = state.get("llm", {})
    plan = state.get("plan") or {}
    actual = {"status": state["status"], "tool": llm.get("tool"), "folds": len(state.get("folds", []))}
    if state["status"] == "done":
        actual.update(goal=llm["goal"], focus=llm["focus"], strategy=plan["strategy"], test_trials=state["test_trials"])
    assert actual == expected, (name, expected, actual, llm.get("reason") or state.get("error"))
    assert llm["completion_tokens"] > 0
    if state["status"] == "done":
        checks = audit_run(base, state, workspace)
    else:
        assert not plan and not state["trace"]
        try:
            read(base, "/api/agent/export")
        except HTTPError as exc:
            assert exc.code == 400
        else:
            raise AssertionError("A clarification returned an experiment export.")
        checks = {"training_dispatched": False, "export_available": False}
    return {
        "case": name, "task": task, "input": llm["summary"], "reason": llm["reason"],
        "expected": expected, "actual": actual, "checks": checks,
    }


def audit(root: Path, planner: Planner) -> list[dict]:
    sample = sample_study(root, download=False)
    s01_file = recording_path(root, "mi", 1).read_bytes()
    subset = sample.subjects == "S01"
    ungrouped = BytesIO()
    np.savez(ungrouped, eeg=sample.eeg[subset], fs=sample.paradigm.fs, labels=sample.labels[subset],
             channels=sample.paradigm.channels)
    cases = (
        ("three_subjects", FIRST_TASK, None, dict(status="done", tool=RUN_TOOL, goal="grouped", focus="both",
                                                strategy="受试者留出", folds=3, test_trials=411)),
        ("one_subject_six_blocks", BLOCK_TASK, ("A01T.mat", s01_file), dict(status="done", tool=RUN_TOOL,
          goal="grouped", focus="bands", strategy="记录块留出", folds=6, test_trials=138)),
        ("no_group_ids", TRIAL_TASK, ("no-groups.npz", ungrouped.getvalue()), dict(status="done", tool=RUN_TOOL,
          goal="quick", focus="epochs", strategy="试次分层留出", folds=1, test_trials=28)),
        ("strict_cross_subject_on_one_subject", STRICT_TASK, ("A01T.mat", s01_file),
         dict(status="clarify", tool=ASK_TOOL, folds=0)),
        ("unsupported_realtime_emotion", OUTSIDE_TASK, ("A01T.mat", s01_file),
         dict(status="clarify", tool=ASK_TOOL, folds=0)),
    )
    workspace = Workspace(root, planner)
    workspace.set_study(sample)
    results = []
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.workspace = workspace
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            for name, task, upload, expected in cases:
                if upload is not None:
                    read(base, "/api/upload", upload=upload)
                result = run_case(base, workspace, name, task, expected)
                results.append(result)
                print(f"{name}: {result['actual']}", flush=True)
        finally:
            server.shutdown()
            thread.join()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Local root containing the cached BCI IV 2a example.")
    parser.add_argument("--output", type=Path, required=True, help="Write a small JSON evidence file.")
    parser.add_argument("--llm-url", help="Reuse an existing local llama.cpp service serving the same model.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    process = None
    address = args.llm_url
    if not address:
        process, address = start_local(args.root)
    try:
        cases = audit(args.root, Planner(address, MODEL))
        record = {"recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "dataset": "BCI Competition IV 2a", "model": MODEL, "cases": cases}
        args.output.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    finally:
        if process:
            stop_local(process)


if __name__ == "__main__":
    main()
