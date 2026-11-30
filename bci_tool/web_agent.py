"""Plan and execute a bounded, local motor-imagery experiment."""

from collections.abc import Callable
from math import ceil
from statistics import mean
from threading import Thread
from time import perf_counter
import logging

import numpy as np

from .web_study import SEED, Study, Workspace, prepare, split, train_study
from .web_planner import ASK_TOOL, validate_task
from .web_tuning import FOCUSES, candidates, tune_eegnet


GOALS = {"grouped": "分组验证", "quick": "快速检查"}
MAX_FOLDS = 6
MIN_MARGIN = 0.02


def plan_experiment(study: Study, goal: str) -> dict:
    if goal not in GOALS:
        raise ValueError("请选择有效的实验目标。")
    method, choices = study.split_choices()
    holdouts = choices[-1:] if goal == "quick" else choices[:MAX_FOLDS]
    data = study.summary()
    return {
        "goal": GOALS[goal], "data": data, "strategy": method,
        "holdouts": holdouts, "eligible_groups": len(choices),
        "epochs": 12 if goal == "grouped" else 4, "seed": SEED,
        "preprocessing": {
            "start": min(0.5, data["max_start"]), "window_s": 2,
            "low": 8, "high": min(30, data["fs"] / 2 - 1), "standardize": False,
        },
    }


def verify_fold(study: Study, holdout: str) -> tuple[np.ndarray, np.ndarray, dict]:
    strategy, train, test = split(study, holdout)
    groups = {
        "受试者留出": study.subjects, "记录块留出": study.blocks,
    }.get(strategy)
    shared_trials = int(np.intersect1d(train, test).size)
    training_groups = sorted(set(groups[train].tolist())) if groups is not None else []
    testing_groups = sorted(set(groups[test].tolist())) if groups is not None else []
    shared_groups = sorted(set(training_groups) & set(testing_groups))
    if shared_trials or shared_groups:
        raise RuntimeError("核验失败，训练组与测试组出现重叠。")
    return train, test, {
        "holdout": holdout, "train_trials": int(train.size), "test_trials": int(test.size),
        "train_groups": training_groups, "test_groups": testing_groups,
        "shared_trials": shared_trials, "shared_groups": shared_groups,
    }


def assess_results(strategy: str, folds: list[dict]) -> dict:
    summaries = [
        {
            "model": folds[0]["metrics"][index]["model"],
            **{
                field: mean(fold["metrics"][index][field] for fold in folds)
                for field in ("accuracy", "balanced_accuracy", "macro_f1", "inference_ms")
            },
        }
        for index in range(2)
    ]
    deltas = [fold["metrics"][0]["balanced_accuracy"] - fold["metrics"][1]["balanced_accuracy"] for fold in folds]
    wins = [sum(delta > 1e-9 for delta in deltas), sum(delta < -1e-9 for delta in deltas)]
    ties = len(folds) - sum(wins)
    margin = mean(deltas)
    index = 0 if margin >= 0 else 1
    required = ceil(2 * len(folds) / 3)

    if strategy == "试次分层留出":
        title = "仅获得流程检查结果"
        next_action = "补充受试者或独立记录块编号后，重新运行分组验证。"
        preferred = None
    elif len(folds) < 2:
        title = "需要更多留出组"
        next_action = "对更多独立分组运行验证，核对模型差异是否重复出现。"
        preferred = None
    elif abs(margin) >= MIN_MARGIN and wins[index] >= required:
        preferred = summaries[index]["model"]
        title = f"当前数据优先复核 {preferred}"
        next_action = "查看表现较低的留出组，再在新的独立分组复核模型排序。"
    else:
        title = "暂未形成一致的模型排序"
        next_action = "检查两种模型方向相反的留出组，并扩展独立分组。"
        preferred = None
    reason = (
        f"平衡准确率按组等权平均；EEGNet 比 CSP + LDA "
        f"{'高' if margin >= 0 else '低'} {abs(margin) * 100:.1f} 个百分点。"
        f"两种模型分别领先 {wins[0]} 组与 {wins[1]} 组，持平 {ties} 组。"
    )
    return {
        "title": title, "reason": reason, "next_action": next_action,
        "preferred": preferred, "mean_difference": margin, "wins": wins, "ties": ties,
        "rule": "至少两组；组均差距至少 2 个百分点；领先组数达到三分之二。此为实验复核规则。",
        "models": summaries,
    }


def choose_error(folds: list[dict], predictions: list[dict], preferred: str | None) -> dict | None:
    model_index = 0 if preferred == "EEGNet" else 1
    target = "eegnet" if model_index == 0 else "csp_lda"
    other = "csp_lda" if model_index == 0 else "eegnet"
    worst = min(folds, key=lambda fold: fold["metrics"][model_index]["balanced_accuracy"])
    candidate = next(
        (row for row in predictions if row["holdout"] == worst["holdout"] and
         row[target] != row["label"] and row[other] == row["label"]), None,
    )
    if candidate is None:
        candidate = next((row for row in predictions if row[target] != row["label"]), None)
    if candidate is None:
        candidate = next((row for row in predictions if row[other] != row["label"]), None)
    return candidate


def execute_experiment(study: Study, plan: dict, publish: Callable, *, llm: dict | None = None) -> tuple[dict, list[dict]]:
    started = perf_counter()
    trace: list[dict] = []
    folds: list[dict] = []
    predictions: list[dict] = []
    strategy, holdouts = plan["strategy"], plan["holdouts"]

    def emit(action, message, **extra):
        trace.append({"action": action, "message": message, "at_s": round(perf_counter() - started, 2)})
        publish(trace=trace.copy(), folds=folds.copy(), **extra)

    data = plan["data"]
    emit("检查输入", f"读取 {data['trials']} 条试次、{data['subjects']} 名受试者与 {len(data['channels'])} 个通道。")
    if not holdouts:
        emit("停止验证", "现有分组无法使训练集与测试集同时包含左右手标签。请核对分组及标签。", status="blocked")
        return {"status": "blocked"}, []

    configs = plan.get("candidates", [])
    effort = f"每折先在训练组内比较 {len(configs)} 组配置" if configs else f"每折训练 {plan['epochs']} 轮"
    emit("制定方案", f"采用{strategy}，按固定顺序执行 {len(holdouts)} 折，{effort}。", stage="checking")
    if len(holdouts) < plan["eligible_groups"]:
        emit("限定评测范围", f"本次选择了 {len(holdouts)} / {plan['eligible_groups']} 个可用组，范围已记录。")

    audits = []
    tested: set[int] = set()
    for holdout in holdouts:
        train, test, audit = verify_fold(study, holdout)
        if tested.intersection(test.tolist()):
            raise RuntimeError("核验失败，有试次被重复计入测试折。")
        tested.update(test.tolist())
        audits.append((audit, train, test))
    emit("核验划分", "预定各折的训练、测试试次均无重叠。" if strategy == "试次分层留出"
         else "预定各折的训练、测试组均无重叠，测试试次没有重复计数。")

    prepared = prepare(study, plan["preprocessing"])
    flat = np.max(np.ptp(prepared.eeg, axis=2), axis=0) <= 1e-6
    if bool(np.all(flat)):
        emit("停止验证", "预处理后所有通道均接近常量，请核对数据再训练。", status="blocked")
        return {"status": "blocked"}, []
    warnings = []
    if bool(np.any(flat)):
        warnings.append(f"预处理后发现 {int(flat.sum())} 个近恒定通道，建议核对信号质量。")
    if strategy == "试次分层留出":
        warnings.append("缺少区分受试者或独立记录块的分组信息，结果用于检查当前数据的运行流程。")
    if strategy == "记录块留出":
        warnings.append("此结果衡量独立记录块之间的表现。")
    emit("处理脑电", f"已裁切 {prepared.start:g}–{prepared.start + 2:g} 秒并完成 {prepared.low:g}–{prepared.high:g} Hz 带通。", warnings=warnings)

    for index, (audit, planned_train, planned_test) in enumerate(audits, 1):
        holdout = audit["holdout"]
        experiment_input = prepared
        epochs = plan["epochs"]
        tuning = None
        if configs:
            emit("内层自动调参", f"留出 {holdout}，只在其余 {len(planned_train)} 条试次中选择参数。",
                 stage="tuning", current=index, done_candidates=0)

            def on_score(number, item):
                emit("记录候选结果", f"{holdout} · {item['low']:g}–{item['high']:g} Hz · {item['epochs']} 轮 · 内层 {item['mean_score']:.1%}。",
                     done_candidates=number)

            tuning = tune_eegnet(study, plan["preprocessing"], configs, planned_train, planned_test, on_score)
            choice = tuning["selected"]
            epochs = choice["epochs"]
            if (choice["low"], choice["high"]) != (prepared.low, prepared.high):
                experiment_input = prepare(study, {**plan["preprocessing"], **choice})
            emit("锁定参数", f"{holdout} · {choice['low']:g}–{choice['high']:g} Hz · {epochs} 轮 · 内层 {tuning['strategy']}。")

        emit("调用训练", f"第 {index}/{len(holdouts)} 折，留出 {holdout}。",
             stage="training", current=index, epoch=0, fold_epochs=epochs)

        def on_epoch(epoch, _loss):
            publish(epoch=epoch)

        run = train_study(study, experiment_input, epochs, holdout, on_epoch,
                          baseline_input=prepared if tuning else None)
        if not np.array_equal(run.test_indices, planned_test) or len(run.predictions) != audit["test_trials"]:
            raise RuntimeError("核验失败，实际预测与预定留出试次不一致。")
        fold = {**audit, "metrics": run.report["metrics"], "seconds": run.report["elapsed_s"]}
        if tuning:
            fold["tuning"] = tuning
        predictions.extend({"holdout": holdout, **row} for row in run.predictions)
        folds.append(fold)
        net, baseline = fold["metrics"]
        emit("读取真实评测", f"{holdout} · EEGNet {net['balanced_accuracy']:.1%}，CSP + LDA {baseline['balanced_accuracy']:.1%}。")

    decision = assess_results(strategy, folds)
    error = choose_error(folds, predictions, decision["preferred"])
    emit("比较并复核", decision["title"] + "。" + decision["reason"])
    if error:
        emit("定位错分", f"{error['subject']} · {error['block']} · 源试次 {error['source_trial']}，真实标签 {error['label']}。")
    duration = round(perf_counter() - started, 2)
    result = {
        "status": "done", "plan": plan, "folds": folds, "trace": trace,
        "decision": decision, "example": error, "warnings": warnings,
        "test_trials": len(predictions), "elapsed_s": duration,
    }
    if llm:
        result["llm"] = llm
    return result, predictions


def begin_agent(workspace: Workspace, goal: str | None, *, task: str | None = None) -> None:
    workspace.require_idle()
    if workspace.study is None:
        raise ValueError("请先导入 EEG 或载入公开示例。")
    study = workspace.study
    planner = workspace.planner
    if task is not None:
        task = validate_task(task)
        if planner is None:
            raise ValueError("请用 Start-BrainDecode-LLM.cmd 启动大模型模式。")
    initial = None if task is not None else plan_experiment(study, goal)
    workspace.agent_artifact = None
    workspace.agent = {"status": "running", "plan": initial, "trace": [], "folds": [], "epoch": 0}
    if task is not None:
        workspace.agent.update(stage="planning", task=task)

    def publish(**changes):
        with workspace.lock:
            workspace.agent = {**workspace.agent, **changes}

    def worker():
        try:
            plan = initial
            llm = None
            if task is not None:
                llm = planner.choose(study, task)
                if llm["tool"] == ASK_TOOL:
                    publish(status="clarify", llm=llm)
                    return
                plan = plan_experiment(study, llm["goal"])
                plan["tuning_focus"] = FOCUSES[llm["focus"]]
                plan["candidates"] = candidates(plan["preprocessing"], llm["focus"])
                publish(plan=plan, llm=llm, stage="checking")
            result, predictions = execute_experiment(study, plan, publish, llm=llm)
        except ValueError as exc:
            publish(status="blocked", error=str(exc))
            return
        except Exception:
            logging.exception("BrainDecode agent failed")
            publish(status="error", error="运行未完成，请核对输入数据并查看本机日志。")
            return
        if result["status"] == "done":
            with workspace.lock:
                workspace.agent = result
                workspace.agent_artifact = (result, predictions)

    Thread(target=worker, daemon=True, name="brain-decode-agent").start()
