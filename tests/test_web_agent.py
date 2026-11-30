from dataclasses import replace
import unittest

import numpy as np

from bci_tool.web_agent import assess_results, execute_experiment, plan_experiment, verify_fold
from bci_tool.web_planner import RUN_TOOL, Planner, parse_decision
from bci_tool.web_study import MI, Study
from bci_tool.web_tuning import candidates, tuning_splits


def example_study(subjects, blocks):
    n = len(subjects)
    return Study(
        "test", "test", MI, np.zeros((n, len(MI.channels), 1000), dtype=np.float32),
        np.tile([0, 1], n // 2), np.asarray(subjects), np.asarray(blocks), np.arange(n),
    )


def fold_metrics(net, base):
    return {"metrics": [
        {"model": model, "balanced_accuracy": score, "accuracy": score, "macro_f1": score, "inference_ms": 0.5}
        for model, score in (("EEGNet", net), ("CSP + LDA", base))
    ]}


class WebAgentTest(unittest.TestCase):
    def test_groups_determine_strategy_and_split_coverage(self):
        study = example_study(np.repeat(["A", "B", "C"], 6), np.repeat(["R1", "R2"], 9))
        full = plan_experiment(study, "grouped")
        quick = plan_experiment(study, "quick")
        self.assertEqual(full["strategy"], "受试者留出")
        self.assertEqual(full["holdouts"], ["A", "B", "C"])
        self.assertEqual(quick["holdouts"], ["C"])
        self.assertEqual((full["epochs"], quick["epochs"]), (12, 4))
        seen = set()
        for group in full["holdouts"]:
            train, test, audit = verify_fold(study, group)
            self.assertEqual(len(train), 12)
            self.assertEqual(audit["test_groups"], [group])
            self.assertFalse(audit["shared_groups"])
            self.assertTrue(seen.isdisjoint(test))
            seen.update(test.tolist())
        self.assertEqual(len(seen), len(study.labels))
        single = replace(study, subjects=np.full(18, "A"))
        self.assertEqual(plan_experiment(single, "grouped")["strategy"], "记录块留出")

    def test_trial_split_and_inconsistent_outcomes_do_not_recommend_a_model(self):
        convincing = [fold_metrics(.61, .81), fold_metrics(.63, .85), fold_metrics(.55, .72)]
        self.assertEqual(assess_results("受试者留出", convincing)["preferred"], "CSP + LDA")
        self.assertIsNone(assess_results("试次分层留出", convincing)["preferred"])
        self.assertIsNone(assess_results("受试者留出", convincing[:1])["preferred"])
        conflict = [fold_metrics(.80, .62), fold_metrics(.59, .72)]
        self.assertIsNone(assess_results("受试者留出", conflict)["preferred"])

    def test_agent_stops_on_constant_signals_before_calling_training(self):
        study = example_study(np.repeat(["A", "B"], 8), np.full(16, "R1"))
        events = []
        result, rows = execute_experiment(study, plan_experiment(study, "grouped"), lambda **state: events.append(state))
        self.assertEqual(result["status"], "blocked")
        self.assertFalse(rows)
        self.assertEqual(events[-1]["trace"][-1]["action"], "停止验证")

    def test_inner_splits_exclude_outer_subject_and_preserve_independent_groups(self):
        study = example_study(np.repeat(["A", "B", "C"], 8), np.tile(np.repeat(["R1", "R2"], 4), 3))
        outer_train, outer_test, _ = verify_fold(study, "B")
        mode, pairs = tuning_splits(study, outer_train)
        self.assertEqual(mode, "受试者留出")
        self.assertEqual(len(pairs), 2)
        for inner_train, inner_val in pairs:
            train, val = outer_train[inner_train], outer_train[inner_val]
            self.assertFalse(np.intersect1d(train, outer_test).size)
            self.assertFalse(np.intersect1d(val, outer_test).size)
            self.assertTrue(set(study.subjects[train]).isdisjoint(study.subjects[val]))

        one = replace(study, subjects=np.full(len(study.labels), "A"), blocks=np.full(len(study.labels), "R1"))
        method, fallback = tuning_splits(one, outer_train)
        self.assertEqual(method, "试次分层")
        for train, val in fallback:
            self.assertTrue(set(train).isdisjoint(val))
            self.assertEqual(set(one.labels[outer_train[val]]), {0, 1})

    def test_only_valid_tool_arguments_can_dispatch(self):
        plan = {"tool": RUN_TOOL, "goal": "grouped", "focus": "both", "reason": "比较频段与轮数"}
        self.assertEqual(parse_decision(plan), plan)
        self.assertEqual(len(candidates({"low": 8, "high": 30}, plan["focus"])), 4)
        for invalid in ({**plan, "focus": "all"}, {**plan, "extra": "value"}, {**plan, "tool": "arbitrary"}):
            with self.assertRaises(ValueError):
                parse_decision(invalid)
        with self.assertRaises(ValueError):
            Planner("https://example.com:443", "model")
