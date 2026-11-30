"""Command-line entry points for public-data experiments and individual predictions."""

import argparse
import json
from pathlib import Path
import re
import sys

from . import __version__
from .download import SUBJECTS, fetch


def run_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value):
        raise argparse.ArgumentTypeError("Use 1–64 ASCII letters, digits, underscores or hyphens.")
    return value


def subject_list(paradigm: str, raw: list[int] | None) -> tuple[int, ...]:
    all_subjects = SUBJECTS[paradigm]
    if raw is None:
        return all_subjects
    if len(set(raw)) != len(raw) or any(subject not in all_subjects for subject in raw):
        raise ValueError(f"{paradigm} expects distinct subject IDs from {all_subjects[0]} to {all_subjects[-1]}.")
    return tuple(sorted(raw))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline EEG decoding for MI and SSVEP.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    summaries = {
        "fetch": "Download public source recordings.",
        "evaluate": "Train and evaluate with held-out subjects.",
        "export-trial": "Export an actual source trial to a local NPZ file.",
        "demo": "Fetch a small data subset, train one fold, and predict a real test trial.",
    }
    for name, summary in summaries.items():
        command = commands.add_parser(name, help=summary)
        command.add_argument("--root", type=Path, required=True, help="Explicit data and experiment directory.")
        command.add_argument("--paradigm", choices=SUBJECTS, required=True)
        if name in {"fetch", "evaluate"}:
            command.add_argument("--subjects", nargs="+", type=int, help="Participant IDs. Default: all.")
        if name in {"evaluate", "demo"}:
            command.add_argument("--run-name", required=True, type=run_name, help="A new run directory name.")
            command.add_argument("--epochs", type=int, default=12 if name == "evaluate" else 2)
            command.add_argument("--seed", type=int, default=20261120)
        if name == "evaluate":
            command.add_argument("--holdout", type=int, help="Run one specified test subject instead of all folds.")
            command.add_argument("--save-model", action="store_true", help="Save checkpoint(s) inside the run.")
        if name == "export-trial":
            command.add_argument("--subject", type=int, required=True)
            command.add_argument("--index", type=int, default=0, help="Zero-based index within subject.")
    command = commands.add_parser("predict", help="Predict EEG label(s) from an NPZ and saved EEGNet model.")
    command.add_argument("--model", type=Path, required=True)
    command.add_argument("--input", type=Path, required=True)
    return parser


def predict(model: Path, data: Path) -> None:
    import torch

    from .models import predict_npz

    torch.set_num_threads(2)
    paradigm, scores = predict_npz(model, data)
    for index, row in enumerate(scores):
        winner = int(row.argmax())
        result = {
            "trial": index, "paradigm": paradigm.name,
            "prediction": paradigm.labels[winner], "softmax": round(float(row[winner]), 6),
        }
        print(json.dumps(result), flush=True)


def execute(args: argparse.Namespace) -> None:
    if args.command == "predict":
        predict(args.model, args.input)
        return
    root = args.root.expanduser().resolve()
    if args.command == "fetch":
        fetch(root, args.paradigm, subject_list(args.paradigm, args.subjects))
        return

    from .data import PARADIGMS, export_trial

    paradigm = PARADIGMS[args.paradigm]
    if args.command == "export-trial":
        subject_list(paradigm.name, [args.subject])
        path, label = export_trial(root, paradigm, args.subject, args.index)
        print(f"Real trial | subject S{args.subject:02d} | source label {label}\nInput: {path}", flush=True)
        return

    from .evaluation import run

    if not 0 <= args.seed < 2**32 - 10:
        raise ValueError("Seed must be between 0 and 4294967285.")
    if args.command == "evaluate":
        subjects = subject_list(paradigm.name, args.subjects)
        holdouts = subjects if args.holdout is None else (args.holdout,)
        run(root, paradigm, subjects, holdouts, args.run_name, args.epochs, args.seed, args.save_model)
        return

    subjects = (1, 2, 3)
    subject = subjects[-1]
    fetch(root, paradigm.name, subjects)
    output = run(root, paradigm, subjects, (subject,), args.run_name, args.epochs, args.seed, True)
    data, truth = export_trial(root, paradigm, subject, 0)
    print(f"Real trial | subject S{subject:02d} | source label {truth}\nInput: {data}", flush=True)
    predict(output / f"eegnet_s{subject:02d}.pt", data)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        execute(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"bci-tool: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
