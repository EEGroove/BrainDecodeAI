"""Start the local, loopback-only BrainDecode AI workbench."""

import argparse
from contextlib import ExitStack
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
import webbrowser
from zipfile import BadZipFile

import numpy as np
from scipy.io.matlab import MatReadError
import torch

from .download import is_mat_file, recording_path
from .llm_setup import MODEL, start_local, stop_local
from .models import probabilities
from .web_agent import begin_agent
from .web_planner import Planner, validate_task
from .web_report import agent_export_zip, agent_report_html, csv_bytes, export_zip, report_html
from .web_study import LABELS, MAX_UPLOAD, SAMPLE_SUBJECTS, Workspace, prepare, sample_study, uploaded_study


ASSETS = Path(__file__).with_name("web_assets")
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/assets/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/assets/style.css": ("style.css", "text/css; charset=utf-8"),
    "/favicon.svg": ("icon.svg", "image/svg+xml"),
}


def chart_points(row: np.ndarray, fs: int, offset: float = 0) -> list:
    indices = np.linspace(0, len(row) - 1, min(1200, len(row)), dtype=int)
    return [[round(offset + int(i) / fs, 5), float(row[i])] for i in indices]


class Handler(BaseHTTPRequestHandler):
    def send(self, status: int, body: bytes, kind: str, *, filename: str | None = None):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        styles = "'self' 'unsafe-inline'" if urlsplit(self.path).path in ("/api/report", "/api/agent/report") else "'self'"
        self.send_header(
            "Content-Security-Policy",
            f"default-src 'self'; style-src {styles}; img-src 'self' data: blob:; "
            "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
        )
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def json(self, value, status=HTTPStatus.OK):
        self.send(status, json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                  "application/json; charset=utf-8")

    def verified_host(self, write: bool = False) -> bool:
        port = self.server.server_port
        host = self.headers.get("Host")
        valid = host in {f"127.0.0.1:{port}", f"localhost:{port}"}
        if valid and (not write or self.headers.get("Origin") == f"http://{host}"):
            return True
        self.json({"error": "请在 BrainDecode AI 的本地网页中操作。"}, HTTPStatus.FORBIDDEN)
        return False

    def body(self, maximum: int, content_type: str) -> bytes:
        if self.headers.get_content_type() != content_type:
            raise ValueError("请求格式有误。")
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= maximum:
            raise ValueError(f"请求为空或超过 {maximum // 1024 // 1024 or 1} MB。")
        content = self.rfile.read(size)
        if len(content) != size:
            raise ValueError("文件未完整读取，请重新导入。")
        return content

    def do_GET(self):
        if not self.verified_host():
            return
        url = urlsplit(self.path)
        if url.path in STATIC:
            filename, kind = STATIC[url.path]
            self.send(HTTPStatus.OK, (ASSETS / filename).read_bytes(), kind)
            return
        state = self.server.workspace
        try:
            with state.lock:
                if url.path == "/api/state":
                    self.json(state.snapshot())
                    return
                if url.path == "/api/signal":
                    trial, channel = (int(parse_qs(url.query).get(key, ["0"])[0]) for key in ("trial", "channel"))
                    data = state.study
                    if not data or not 0 <= trial < len(data.labels) or not 0 <= channel < len(data.paradigm.channels):
                        raise ValueError("该通道或试次不存在。")
                    fs = data.paradigm.fs
                    self.json({
                        "trial": trial, "channel": data.paradigm.channels[channel],
                        "label": LABELS[data.labels[trial]], "subject": str(data.subjects[trial]),
                        "raw": chart_points(data.eeg[trial, channel], fs),
                        "filtered": chart_points(state.prepared.eeg[trial, channel], fs, state.prepared.start)
                        if state.prepared else [],
                        "standardized": bool(state.prepared and state.prepared.standardize),
                    })
                    return
                artifact = state.run
                agent_artifact = state.agent_artifact
            if url.path in ("/api/agent/report", "/api/agent/export"):
                if not agent_artifact:
                    raise ValueError("请先完成一次智能体实验。")
                result, trials = agent_artifact
                if url.path == "/api/agent/report":
                    self.send(HTTPStatus.OK, agent_report_html(result), "text/html; charset=utf-8")
                else:
                    self.send(
                        HTTPStatus.OK, agent_export_zip(result, trials),
                        "application/zip", filename="BrainDecodeAI-agent-evidence.zip",
                    )
                return
            if url.path in ("/api/report", "/api/export", "/api/predictions.csv"):
                if not artifact:
                    raise ValueError("请先完成一次训练，再查看或导出结果。")
                run, predictions = artifact.report, artifact.predictions
                if url.path == "/api/report":
                    self.send(HTTPStatus.OK, report_html(run), "text/html; charset=utf-8")
                elif url.path == "/api/export":
                    self.send(HTTPStatus.OK, export_zip(run, predictions), "application/zip", filename="BrainDecodeAI-run.zip")
                else:
                    self.send(HTTPStatus.OK, csv_bytes(predictions), "text/csv; charset=utf-8", filename="predictions.csv")
                return
        except (ValueError, IndexError) as error:
            self.json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            return
        self.json({"error": "页面不存在。"}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if not self.verified_host(write=True):
            return
        state = self.server.workspace
        endpoint = urlsplit(self.path).path
        try:
            if endpoint == "/api/upload":
                content = self.body(MAX_UPLOAD, "application/octet-stream")
                name = unquote(self.headers.get("X-Filename", "")).replace("\\", "/").split("/")[-1]
                if not name or len(name) > 180 or any(ord(char) < 32 for char in name):
                    raise ValueError("请输入有效的文件名。")
                with state.lock:
                    state.require_idle()
                    state.set_study(uploaded_study(content, name))
                    self.json(state.snapshot())
                return
            actions = {"/api/sample", "/api/prepare", "/api/train", "/api/predict", "/api/agent/run"}
            if endpoint not in actions:
                self.json({"error": "该操作不存在。"}, HTTPStatus.NOT_FOUND)
                return
            body = json.loads(self.body(8192, "application/json"))
            if not isinstance(body, dict):
                raise ValueError("请输入有效的设置。")
            with state.lock:
                state.require_idle()
                if endpoint == "/api/sample":
                    state.set_study(sample_study(state.root, download=True))
                elif endpoint == "/api/prepare":
                    if not state.study:
                        raise ValueError("请先导入数据。")
                    state.prepared = prepare(state.study, body)
                    state.run = None
                    state.job = {"status": "idle", "epoch": 0, "epochs": 0, "loss": []}
                elif endpoint == "/api/train":
                    state.begin(body["epochs"], body["holdout"])
                elif endpoint == "/api/agent/run":
                    if body.keys() == {"task"}:
                        begin_agent(state, None, task=validate_task(body["task"]))
                    elif body.keys() == {"goal"}:
                        begin_agent(state, body["goal"])
                    else:
                        raise ValueError("请输入实验任务，或选择预设实验目标。")
                else:
                    index = body["trial"]
                    model = body.get("model", "EEGNet")
                    run = state.run
                    if not run or type(index) is not int or index not in run.test_indices:
                        raise ValueError("请在已经留出的测试试次中选择一条。")
                    values = state.prepared.eeg[index:index + 1]
                    if model == "EEGNet":
                        scores = probabilities(run.net, run.scale, values)[0]
                    elif model == "CSP + LDA":
                        scores = run.baseline.predict_proba(values)[0]
                    else:
                        raise ValueError("请选择有效的分类模型。")
                    self.json({
                        "trial": index, "prediction": LABELS[int(np.argmax(scores))],
                        "truth": LABELS[state.study.labels[index]], "scores": scores.tolist(), "model": model,
                    })
                    return
                self.json(state.snapshot())
        except KeyError as error:
            self.json({"error": f"文件或请求缺少字段 {error.args[0]}，请检查导入格式。"}, HTTPStatus.BAD_REQUEST)
        except (ValueError, TypeError, OverflowError, IndexError, BadZipFile, MatReadError, EOFError,
                NotImplementedError) as error:
            self.json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
        except OSError:
            self.json({"error": "读取数据失败。请检查文件格式、缓存目录和网络连接。"}, HTTPStatus.BAD_REQUEST)

    def log_message(self, fmt, *args):
        if self.path == "/" or self.command == "POST":
            super().log_message(fmt, *args)


def main():
    parser = argparse.ArgumentParser(description="BrainDecode AI local EEG workbench")
    parser.add_argument("--root", type=Path, required=True, help="Explicit directory for public EEG data cache.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the browser after binding the local port.")
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--local-llm", action="store_true", help="Install and launch the pinned local Windows model.")
    models.add_argument("--llm-url", help="Existing local llama.cpp endpoint, e.g. http://127.0.0.1:8080.")
    parser.add_argument("--llm-model", default=MODEL, help="Model ID for an existing llama.cpp service.")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    with ExitStack() as stack:
        model_url = args.llm_url
        model_id = args.llm_model
        if args.local_llm:
            try:
                process, model_url = start_local(root)
            except (OSError, RuntimeError, ValueError) as exc:
                parser.exit(1, f"BrainDecode AI: {exc}\n")
            stack.callback(stop_local, process)
            model_id = MODEL
        planner = Planner(model_url, model_id) if model_url else None
        workspace = Workspace(root, planner)
        if all(is_mat_file(recording_path(root, "mi", sid)) for sid in SAMPLE_SUBJECTS):
            workspace.set_study(sample_study(root, download=False))
        torch.set_num_threads(2)
        with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            server.workspace = workspace
            url = f"http://127.0.0.1:{server.server_port}/"
            print(f"BrainDecode AI: {url}", flush=True)
            print(f"Public EEG cache: {root}", flush=True)
            if planner:
                print(f"Local language model: {model_id}", flush=True)
            if args.open:
                webbrowser.open(url)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
