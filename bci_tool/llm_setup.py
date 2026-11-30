"""Install and run the pinned local Windows CPU language model."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import platform
import shutil
from socket import socket
import subprocess
from tempfile import NamedTemporaryFile
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener, urlopen
from zipfile import ZipFile


MODEL = "Qwen3-4B-Instruct-2507-Q4_K_M"
MODEL_REV = "76dc22206b646ece7c569161a42fdd4ae1bdbfcc"
MODEL_FILE = f"{MODEL}.gguf"
MODEL_SHA = "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"
MODEL_BYTES = 2_497_281_120
ENGINE = "b10896"
ENGINE_FILE = f"llama-{ENGINE}-bin-win-cpu-x64.zip"
ENGINE_SHA = "76ea475e53aba41dd280f84f759706bf2d8822700220edc1d0c6ae145ecf0daf"
LOOPBACK = build_opener(ProxyHandler({}))


def non_system_path(path: Path) -> Path:
    resolved = path.resolve()
    if os.name == "nt" and resolved.drive.lower() == "c:":
        raise ValueError("请选择 D: 或其他非 C 盘位置保存推理运行时和模型。")
    return resolved


def download_model(url: str, path: Path, size: int):
    chunk = 64 * 1024 * 1024

    def fetch_range(start: int):
        end = min(size, start + chunk) - 1
        for attempt in range(4):
            request = Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "BrainDecodeAI-local-setup/1.0"})
            try:
                with urlopen(request, timeout=45) as response, path.open("r+b") as target:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise OSError("模型服务器返回的字节范围有误。")
                    target.seek(start)
                    while start <= end:
                        data = response.read(min(1024 * 1024, end - start + 1))
                        if not data:
                            raise OSError("模型文件下载中途断开。")
                        target.write(data)
                        start += len(data)
                    return
            except (OSError, HTTPException):
                if attempt == 3:
                    raise
                sleep(0.5)

    with path.open("r+b") as target:
        target.truncate(size)
    with ThreadPoolExecutor(4) as pool:
        for index, _ in enumerate(pool.map(fetch_range, range(0, size, chunk)), 1):
            done = min(index * chunk, size)
            if index % 4 == 0 or done == size:
                print(f"Model download: {done / 1e9:.2f} / {size / 1e9:.2f} GB", flush=True)


def fetch_asset(url: str, path: Path, digest: str, *, size: int | None = None) -> Path:
    path = non_system_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("rb") as saved:
            if hashlib.file_digest(saved, "sha256").hexdigest() == digest:
                return path
    print(f"Downloading {path.name} to {path.parent}", flush=True)
    request = Request(url, headers={"User-Agent": "BrainDecodeAI-local-setup/1.0"})
    temporary = NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False)
    partial = Path(temporary.name)
    try:
        with temporary:
            if size is None:
                with urlopen(request, timeout=45) as response:
                    shutil.copyfileobj(response, temporary, length=1024 * 1024)
        if size is not None:
            download_model(url, partial, size)
        with partial.open("rb") as downloaded:
            if hashlib.file_digest(downloaded, "sha256").hexdigest() != digest:
                raise ValueError(f"下载校验失败（读到 {partial.stat().st_size} 字节），请重新运行。文件为 {path.name}。")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def install(root: Path) -> tuple[Path, Path]:
    if os.name != "nt" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise ValueError("自动安装适用于 Windows x64。也可手动配置本机 llama.cpp 服务。")
    root = non_system_path(root)
    local = non_system_path(root / "llm")
    models = non_system_path(Path(root.anchor) / "ModelCache" / "huggingface" / "gguf")
    engine_url = f"https://github.com/ggml-org/llama.cpp/releases/download/{ENGINE}/{ENGINE_FILE}"
    model_url = f"https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/{MODEL_REV}/{MODEL_FILE}?download=true"
    with ThreadPoolExecutor(2) as pool:
        archive_job = pool.submit(fetch_asset, engine_url, local / ENGINE_FILE, ENGINE_SHA)
        model_job = pool.submit(fetch_asset, model_url, models / MODEL_FILE, MODEL_SHA, size=MODEL_BYTES)
        archive = archive_job.result()
        model = model_job.result()
    bin_path = non_system_path(local / ENGINE)
    server = bin_path / "llama-server.exe"
    ready_marker = bin_path / ".verified"
    if not server.is_file() or not ready_marker.is_file():
        with ZipFile(archive) as bundle:
            bundle.extractall(bin_path)
        if not server.is_file():
            raise FileNotFoundError(f"未在 {bin_path} 找到 llama-server.exe。")
        ready_marker.write_text(ENGINE_SHA, encoding="ascii")
    return server, model


def start_local(root: Path) -> tuple[subprocess.Popen, str]:
    executable, model = install(root)
    with socket() as port:
        port.bind(("127.0.0.1", 0))
        address = port.getsockname()[1]
    base = f"http://127.0.0.1:{address}"
    log_path = non_system_path(root / "llm" / "llama-server.log")
    with log_path.open("wb") as log:
        process = subprocess.Popen([
            str(executable), "-m", str(model), "--alias", MODEL,
            "--host", "127.0.0.1", "--port", str(address), "-c", "2048", "-t", "4",
            "--parallel", "1", "-ngl", "0", "--no-webui",
        ], cwd=executable.parent, stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW)
    deadline = monotonic() + 45
    try:
        while monotonic() < deadline and process.poll() is None:
            try:
                with LOOPBACK.open(f"{base}/health", timeout=1) as response:
                    if json.load(response).get("status") == "ok":
                        return process, base
            except (OSError, URLError):
                sleep(0.25)
        raise RuntimeError(f"本地语言模型未能启动。日志位于 {log_path}。")
    except BaseException:
        stop_local(process)
        raise


def stop_local(process: subprocess.Popen):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    options = parser.parse_args()
    for path in install(options.root):
        print(path)


if __name__ == "__main__":
    main()
