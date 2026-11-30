"""Fetch public recordings into the caller's experiment directory."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfileobj
from urllib.request import Request, urlopen
from uuid import uuid4


MI_URL = "https://lampx.tugraz.at/~bci/database/001-2014/"
SSVEP_URL = "https://raw.githubusercontent.com/mnakanishi/12JFPM_SSVEP/master/data/"
SUBJECTS = {"mi": tuple(range(1, 10)), "ssvep": tuple(range(1, 11))}


def recording_path(root: Path, paradigm: str, subject: int) -> Path:
    filename = f"A{subject:02d}T.mat" if paradigm == "mi" else f"s{subject}.mat"
    return root / "data" / paradigm / filename


def is_mat_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 128:
        return False
    with path.open("rb") as stream:
        return stream.read(19) == b"MATLAB 5.0 MAT-file"


def download_recording(root: Path, paradigm: str, subject: int) -> str:
    target = recording_path(root, paradigm, subject)
    if is_mat_file(target):
        return f"Cached {target.name} ({target.stat().st_size:,} bytes)"

    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f"{target.name}.{uuid4().hex}.part")
    url = (MI_URL if paradigm == "mi" else SSVEP_URL) + target.name
    try:
        request = Request(url, headers={"User-Agent": "bci-course-tool/1.0"})
        with urlopen(request, timeout=90) as response, temp.open("wb") as stream:
            expected_size = response.headers.get("Content-Length")
            copyfileobj(response, stream, length=1024 * 1024)
        if expected_size and temp.stat().st_size != int(expected_size):
            raise IOError(f"Incomplete download for {url}")
        if not is_mat_file(temp):
            raise IOError(f"Expected MATLAB v5 data from {url}")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return f"Downloaded {target.name} ({target.stat().st_size:,} bytes)"


def fetch(root: Path, paradigm: str, subjects: tuple[int, ...]) -> None:
    with ThreadPoolExecutor(max_workers=min(4, len(subjects))) as pool:
        futures = [pool.submit(download_recording, root, paradigm, sid) for sid in subjects]
        for future in futures:
            print(future.result(), flush=True)
