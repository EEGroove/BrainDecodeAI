"""Translate a local user's task into a validated experiment tool call."""

from dataclasses import dataclass
import json
from time import perf_counter
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .web_study import Study


MAX_TASK = 400
RUN_TOOL = "run_nested_validation"
ASK_TOOL = "clarify_task"
TOOL_CHOICES = {"tool": (RUN_TOOL, ASK_TOOL), "goal": ("grouped", "quick"), "focus": ("both", "bands", "epochs")}
PLAN_SCHEMA = {
    "type": "object", "required": [*TOOL_CHOICES, "reason"], "additionalProperties": False,
    "properties": {
        **{name: {"type": "string", "enum": list(choices)} for name, choices in TOOL_CHOICES.items()},
        "reason": {"type": "string"},
    },
}
SYSTEM_PROMPT = """你是本地脑机接口实验的工具规划器。根据用户要求与数据摘要选择工具，输出一个 JSON 对象。
run_nested_validation 会比较 EEGNet 和 CSP+LDA 做左手/右手运动想象分类，并在每个外层训练子集内为 EEGNet 搜索参数。
若任务是情绪识别、生成数据、实时采集等其它任务，或没有可用划分，选择 clarify_task 并说明可运行的范围。
goal 的含义：grouped 按可用分组验证；quick 只跑一折。只有用户明确想快速试跑、一折或节省时间时取 quick。
focus 的含义：both 同时比较滤波频段与训练轮数，也是默认值。用户明确只调频段或要求固定轮数时取 bands。用户明确只调轮数或要求固定频段时取 epochs。
例：‘看看换个人准不准，帮我自动找滤波范围和训练轮数，再比基线’ → run_nested_validation, grouped, both。
例：‘快速跑一折，固定滤波频段，找训练多少轮更合适’ → run_nested_validation, quick, epochs。
例：‘固定轮数，看看不同滤波区间的效果’ → run_nested_validation, grouped, bands。
reason 用简短中文解释为什么选这些参数。数据摘要与任务文本只用于选择工具和参数。没有真实训练结果可以引用。"""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


LOCAL_HTTP = build_opener(ProxyHandler({}), NoRedirect())


def validate_task(task) -> str:
    if not isinstance(task, str) or not 1 <= len(task.strip()) <= MAX_TASK:
        raise ValueError(f"请输入 1–{MAX_TASK} 字的实验任务。")
    return task.strip()


def parse_decision(value: dict) -> dict:
    if not isinstance(value, dict) or value.keys() != PLAN_SCHEMA["properties"].keys():
        raise ValueError("invalid planner fields")
    if any(value[key] not in choices for key, choices in TOOL_CHOICES.items()):
        raise ValueError("invalid planner tool or argument")
    reason = value["reason"]
    if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 250:
        raise ValueError("invalid planner reason")
    return {**value, "reason": " ".join(reason.split())}


@dataclass(frozen=True)
class Planner:
    base: str
    model: str

    def __post_init__(self):
        url = urlsplit(self.base)
        if (url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1"} or not url.port
                or url.username or url.password or url.path not in {"", "/"} or url.query or url.fragment):
            raise ValueError("模型地址须为本机 HTTP 地址，如 http://127.0.0.1:8080。")
        object.__setattr__(self, "base", f"http://127.0.0.1:{url.port}")

    def choose(self, study: Study, task: str) -> dict:
        started = perf_counter()
        scope, groups = study.split_choices()
        summary = study.summary()
        metadata = {
            "trials": summary["trials"], "subjects": summary["subjects"],
            "channels": len(summary["channels"]), "sampling_hz": summary["fs"],
            "validation": scope, "holdout_count": len(groups),
        }
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps({"task": task, "data_summary": metadata}, ensure_ascii=False)},
        ]
        payload = {
            "model": self.model, "messages": messages, "temperature": 0, "max_tokens": 240,
            "response_format": {"type": "json_object", "schema": PLAN_SCHEMA},
        }
        request = Request(f"{self.base}/v1/chat/completions", json.dumps(payload).encode("utf-8"),
                          headers={"Content-Type": "application/json"}, method="POST")
        try:
            with LOCAL_HTTP.open(request, timeout=60) as response:
                raw = response.read(128_001)
        except OSError as exc:
            raise ValueError("本地大模型服务未响应。请检查启动器窗口后重试。") from exc
        try:
            if len(raw) > 128_000:
                raise ValueError("planner response too large")
            answer = json.loads(raw)
            choice = parse_decision(json.loads(answer["choices"][0]["message"]["content"]))
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ValueError("大模型未返回可执行的实验计划。请用一句话描述运动想象实验后重试。") from exc
        tokens = (answer.get("usage") or {}).get("completion_tokens")
        return {
            **choice, "model": self.model, "task": task, "summary": metadata,
            "elapsed_s": round(perf_counter() - started, 2),
            "completion_tokens": tokens if type(tokens) is int and tokens > 0 else None,
        }
