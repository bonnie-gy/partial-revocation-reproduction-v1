"""OpenAI 兼容模型适配器（本地网关），带 token 计量。

设计约束（花钱必须可审计）：
- 每次调用返回 usage（prompt/completion tokens）与耗时，写入运行记录；
- 密钥只从环境或 $DSH_HOME/.env 读取，绝不写入日志、trace、运行记录；
- 调用方必须显式给出 max_tokens，禁止无限生成。
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

BASE_URL = os.environ.get("EXP_LLM_BASE_URL", "http://127.0.0.1:3425/v1")
DEFAULT_MODEL = os.environ.get("EXP_LLM_MODEL", "aog/gpt-6.2-sol")
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) DSH-ExpKit/1.0"


class LLMError(RuntimeError):
    pass


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0

    def add(self, other: "Usage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.latency_ms += other.latency_ms

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def _api_key() -> str:
    key = os.environ.get("MAGPIE_GATEWAY_KEY")
    if key:
        return key
    env_path = Path(os.environ.get("DSH_HOME", Path.home() / ".dsh")) / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "MAGPIE_GATEWAY_KEY":
                return v.strip().strip('"').strip("'")
    raise LLMError("未找到 MAGPIE_GATEWAY_KEY")


def chat(messages: list[dict], *, model: str = DEFAULT_MODEL, max_tokens: int = 256,
         temperature: float = 0.0, timeout: int = 90) -> tuple[str, Usage]:
    if max_tokens <= 0 or max_tokens > 512:
        raise ValueError("max_tokens 必须在 1..512 之间，防止意外长生成")
    payload = json.dumps({
        "model": model, "messages": messages, "max_tokens": max_tokens,
        "temperature": temperature,
    }).encode("utf-8")
    headers = {
        "User-Agent": USER_AGENT,
        "Content-Type": "application/json",
        "Authorization": f"Bearer {_api_key()}",
    }
    req = urllib.request.Request(f"{BASE_URL}/chat/completions", data=payload,
                                 method="POST", headers=headers)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise LLMError(f"HTTP {e.code}: {e.read()[:200]!r}") from e
    except Exception as e:  # noqa: BLE001
        raise LLMError(str(e)) from e
    latency = int((time.perf_counter() - t0) * 1000)
    u = data.get("usage") or {}
    usage = Usage(int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)), latency)
    content = data["choices"][0]["message"].get("content")
    if content is None:
        raise LLMError("empty completion (route returned null content)")
    return content, usage


def propose(messages: list[dict], *, model: str = DEFAULT_MODEL,
            max_tokens: int = 128) -> tuple[dict, Usage]:
    """要求模型输出 {"action": "<key>|stop", "reason": "..."} 的严格 JSON。"""
    raw, usage = chat(messages, model=model, max_tokens=max_tokens, temperature=0.0)
    text = raw.strip()
    if text.startswith("```"):
        parts = text.split("```")
        text = parts[1] if len(parts) > 1 else text
        if text.startswith("json"):
            text = text[4:]
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise LLMError(f"无法解析模型输出: {raw[:160]!r}")
        obj = json.loads(text[start:end + 1])
    if "action" not in obj:
        raise LLMError(f"缺少 action 字段: {obj!r}")
    return obj, usage
