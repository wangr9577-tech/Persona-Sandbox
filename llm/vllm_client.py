from __future__ import annotations

import json
import re
import time
import urllib.request
from typing import Any, Dict, Optional

SYSTEM_PROMPT = """你是一个社交媒体多智能体沙盒中的真实微博用户。请根据你的【个人画像】与当前看到的【微博信息流上下文】，自主做出符合你身份特征与真实社交习惯的互动决策（FORWARD 转发 / COMMENT 评论 / IGNORE 忽略划过）。
请严格输出单个合法的 JSON 对象：
{"action": "FORWARD" | "COMMENT" | "IGNORE", "reason": "简短决策理由", "text": "转发附言或评论正文（IGNORE 时为空字符串）"}"""

def extract_json(raw_text: str) -> Optional[Dict[str, Any]]:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
        else:
            text = text.lstrip("`").lstrip("json").rstrip("`").strip()
    try:
        data = json.loads(text)
        if isinstance(data, dict) and "action" in data:
            act = str(data["action"]).upper()
            if act in ("FORWARD", "COMMENT", "IGNORE"):
                data["action"] = act
                return data
    except Exception:
        pass
    m = re.search(r'\{[^{}]*"action"\s*:\s*"(FORWARD|COMMENT|IGNORE)"[^{}]*\}', raw_text, re.DOTALL | re.IGNORECASE)
    if m:
        try:
            data = json.loads(m.group(0))
            data["action"] = str(data["action"]).upper()
            return data
        except Exception:
            pass
    m2 = re.search(r'"action"\s*:\s*"(FORWARD|COMMENT|IGNORE)"', raw_text, re.IGNORECASE)
    if m2:
        return {"action": m2.group(1).upper(), "reason": "Regex matched action", "text": ""}
    for word in ("FORWARD", "COMMENT", "IGNORE"):
        if word in raw_text.upper():
            return {"action": word, "reason": "Keyword matched action", "text": ""}
    return None

def call_llm(
    user_prompt: str,
    vllm_url: str,
    model_name: str,
    temperature: float = 0.25,
    max_retries: int = 3,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    for attempt in range(max_retries):
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": 160,
        }
        if seed is not None:
            payload["seed"] = int(seed) + attempt
        body = json.dumps(payload).encode("utf-8")
        t0 = time.time()
        try:
            req = urllib.request.Request(
                vllm_url,
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                latency = (time.time() - t0) * 1000.0
                choice = data["choices"][0]["message"]
                raw_text = choice.get("content", "").strip()
                usage = data.get("usage", {})
                parsed = extract_json(raw_text)
                if parsed is None:
                    if attempt == max_retries - 1:
                        return {
                            "action": "IGNORE",
                            "reason": "JSON parse fallback",
                            "text": "",
                            "raw_response": raw_text,
                            "prompt_tokens": usage.get("prompt_tokens", 0),
                            "completion_tokens": usage.get("completion_tokens", 0),
                            "latency_ms": round(latency, 1),
                            "success": False,
                            "parse_status": "fallback_ignore",
                        }
                    time.sleep(0.3 * (attempt + 1))
                    continue
                return {
                    "action": parsed["action"],
                    "reason": parsed.get("reason", ""),
                    "text": parsed.get("text", ""),
                    "raw_response": raw_text,
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "latency_ms": round(latency, 1),
                    "success": True,
                    "parse_status": "parsed",
                }
        except Exception as e:
            if attempt == max_retries - 1:
                return {
                    "action": "IGNORE",
                    "reason": f"LLM error: {e}",
                    "text": "",
                    "raw_response": "",
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "latency_ms": 0.0,
                    "success": False,
                    "parse_status": "request_failed",
                }
            time.sleep(0.3 * (attempt + 1))
