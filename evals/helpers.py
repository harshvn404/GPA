import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from gpa.provider import LLMProvider


@dataclass
class Case:
    id: str
    question: str
    max_steps: int = 6
    setup: Callable[[Path], None] = field(default=lambda _: None)
    check: Callable[[dict, Path], list[str]] = field(default=lambda _result, _ws: [])
    judge_rubric: str | None = None


def ensure(condition: bool, message: str, failures: list[str]) -> None:
    if not condition:
        failures.append(message)


def has_tool(result: dict, name: str) -> bool:
    return any(
        item.get("name") == name and item.get("ok")
        for item in result.get("tool_executions", [])
    )


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def llm_judge(provider: LLMProvider, *, question: str, answer: str, rubric: str) -> dict:
    prompt = (
        "You are a strict evaluator. Score the answer quality.\n"
        "Return ONLY JSON with keys: pass (boolean), score (integer 1-5), reason (string).\n"
        "Pass only if the answer clearly satisfies the rubric.\n\n"
        f"Question:\n{question}\n\n"
        f"Answer:\n{answer}\n\n"
        f"Rubric:\n{rubric}\n"
    )
    decision = provider.chat(
        [
            {"role": "system", "content": "Return strict JSON only."},
            {"role": "user", "content": prompt},
        ],
        tools=None,
        timeout=30,
    )
    content = (decision.content or "").strip()
    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        return {"pass": False, "score": 0, "reason": f"judge returned invalid JSON: {exc.msg}"}
    if not isinstance(data, dict):
        return {"pass": False, "score": 0, "reason": "judge returned non-object JSON"}
    passed = data.get("pass")
    score = data.get("score")
    reason = data.get("reason")
    if not isinstance(passed, bool) or not isinstance(score, int) or not isinstance(reason, str):
        return {"pass": False, "score": 0, "reason": "judge JSON missing required fields"}
    return {"pass": passed, "score": score, "reason": reason}
