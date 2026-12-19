import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict
    raw_arguments: str = "{}"
    error: str | None = None

    def to_openai(self) -> dict:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments),
            },
        }


@dataclass
class Decision:
    kind: str
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass
class ToolExecution:
    tool_call_id: str
    name: str
    arguments: dict
    ok: bool
    output: str
    error: str | None = None
    duration_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "arguments": self.arguments,
            "ok": self.ok,
            "output": self.output,
            "error": self.error,
            "duration_ms": self.duration_ms,
        }


@dataclass
class RunResult:
    status: str
    question: str
    answer: str | None
    llm_output: dict | None
    model: str
    steps: int
    max_steps: int
    tool_executions: list[ToolExecution] = field(default_factory=list)
    error: str | None = None
    duration_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "question": self.question,
            "answer": self.answer,
            "llm_output": self.llm_output,
            "model": self.model,
            "steps": self.steps,
            "max_steps": self.max_steps,
            "tool_executions": [item.to_dict() for item in self.tool_executions],
            "error": self.error,
            "duration_ms": self.duration_ms,
        }
