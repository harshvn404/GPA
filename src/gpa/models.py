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

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "arguments": self.arguments,
            "raw_arguments": self.raw_arguments,
            "error": self.error,
        }


@dataclass
class Decision:
    kind: str
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "content": self.content,
            "tool_calls": [call.to_dict() for call in self.tool_calls],
        }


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
class WorkflowEvent:
    step: int
    type: str
    decision: dict | None = None
    tool_executions: list[ToolExecution] = field(default_factory=list)
    validation_errors: list[str] = field(default_factory=list)
    feedback: str | None = None
    error: str | None = None
    meta: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "type": self.type,
            "decision": self.decision,
            "tool_executions": [item.to_dict() for item in self.tool_executions],
            "validation_errors": list(self.validation_errors),
            "feedback": self.feedback,
            "error": self.error,
            "meta": self.meta,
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
    workflow: list[WorkflowEvent] = field(default_factory=list)
    error: str | None = None
    duration_ms: int = 0
    log_path: str | None = None
    context: dict[str, Any] | None = None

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
            "workflow": [item.to_dict() for item in self.workflow],
            "error": self.error,
            "duration_ms": self.duration_ms,
            "log_path": self.log_path,
            "context": self.context,
        }
