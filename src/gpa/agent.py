import time

from gpa.models import Decision, ToolCall
from gpa.provider import LLMProvider
from gpa.tools.base import ToolRegistry

SYSTEM_PROMPT = (
    "You are a helpful CLI assistant. You have file tools for reading the workspace. "
    "Use a tool whenever the answer depends on files or directories. "
    "Wait for tool results before answering. "
    "Return a concise final answer in plain text."
)


class Agent:
    def __init__(
        self,
        provider: LLMProvider,
        tools: ToolRegistry,
        max_steps: int = 6,
        max_tool_calls_per_turn: int = 5,
        timeout: float = 60.0,
    ):
        self.provider = provider
        self.tools = tools
        self.max_steps = max_steps
        self.max_tool_calls_per_turn = max_tool_calls_per_turn
        self.timeout = timeout

    def run(self, question: str) -> str:
        deadline = time.monotonic() + self.timeout
        messages = self._initial_messages(question)
        for _ in range(self.max_steps):
            if time.monotonic() > deadline:
                raise TimeoutError("agent exceeded time limit")
            decision = self.provider.chat(messages, self.tools.schemas())
            if decision.kind == "final" or not decision.tool_calls:
                return self._final_text(decision)
            results = self._execute_tool_calls(decision.tool_calls)
            self._append_tool_round(messages, decision, results)
        raise RuntimeError("agent exceeded step limit")

    def _initial_messages(self, question: str) -> list[dict]:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

    def _execute_tool_calls(self, calls: list[ToolCall]) -> list[tuple[ToolCall, str]]:
        results = []
        for index, call in enumerate(calls):
            if index >= self.max_tool_calls_per_turn:
                error = f"error: too many tool calls (max {self.max_tool_calls_per_turn})"
                results.append((call, error))
                continue
            results.append((call, self._execute_one_tool_call(call)))
        return results

    def _execute_one_tool_call(self, call: ToolCall) -> str:
        if call.error:
            return f"error: {call.error}"
        try:
            return self.tools.execute(call.name, call.arguments)
        except Exception as exc:
            return f"error: {exc}"

    def _append_tool_round(
        self,
        messages: list[dict],
        decision: Decision,
        results: list[tuple[ToolCall, str]],
    ) -> None:
        messages.append(
            {
                "role": "assistant",
                "content": decision.content or "",
                "tool_calls": [call.to_openai() for call, _ in results],
            }
        )
        for call, result in results:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result,
                }
            )

    def _final_text(self, decision: Decision) -> str:
        return decision.content or ""
