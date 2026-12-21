import json
import time
from datetime import datetime, timezone
from pathlib import Path

from gpa.models import Decision, RunResult, ToolCall, ToolExecution, WorkflowEvent
from gpa.provider import LLMProvider, ProviderError
from gpa.schema import ANSWER_EXAMPLE, validate_answer
from gpa.tools.base import ToolRegistry

SYSTEM_PROMPT = (
    "You are a helpful coding CLI assistant with workspace tools. "
    "You can list, read, search, grep, write, and edit files, and run shell commands inside the workspace. "
    "Use tools when needed to inspect or change code, then verify with commands when appropriate. "
    "Wait for tool results before answering. "
    "When you are ready to answer, respond ONLY with a JSON object matching this schema: "
    + json.dumps(ANSWER_EXAMPLE)
    + ". Do not use markdown."
)


class Agent:
    def __init__(
        self,
        provider: LLMProvider,
        tools: ToolRegistry,
        max_steps: int = 6,
        max_tool_calls_per_turn: int = 5,
        timeout: float = 60.0,
        max_final_retries: int = 2,
        log_dir: str | Path | None = None,
    ):
        self.provider = provider
        self.tools = tools
        self.max_steps = max(1, int(max_steps))
        self.max_tool_calls_per_turn = max(1, int(max_tool_calls_per_turn))
        self.timeout = float(timeout)
        self.max_final_retries = max(0, int(max_final_retries))
        self.log_dir = Path(log_dir) if log_dir else None

    def run(self, question: str) -> dict:
        start = time.monotonic()
        deadline = start + self.timeout
        messages = self._initial_messages(question)
        tool_executions: list[ToolExecution] = []
        workflow: list[WorkflowEvent] = []
        final_retries = 0
        steps = 0

        try:
            for _ in range(self.max_steps):
                self._check_deadline(deadline)
                steps += 1
                decision = self.provider.chat(
                    messages,
                    self.tools.schemas(),
                    timeout=self._remaining(deadline),
                )
                workflow.append(
                    WorkflowEvent(
                        step=steps,
                        type="llm_decision",
                        decision=decision.to_dict(),
                    )
                )

                if decision.kind == "tool" and decision.tool_calls:
                    results = self._execute_tool_calls(decision.tool_calls, deadline)
                    executions = [item for item, _ in results]
                    tool_executions.extend(executions)
                    workflow.append(
                        WorkflowEvent(
                            step=steps,
                            type="tool_results",
                            tool_executions=executions,
                        )
                    )
                    self._append_tool_round(messages, decision, results)
                    continue

                raw = decision.content or ""
                answer, errors = validate_answer(raw)
                if errors:
                    workflow.append(
                        WorkflowEvent(
                            step=steps,
                            type="validation_failed",
                            validation_errors=errors,
                            error=self._validation_error(errors),
                        )
                    )
                    if final_retries >= self.max_final_retries:
                        return self._result(
                            status="failed",
                            question=question,
                            answer=None,
                            llm_output=None,
                            steps=steps,
                            tool_executions=tool_executions,
                            workflow=workflow,
                            error=self._validation_error(errors),
                            start=start,
                        )
                    final_retries += 1
                    feedback = self._validation_feedback(errors)
                    workflow.append(
                        WorkflowEvent(
                            step=steps,
                            type="validation_feedback",
                            validation_errors=errors,
                            feedback=feedback,
                        )
                    )
                    messages.append({"role": "assistant", "content": raw})
                    messages.append({"role": "user", "content": feedback})
                    continue

                workflow.append(WorkflowEvent(step=steps, type="final_accepted"))
                return self._result(
                    status="completed",
                    question=question,
                    answer=answer["answer"],
                    llm_output=answer,
                    steps=steps,
                    tool_executions=tool_executions,
                    workflow=workflow,
                    error=None,
                    start=start,
                )

            return self._result(
                status="failed",
                question=question,
                answer=None,
                llm_output=None,
                steps=steps,
                tool_executions=tool_executions,
                workflow=workflow,
                error="agent exceeded step limit",
                start=start,
            )
        except TimeoutError as exc:
            workflow.append(WorkflowEvent(step=steps, type="error", error=str(exc) or "agent exceeded time limit"))
            return self._result(
                status="failed",
                question=question,
                answer=None,
                llm_output=None,
                steps=steps,
                tool_executions=tool_executions,
                workflow=workflow,
                error=str(exc) or "agent exceeded time limit",
                start=start,
            )
        except ProviderError as exc:
            workflow.append(WorkflowEvent(step=steps, type="error", error=str(exc)))
            return self._result(
                status="failed",
                question=question,
                answer=None,
                llm_output=None,
                steps=steps,
                tool_executions=tool_executions,
                workflow=workflow,
                error=str(exc),
                start=start,
            )

    def _initial_messages(self, question: str) -> list[dict]:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

    def _remaining(self, deadline: float) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("agent exceeded time limit")
        return remaining

    def _check_deadline(self, deadline: float) -> None:
        self._remaining(deadline)

    def _execute_tool_calls(
        self,
        calls: list[ToolCall],
        deadline: float,
    ) -> list[tuple[ToolExecution, str]]:
        results: list[tuple[ToolExecution, str]] = []
        for index, call in enumerate(calls):
            self._check_deadline(deadline)
            if index >= self.max_tool_calls_per_turn:
                message = f"error: too many tool calls (max {self.max_tool_calls_per_turn})"
                results.append((self._tool_execution(call, ok=False, output=message, error=message, duration_ms=0), message))
                continue
            results.append(self._execute_one_tool_call(call))
        return results

    def _execute_one_tool_call(self, call: ToolCall) -> tuple[ToolExecution, str]:
        started = time.monotonic()
        if call.error:
            message = f"error: {call.error}"
            return self._tool_execution(call, False, message, call.error, started), message
        try:
            output = self.tools.execute(call.name, call.arguments)
            return self._tool_execution(call, True, output, None, started), output
        except Exception as exc:
            message = f"error: {exc}"
            return self._tool_execution(call, False, message, str(exc), started), message

    def _tool_execution(
        self,
        call: ToolCall,
        ok: bool,
        output: str,
        error: str | None,
        started: float,
    ) -> ToolExecution:
        duration_ms = int((time.monotonic() - started) * 1000) if started else 0
        return ToolExecution(
            tool_call_id=call.id,
            name=call.name,
            arguments=call.arguments,
            ok=ok,
            output=output,
            error=error,
            duration_ms=max(0, duration_ms),
        )

    def _append_tool_round(
        self,
        messages: list[dict],
        decision: Decision,
        results: list[tuple[ToolExecution, str]],
    ) -> None:
        messages.append(
            {
                "role": "assistant",
                "content": decision.content or "",
                "tool_calls": [
                    {
                        "id": execution.tool_call_id,
                        "type": "function",
                        "function": {
                            "name": execution.name,
                            "arguments": json.dumps(execution.arguments),
                        },
                    }
                    for execution, _ in results
                ],
            }
        )
        for execution, output in results:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": execution.tool_call_id,
                    "content": output,
                }
            )

    def _validation_error(self, errors: list[str]) -> str:
        shown = errors[:8]
        suffix = f" (+{len(errors) - len(shown)} more)" if len(errors) > len(shown) else ""
        return "invalid final output: " + "; ".join(shown) + suffix

    def _validation_feedback(self, errors: list[str]) -> str:
        shown = errors[:8]
        suffix = f" (+{len(errors) - len(shown)} more)" if len(errors) > len(shown) else ""
        return (
            "Your last response failed JSON schema validation. Errors:\n- "
            + "\n- ".join(shown)
            + suffix
            + "\nReturn ONLY a corrected JSON object matching this example: "
            + json.dumps(ANSWER_EXAMPLE)
        )

    def _result(
        self,
        *,
        status: str,
        question: str,
        answer: str | None,
        llm_output: dict | None,
        steps: int,
        tool_executions: list[ToolExecution],
        workflow: list[WorkflowEvent],
        error: str | None,
        start: float,
    ) -> dict:
        result = RunResult(
            status=status,
            question=question,
            answer=answer,
            llm_output=llm_output,
            model=getattr(self.provider, "model", "unknown"),
            steps=steps,
            max_steps=self.max_steps,
            tool_executions=tool_executions,
            workflow=workflow,
            error=error,
            duration_ms=max(0, int((time.monotonic() - start) * 1000)),
        )
        result.log_path = self._write_log(result)
        return result.to_dict()

    def _write_log(self, result: RunResult) -> str | None:
        if not self.log_dir:
            return None
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        path = self.log_dir / f"run-{stamp}.json"
        payload = result.to_dict()
        payload["log_path"] = str(path)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return str(path)
