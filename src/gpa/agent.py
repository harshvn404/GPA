import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from gpa.context import (
    build_summary_prompt,
    count_request_tokens,
    parse_summary,
    prompt_budget,
    split_for_compaction,
    summary_message,
)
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

log = logging.getLogger(__name__)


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
        context_limit: int = 128000,
        response_reserve: int = 2048,
        safety_margin: int = 256,
        keep_recent_groups: int = 4,
    ):
        self.provider = provider
        self.tools = tools
        self.max_steps = max(1, int(max_steps))
        self.max_tool_calls_per_turn = max(1, int(max_tool_calls_per_turn))
        self.timeout = float(timeout)
        self.max_final_retries = max(0, int(max_final_retries))
        self.log_dir = Path(log_dir) if log_dir else None
        self.context_limit = max(256, int(context_limit))
        self.response_reserve = max(0, int(response_reserve))
        self.safety_margin = max(0, int(safety_margin))
        self.keep_recent_groups = max(1, int(keep_recent_groups))

    def run(self, question: str, on_answer_text=None) -> dict:
        start = time.monotonic()
        deadline = start + self.timeout
        messages = self._initial_messages(question)
        tool_executions: list[ToolExecution] = []
        workflow: list[WorkflowEvent] = []
        context_stats = {
            "context_limit": self.context_limit,
            "response_reserve": self.response_reserve,
            "safety_margin": self.safety_margin,
            "budget": prompt_budget(self.context_limit, self.response_reserve, self.safety_margin),
            "compactions": 0,
        }
        final_retries = 0
        steps = 0

        try:
            for _ in range(self.max_steps):
                self._check_deadline(deadline)
                steps += 1
                messages = self._fit_context(messages, question, deadline, workflow, steps, context_stats)
                log.info("step %s: calling model", steps)
                stream = on_answer_text if final_retries == 0 else None
                decision = self.provider.chat(
                    messages,
                    self.tools.schemas(),
                    timeout=self._remaining(deadline),
                    on_text=stream,
                )
                workflow.append(
                    WorkflowEvent(
                        step=steps,
                        type="llm_decision",
                        decision=decision.to_dict(),
                    )
                )

                if decision.kind == "tool" and decision.tool_calls:
                    names = [call.name for call in decision.tool_calls]
                    log.info("step %s: model requested tools %s", steps, names)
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
                    for item in executions:
                        log.info("step %s: tool %s ok=%s duration_ms=%s", steps, item.name, item.ok, item.duration_ms)
                    self._append_tool_round(messages, decision, results)
                    continue

                raw = decision.content or ""
                answer, errors = validate_answer(raw)
                if errors:
                    log.info("step %s: final answer invalid (%s errors)", steps, len(errors))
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
                            context=context_stats,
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

                log.info("step %s: final answer accepted", steps)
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
                    context=context_stats,
                )

            log.info("run failed: step limit reached")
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
                context=context_stats,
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
                context=context_stats,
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
                context=context_stats,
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

    def _fit_context(
        self,
        messages: list[dict],
        question: str,
        deadline: float,
        workflow: list[WorkflowEvent],
        step: int,
        context_stats: dict,
    ) -> list[dict]:
        model = getattr(self.provider, "model", "") or "deepseek-chat"
        tools = self.tools.schemas()
        budget = prompt_budget(self.context_limit, self.response_reserve, self.safety_margin)
        keep_recent = self.keep_recent_groups
        tokens_before = count_request_tokens(messages, tools, model)
        context_stats["tokens_before_step"] = tokens_before

        if tokens_before <= budget:
            return messages

        for _ in range(6):
            self._check_deadline(deadline)
            head, middle, tail = split_for_compaction(messages, keep_recent)

            # Prefer LLM summary for old middle messages.
            if middle:
                summary_prompt = build_summary_prompt(question, middle)
                decision = self.provider.chat(
                    summary_prompt,
                    tools=None,
                    timeout=self._remaining(deadline),
                )
                summary = parse_summary(decision.content)
                messages = head + [summary_message(summary)] + tail
                tokens_after = count_request_tokens(messages, tools, model)
                context_stats["compactions"] += 1
                context_stats["last_compaction"] = {
                    "tokens_before": tokens_before,
                    "tokens_after": tokens_after,
                    "budget": budget,
                    "kept_recent_groups": keep_recent,
                    "compacted_messages": len(middle),
                    "mode": "llm_summary",
                }
                workflow.append(WorkflowEvent(step=step, type="context_compacted", meta=context_stats["last_compaction"]))
                log.info(
                    "context compacted (%s): %s -> %s tokens (budget %s)",
                    context_stats["last_compaction"].get("mode"),
                    tokens_before,
                    tokens_after,
                    budget,
                )
                tokens_before = tokens_after
                if tokens_after <= budget:
                    context_stats["tokens_before_step"] = tokens_after
                    return messages
                if keep_recent > 0:
                    keep_recent -= 1
                continue

            # No middle left: drop oldest tail group (keeps valid tool-call pairs).
            if len(tail) > 1:
                dropped = tail[:1]
                tail = tail[1:]
                messages = head + tail
                tokens_after = count_request_tokens(messages, tools, model)
                context_stats["compactions"] += 1
                context_stats["last_compaction"] = {
                    "tokens_before": tokens_before,
                    "tokens_after": tokens_after,
                    "budget": budget,
                    "kept_recent_groups": max(0, keep_recent - 1),
                    "dropped_messages": len(dropped),
                    "mode": "drop_oldest_tail",
                }
                workflow.append(WorkflowEvent(step=step, type="context_compacted", meta=context_stats["last_compaction"]))
                log.info(
                    "context compacted (%s): %s -> %s tokens (budget %s)",
                    context_stats["last_compaction"].get("mode"),
                    tokens_before,
                    tokens_after,
                    budget,
                )
                tokens_before = tokens_after
                if keep_recent > 0:
                    keep_recent -= 1
                if tokens_after <= budget:
                    context_stats["tokens_before_step"] = tokens_after
                    return messages
                continue

            raise ProviderError("context exceeds token budget and cannot be compacted")

        if count_request_tokens(messages, tools, model) <= budget:
            context_stats["tokens_before_step"] = count_request_tokens(messages, tools, model)
            return messages
        raise ProviderError("context exceeds token budget after compaction retries")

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
        started: float = 0.0,
        duration_ms: int | None = None,
    ) -> ToolExecution:
        if duration_ms is None:
            duration_ms = int((time.monotonic() - started) * 1000) if started else 0
        return ToolExecution(
            tool_call_id=call.id,
            name=call.name,
            arguments=call.arguments,
            ok=ok,
            output=output,
            error=error,
            duration_ms=max(0, int(duration_ms)),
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
        context: dict | None = None,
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
            context=context,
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
