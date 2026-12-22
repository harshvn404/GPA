import argparse
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from gpa.agent import Agent
from gpa.provider import DeepSeekProvider, OpenAICompatibleProvider
from gpa.tools import build_default_tools

from evals.cases import make_cases
from evals.helpers import llm_judge, save_json


def build_provider():
    api_key = (
        os.environ.get("GPA_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
    )
    if not api_key:
        raise SystemExit("Error: set GPA_API_KEY (or OPENAI_API_KEY / DEEPSEEK_API_KEY)")

    deepseek_only = bool(os.environ.get("DEEPSEEK_API_KEY")) and not (
        os.environ.get("GPA_API_KEY") or os.environ.get("OPENAI_API_KEY")
    )
    base_url = os.environ.get("GPA_BASE_URL")
    model = os.environ.get("GPA_MODEL")
    timeout = float(os.environ.get("GPA_TIMEOUT", "60"))

    if deepseek_only and not base_url:
        return DeepSeekProvider(api_key=api_key, model=model or "deepseek-chat", timeout=timeout)

    base_url = base_url or "https://api.openai.com/v1"
    return OpenAICompatibleProvider(
        api_key=api_key,
        model=model or ("deepseek-chat" if "deepseek.com" in base_url else "gpt-4o-mini"),
        base_url=base_url,
        timeout=timeout,
    )


def run_case(case, provider, out_dir: Path) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"gpa-eval-{case.id}-") as temp:
        workspace = Path(temp)
        case.setup(workspace)

        agent = Agent(
            provider=provider,
            tools=build_default_tools(root=workspace),
            max_steps=case.max_steps,
            timeout=60.0,
            max_final_retries=2,
            log_dir=None,
        )
        result = agent.run(case.question)
        failures = case.check(result, workspace)
        judge = None

        if case.judge_rubric:
            answer = result.get("answer")
            if not isinstance(answer, str) or not answer.strip():
                failures.append("no answer available for LLM judge")
            else:
                judge = llm_judge(
                    provider,
                    question=case.question,
                    answer=answer,
                    rubric=case.judge_rubric,
                )
                if not judge["pass"]:
                    failures.append(f"llm judge failed: {judge['reason']}")

        record = {
            "id": case.id,
            "passed": len(failures) == 0,
            "failures": failures,
            "status": result.get("status"),
            "steps": result.get("steps"),
            "duration_ms": result.get("duration_ms"),
            "tool_calls": len(result.get("tool_executions", [])),
            "question": case.question,
            "judge": judge,
            "result": result,
        }
        save_json(out_dir / f"{case.id}.json", record)
        return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live GPA evals (deterministic checks + LLM judge).")
    parser.parse_args()

    load_dotenv()
    provider = build_provider()
    cases = make_cases()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path("runs/evals") / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    records = [run_case(case, provider, out_dir) for case in cases]
    passed = sum(1 for record in records if record["passed"])
    total = len(records)

    print(f"evals: {passed}/{total} passed")
    for record in records:
        mark = "PASS" if record["passed"] else "FAIL"
        extra = f" steps={record.get('steps')} tools={record.get('tool_calls')}"
        if record.get("judge"):
            extra += f" judge={record['judge'].get('score')}/5"
        print(f"- {mark} {record['id']}{extra}")
        for failure in record.get("failures", []):
            print(f"  - {failure}")
    print(f"results: {out_dir}")

    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
