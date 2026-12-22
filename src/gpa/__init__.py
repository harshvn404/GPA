import argparse
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from gpa.agent import Agent
from gpa.provider import DeepSeekProvider, OpenAICompatibleProvider
from gpa.render import AnswerStreamPrinter
from gpa.tools import build_default_tools


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _setup_logging() -> None:
    level_name = os.environ.get("GPA_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)


def _load_env() -> None:
    # precedence: process env > cwd .env > ~/.gpa/.env
    load_dotenv()
    global_env = Path.home() / ".gpa" / ".env"
    if global_env.exists():
        load_dotenv(global_env, override=False)


def _build_agent(workspace: str | None = None) -> Agent:
    _load_env()
    _setup_logging()
    api_key = (
        os.environ.get("GPA_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
    )
    if not api_key:
        print(
            "Error: set GPA_API_KEY (or OPENAI_API_KEY / DEEPSEEK_API_KEY)",
            file=sys.stderr,
        )
        sys.exit(1)

    deepseek_only = bool(os.environ.get("DEEPSEEK_API_KEY")) and not (
        os.environ.get("GPA_API_KEY") or os.environ.get("OPENAI_API_KEY")
    )
    base_url = os.environ.get("GPA_BASE_URL")
    model = os.environ.get("GPA_MODEL")
    timeout = max(0.1, _env_float("GPA_TIMEOUT", 60.0))

    if deepseek_only and not base_url:
        provider = DeepSeekProvider(
            api_key=api_key,
            model=model or "deepseek-chat",
            timeout=timeout,
        )
    else:
        base_url = base_url or "https://api.openai.com/v1"
        provider = OpenAICompatibleProvider(
            api_key=api_key,
            model=model or ("deepseek-chat" if "deepseek.com" in base_url else "gpt-4o-mini"),
            base_url=base_url,
            timeout=timeout,
        )

    root = workspace or os.environ.get("GPA_WORKSPACE") or os.getcwd()
    log_dir = os.environ.get("GPA_LOG_DIR", str(Path.home() / ".gpa" / "runs"))
    tools = build_default_tools(root=root)
    return Agent(
        provider=provider,
        tools=tools,
        max_steps=max(1, _env_int("GPA_MAX_STEPS", 6)),
        max_tool_calls_per_turn=max(1, _env_int("GPA_MAX_TOOL_CALLS", 5)),
        timeout=timeout,
        max_final_retries=max(0, _env_int("GPA_MAX_FINAL_RETRIES", 2)),
        log_dir=log_dir or None,
        context_limit=max(1024, _env_int("GPA_MODEL_CONTEXT_LIMIT", 128000)),
        response_reserve=max(0, _env_int("GPA_RESPONSE_RESERVE", 2048)),
        safety_margin=max(0, _env_int("GPA_CONTEXT_SAFETY_MARGIN", 256)),
        keep_recent_groups=max(1, _env_int("GPA_CONTEXT_KEEP_RECENT", 4)),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="gpa", description="Ask a question and get an LLM answer.")
    parser.add_argument("-q", "--question", help="Question to ask. If omitted, you will be prompted.")
    parser.add_argument(
        "-w",
        "--workspace",
        help="Workspace directory to operate on (default: current directory or GPA_WORKSPACE).",
    )
    args = parser.parse_args(argv)

    question = args.question
    if question is None:
        try:
            question = input("Question: ")
        except (EOFError, KeyboardInterrupt):
            print()
            sys.exit(1)

    agent = _build_agent(workspace=args.workspace)
    printer = AnswerStreamPrinter()
    result = agent.run(question, on_answer_text=printer.feed)
    printer.finish()

    answer = result.get("answer")
    # If streaming didn't print (e.g. provider fallback), print answer plainly.
    if not printer.started and isinstance(answer, str) and answer.strip():
        print(answer)
    elif printer.started:
        print()  # final newline after streamed answer

    if result.get("status") != "completed":
        err = result.get("error") or "run failed"
        print(f"\nError: {err}", file=sys.stderr)
        print(f"Log: {result.get('log_path')}", file=sys.stderr)
        sys.exit(1)
