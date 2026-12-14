import argparse
import os
import sys

from dotenv import load_dotenv

from gpa.agent import Agent


def _build_agent() -> Agent:
    load_dotenv()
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
    base_url = os.environ.get("GPA_BASE_URL")
    model = os.environ.get("GPA_MODEL")
    if not base_url:
        if os.environ.get("DEEPSEEK_API_KEY") and not (
            os.environ.get("GPA_API_KEY") or os.environ.get("OPENAI_API_KEY")
        ):
            base_url = "https://api.deepseek.com"
        else:
            base_url = "https://api.openai.com/v1"
    if not model:
        model = "deepseek-chat" if "deepseek.com" in base_url else "gpt-4o-mini"
    return Agent(api_key=api_key, model=model, base_url=base_url)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="gpa", description="Ask a question and get an LLM answer.")
    parser.add_argument("-q", "--question", help="Question to ask. If omitted, you will be prompted.")
    args = parser.parse_args(argv)

    question = args.question
    if question is None:
        try:
            question = input("Question: ")
        except (EOFError, KeyboardInterrupt):
            print()
            sys.exit(1)

    agent = _build_agent()
    print(agent.run(question))
