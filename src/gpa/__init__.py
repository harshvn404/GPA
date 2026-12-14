import argparse
import sys


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="gpa", description="Prompt a question and print it back.")
    parser.add_argument("-q", "--question", help="Question to print back. If omitted, you will be prompted.")
    args = parser.parse_args(argv)

    question = args.question
    if question is None:
        try:
            question = input("Question: ")
        except (EOFError, KeyboardInterrupt):
            print()
            sys.exit(1)

    print(question)
