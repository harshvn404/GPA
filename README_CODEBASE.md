# Codebase Guide Index

This folder has a set of simple guides explaining how `gpa` works. Nothing in the code was changed.

Start here, then open the file for the feature you care about.

## What is gpa?

`gpa` is a small command-line tool. You ask it a question, it sends the question to an LLM, the LLM can call tools to look at files or run commands, and at the end you get back a JSON answer.

Main idea:

```
you ask a question
      |
      v
  agent loop  -->  LLM decides: use a tool, or give the final answer
      |                 |
      |                 v
      |           tool runs (list, read, search, write, command...)
      |                 |
      |<----------------+  tool result goes back to the LLM
      v
  final JSON answer is checked, saved to a log file, printed
```

## Guides

| File | What it explains |
| --- | --- |
| [01_overview.md](01_overview.md) | Big picture: folders, files, how everything fits together |
| [02_cli_and_config.md](02_cli_and_config.md) | The `gpa` command, settings, and `.env` variables |
| [03_agent_loop.md](03_agent_loop.md) | The main loop: steps, tool rounds, final answer, limits, timeouts |
| [04_provider.md](04_provider.md) | Talking to the LLM API and handling bad responses |
| [05_schema_and_validation.md](05_schema_and_validation.md) | The required JSON answer format and how retries work |
| [06_tools.md](06_tools.md) | All 8 tools, their inputs and outputs, and limits |
| [07_workspace_and_safety.md](07_workspace_and_safety.md) | Path rules, blocked files (`.env`, caches), and sandboxing |
| [08_context_compaction.md](08_context_compaction.md) | Counting tokens and summarizing old messages to fit the context window |
| [09_models_and_results.md](09_models_and_results.md) | Data classes, workflow events, and the final result format |
| [10_logging_and_runs.md](10_logging_and_runs.md) | Where run logs go and what is inside them |
| [11_evals.md](11_evals.md) | The eval runner, the 3 test cases, and the LLM judge |
| [12_tests.md](12_tests.md) | The unit tests and what they cover |
| [13_bugs_and_observations.md](13_bugs_and_observations.md) | Bugs, edge cases, and rough spots found while reading the code |

## Quick commands

```bash
# run the agent
uv run gpa -q "List the files in this project and explain what it does"

# run the unit tests (38 tests, all passing)
uv run python -m unittest discover -s tests

# run the live evals (needs an API key, one extra case = 3 total)
uv run python -m evals.run_evals
```

## File map (source files)

```
src/gpa/
  __init__.py      CLI entry point: parse args, read env, build agent, print result
  agent.py         The agent loop: steps, tools, validation retries, compaction, logging
  provider.py      HTTP calls to the LLM API, response parsing, error types
  schema.py        JSON schema for the final answer
  context.py       Token counting and context compaction helpers
  models.py        Simple dataclasses: ToolCall, Decision, ToolExecution, WorkflowEvent, RunResult
  tools/
    base.py        Tool base class and ToolRegistry (argument checking + running)
    builtin.py     The 8 built-in tools + build_default_tools()
    paths.py       Workspace class: path resolution and blocked paths

evals/
  run_evals.py     Eval runner: create temp workspace, run each case, save JSON
  cases.py         The 3 eval cases (setup, checks, rubric)
  helpers.py       Case dataclass, small check helpers, llm_judge()

tests/
  test_agent.py, test_context.py, test_provider.py, test_schema.py, test_tools.py
```
