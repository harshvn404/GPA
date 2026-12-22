# gpa

Small Python CLI that asks a question, calls an LLM with file tools, and prints a structured JSON result. Built with `uv`.

## Setup

Create a `.env` file:

```bash
GPA_API_KEY=your-api-key
# optional:
# GPA_MODEL=gpt-4o-mini
# GPA_BASE_URL=https://api.openai.com/v1
# GPA_WORKSPACE=/path/to/workspace
# GPA_MAX_STEPS=6
# GPA_MAX_TOOL_CALLS=5
# GPA_MAX_FINAL_RETRIES=2
# GPA_TIMEOUT=60
# GPA_LOG_DIR=runs
# GPA_MODEL_CONTEXT_LIMIT=128000
# GPA_RESPONSE_RESERVE=2048
# GPA_CONTEXT_SAFETY_MARGIN=256
# GPA_CONTEXT_KEEP_RECENT=4
```

## Tools

The LLM can call these tools when needed:

- `list_directory`: list files and folders in the workspace.
- `read_file`: read text from a file.
- `search_files`: search file names and text content.
- `grep`: search file contents with a regular expression and return matching lines with line numbers.
- `write_file`: write text to a file.
- `edit_file`: replace exact text in an existing file.
- `run_command`: run a shell command inside the workspace.
- `echo`: return text, useful for testing the tool loop.

File tools are restricted to `GPA_WORKSPACE` or the current working directory. `.env*` files and common cache/virtualenv directories are blocked.

## Execution behavior

- The agent runs a bounded loop: LLM decision -> tool execution -> tool result -> final answer.
- Timeouts use a monotonic deadline across the whole run; each provider request uses the remaining budget.
- Context is token-budgeted with `tiktoken`. If prompt tokens exceed `GPA_MODEL_CONTEXT_LIMIT - GPA_RESPONSE_RESERVE - GPA_CONTEXT_SAFETY_MARGIN`, the agent compacts old conversation by asking the LLM for a JSON summary, keeps system+original question (head) and recent messages (tail), and records `context_compacted` events.
- The final LLM answer must be JSON matching:

```json
{"answer":"...","notes":["optional"]}
```

- Invalid final JSON/schema gets validation feedback and is retried up to `GPA_MAX_FINAL_RETRIES`.
- Malformed provider responses and timeouts return a structured failure result.
- Each run is saved as JSON under `GPA_LOG_DIR` (default `runs/`) including the full workflow (`workflow`) with every LLM decision, tool result, and compaction event.

## Result format

```json
{
  "status": "completed",
  "question": "...",
  "answer": "...",
  "llm_output": {"answer": "..."},
  "model": "...",
  "steps": 1,
  "max_steps": 6,
  "tool_executions": [],
  "workflow": [],
  "error": null,
  "duration_ms": 123,
  "log_path": "runs/run-....json"
}
```

## Usage

```bash
# interactive prompt
uv run gpa

# pass a question directly
uv run gpa -q "List the files in this project and explain what it does"
```

## Tests

```bash
uv run python -m unittest discover -s tests
```
