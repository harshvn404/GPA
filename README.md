# gpa

Small Python CLI that asks a question, calls an LLM with file tools, and prints the answer. Built with `uv`.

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
# GPA_TIMEOUT=60
```

## Tools

The LLM can call these tools when needed:

- `list_directory`: list files and folders in the workspace.
- `read_file`: read text from a file.
- `search_files`: search file names and text content.
- `echo`: return text, useful for testing the tool loop.

File tools are restricted to `GPA_WORKSPACE` or the current working directory. `.env*` files and common cache/virtualenv directories are blocked.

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
