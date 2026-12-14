# gpa

Small Python CLI that asks a question, calls an LLM, and prints the answer. Built with `uv`.

## Setup

Create a `.env` file:

```bash
GPA_API_KEY=your-api-key
# optional:
# GPA_MODEL=gpt-4o-mini
# GPA_BASE_URL=https://api.openai.com/v1
```

## Usage

```bash
# interactive prompt
uv run gpa

# pass a question directly
uv run gpa -q "What is 2+2?"
```
