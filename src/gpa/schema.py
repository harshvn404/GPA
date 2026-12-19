import json

from jsonschema import Draft202012Validator

ANSWER_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "GPAAnswer",
    "type": "object",
    "additionalProperties": False,
    "required": ["answer"],
    "properties": {
        "answer": {"type": "string", "minLength": 1},
        "notes": {"type": "array", "items": {"type": "string"}},
    },
}

ANSWER_EXAMPLE = {
    "answer": "A short plain-text answer to the user's question.",
    "notes": ["Optional note about files or limits."],
}

_VALIDATOR = Draft202012Validator(ANSWER_SCHEMA)


def _error_messages(data: object) -> list[str]:
    messages = []
    for error in _VALIDATOR.iter_errors(data):
        path = ".".join(str(part) for part in error.path)
        location = path or "root"
        message = error.message
        if len(message) > 300:
            message = message[:297] + "..."
        messages.append(f"{location}: {message}")
    return messages


def validate_answer(raw: str) -> tuple[dict | None, list[str]]:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, [f"invalid JSON: {exc.msg} at line {exc.lineno} column {exc.colno}"]
    errors = _error_messages(data)
    if errors:
        return None, errors
    return data, []
