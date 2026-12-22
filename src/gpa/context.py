import json

import tiktoken


def get_encoding(model: str):
    name = (model or "").lower()
    # DeepSeek models are not in tiktoken's model map; use cl100k_base as a stable fallback.
    if "deepseek" in name:
        return tiktoken.get_encoding("cl100k_base")
    try:
        return tiktoken.encoding_for_model(model)
    except Exception:
        return tiktoken.get_encoding("cl100k_base")


def count_text_tokens(text: str, model: str) -> int:
    if not text:
        return 0
    enc = get_encoding(model)
    return len(enc.encode(text))


def count_message_tokens(message: dict, model: str) -> int:
    # Simple chat-message estimate: role/content/tool fields + small overhead.
    enc = get_encoding(model)
    tokens = 4
    for key in ("role", "name", "tool_call_id", "content"):
        value = message.get(key)
        if isinstance(value, str) and value:
            tokens += len(enc.encode(value))
    tool_calls = message.get("tool_calls") or []
    if isinstance(tool_calls, list):
        for call in tool_calls:
            tokens += len(enc.encode(json.dumps(call, ensure_ascii=False)))
    return tokens


def count_request_tokens(messages: list[dict], tools: list[dict] | None, model: str) -> int:
    total = 2
    for message in messages:
        total += count_message_tokens(message, model)
    if tools:
        total += count_text_tokens(json.dumps(tools, ensure_ascii=False), model)
    return total


def prompt_budget(context_limit: int, response_reserve: int, safety_margin: int) -> int:
    budget = int(context_limit) - int(response_reserve) - int(safety_margin)
    return max(256, budget)


def message_groups(messages: list[dict]) -> list[list[dict]]:
    """Group assistant tool-call messages with their following tool results."""
    groups: list[list[dict]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if message.get("role") == "assistant" and message.get("tool_calls"):
            group = [message]
            tool_ids = {
                call.get("id")
                for call in message.get("tool_calls", [])
                if isinstance(call, dict)
            }
            index += 1
            while index < len(messages) and messages[index].get("role") == "tool":
                if messages[index].get("tool_call_id") in tool_ids or not tool_ids:
                    group.append(messages[index])
                    index += 1
                else:
                    break
            groups.append(group)
            continue
        groups.append([message])
        index += 1
    return groups


def split_for_compaction(
    messages: list[dict],
    keep_recent_groups: int,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Return (head, middle, tail). Head is system+original question."""
    if len(messages) <= 2:
        return list(messages), [], []
    head = messages[:2]
    rest_groups = message_groups(messages[2:])
    keep = max(1, int(keep_recent_groups))
    if len(rest_groups) <= keep:
        return head, [], [m for group in rest_groups for m in group]
    middle_groups = rest_groups[:-keep]
    tail_groups = rest_groups[-keep:]
    middle = [m for group in middle_groups for m in group]
    tail = [m for group in tail_groups for m in group]
    return head, middle, tail


def build_summary_prompt(question: str, middle_messages: list[dict]) -> list[dict]:
    content = json.dumps(middle_messages, ensure_ascii=False)
    return [
        {
            "role": "system",
            "content": (
                "You summarize earlier agent conversation for context compaction. "
                "Return ONLY JSON: {\"summary\":\"...\"}. "
                "Keep important facts: user goal, files inspected/edited, commands and key results, "
                "errors/blockers, and current state. Be concise and factual."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Original question:\n{question}\n\n"
                f"Earlier conversation to summarize:\n{content}"
            ),
        },
    ]


def summary_message(summary: str) -> dict:
    return {
        "role": "user",
        "content": f"Summary of earlier conversation (compacted):\n{summary.strip()}",
    }


def parse_summary(raw: str | None) -> str:
    if not raw or not raw.strip():
        raise ValueError("empty summary response")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: accept plain text summary if model didn't follow JSON.
        text = raw.strip()
        if text:
            return text
        raise
    if isinstance(data, dict) and isinstance(data.get("summary"), str) and data["summary"].strip():
        return data["summary"].strip()
    raise ValueError("summary response missing summary field")
