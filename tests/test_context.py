import unittest

from gpa.context import (
    build_summary_prompt,
    count_request_tokens,
    message_groups,
    parse_summary,
    prompt_budget,
    split_for_compaction,
    summary_message,
)


class ContextTests(unittest.TestCase):
    def test_count_request_tokens_positive(self):
        messages = [{"role": "system", "content": "hi"}, {"role": "user", "content": "hello"}]
        tokens = count_request_tokens(messages, tools=None, model="gpt-4o-mini")
        self.assertGreater(tokens, 0)

    def test_message_groups_keep_tool_call_with_results(self):
        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "echo", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            {"role": "assistant", "content": "done"},
        ]
        groups = message_groups(messages[2:])
        self.assertEqual(len(groups), 2)
        self.assertEqual(len(groups[0]), 2)
        self.assertEqual(groups[0][0]["role"], "assistant")
        self.assertEqual(groups[0][1]["role"], "tool")

    def test_split_for_compaction_keeps_head_and_tail(self):
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "question"},
            {"role": "user", "content": "old1"},
            {"role": "assistant", "content": "old2"},
            {"role": "user", "content": "recent"},
        ]
        head, middle, tail = split_for_compaction(messages, keep_recent_groups=1)
        self.assertEqual(head[1]["content"], "question")
        self.assertEqual([m["content"] for m in middle], ["old1", "old2"])
        self.assertEqual([m["content"] for m in tail], ["recent"])

    def test_parse_summary_json_and_text(self):
        self.assertEqual(parse_summary('{"summary":"did x"}'), "did x")
        self.assertEqual(parse_summary("plain summary"), "plain summary")
        with self.assertRaises(ValueError):
            parse_summary("{}")

    def test_prompt_budget_has_floor(self):
        self.assertEqual(prompt_budget(100, 90, 50), 256)

    def test_build_summary_prompt_and_message(self):
        prompt = build_summary_prompt("goal", [{"role": "user", "content": "old"}])
        self.assertEqual(prompt[0]["role"], "system")
        self.assertIn("goal", prompt[1]["content"])
        msg = summary_message("facts")
        self.assertEqual(msg["role"], "user")
        self.assertIn("facts", msg["content"])


if __name__ == "__main__":
    unittest.main()
