import unittest

from gpa.provider import MalformedResponseError, OpenAICompatibleProvider


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.provider = OpenAICompatibleProvider(api_key="test", model="test-model")

    def test_extract_message_rejects_missing_choices(self):
        with self.assertRaises(MalformedResponseError):
            self.provider._extract_message({"nope": []})

    def test_parse_tool_calls_rejects_bad_shape(self):
        with self.assertRaises(MalformedResponseError):
            self.provider._parse_tool_calls({"name": "oops"})

    def test_parse_tool_calls_marks_bad_arguments(self):
        calls = self.provider._parse_tool_calls(
            [
                {
                    "id": "call_1",
                    "function": {"name": "read_file", "arguments": "{bad json}"},
                }
            ]
        )
        self.assertEqual(calls[0].name, "read_file")
        self.assertIsNotNone(calls[0].error)
        self.assertEqual(calls[0].arguments, {})

    def test_to_decision_rejects_empty_final(self):
        with self.assertRaises(MalformedResponseError):
            self.provider._to_decision({"content": "   "})


if __name__ == "__main__":
    unittest.main()
