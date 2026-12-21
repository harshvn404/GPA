import copy
import unittest

from gpa.agent import Agent
from gpa.models import Decision, ToolCall
from gpa.provider import LLMProvider, MalformedResponseError
from gpa.tools import ToolRegistry
from gpa.tools.builtin import EchoTool


class FakeProvider(LLMProvider):
    name = "fake"
    model = "fake-model"

    def __init__(self, decisions):
        self.decisions = list(decisions)
        self.history = []
        self.tool_schemas = None
        self.timeouts = []

    def chat(self, messages, tools=None, timeout=None):
        self.history.append(copy.deepcopy(messages))
        self.tool_schemas = tools
        self.timeouts.append(timeout)
        item = self.decisions.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def echo_call(text="hello"):
    return ToolCall(
        id="call_1",
        name="echo",
        arguments={"text": text},
        raw_arguments='{"text":"hello"}',
    )


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.tools = ToolRegistry()
        self.tools.register(EchoTool())

    def test_tool_result_then_valid_final(self):
        provider = FakeProvider(
            [
                Decision(kind="tool", tool_calls=[echo_call()]),
                Decision(kind="final", content='{"answer":"done"}'),
            ]
        )
        agent = Agent(provider, self.tools, max_steps=3)
        result = agent.run("repeat hello")

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["answer"], "done")
        self.assertEqual(result["llm_output"], {"answer": "done"})
        self.assertTrue(provider.tool_schemas)
        tool_messages = [
            message for message in provider.history[1] if message["role"] == "tool"
        ]
        self.assertEqual(tool_messages[0]["content"], "hello")
        self.assertEqual(len(result["tool_executions"]), 1)
        self.assertTrue(result["tool_executions"][0]["ok"])

    def test_invalid_final_retries_then_succeeds(self):
        provider = FakeProvider(
            [
                Decision(kind="final", content="not json"),
                Decision(kind="final", content='{"answer":"fixed"}'),
            ]
        )
        agent = Agent(provider, self.tools, max_steps=3, max_final_retries=2)
        result = agent.run("question")

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["answer"], "fixed")
        feedback = [m for m in provider.history[-1] if m["role"] == "user"][-1][
            "content"
        ]
        self.assertIn("JSON schema validation", feedback)

    def test_invalid_final_exhausts_retries(self):
        provider = FakeProvider([Decision(kind="final", content="nope")] * 2)
        agent = Agent(provider, self.tools, max_steps=3, max_final_retries=1)
        result = agent.run("question")

        self.assertEqual(result["status"], "failed")
        self.assertIn("invalid final output", result["error"])

    def test_malformed_provider_response_returns_structured_failure(self):
        provider = FakeProvider([MalformedResponseError("bad provider payload")])
        agent = Agent(provider, self.tools, max_steps=2)
        result = agent.run("question")

        self.assertEqual(result["status"], "failed")
        self.assertIn("bad provider payload", result["error"])

    def test_tool_error_is_sent_back_to_provider(self):
        call = echo_call()
        call.name = "missing_tool"
        provider = FakeProvider(
            [
                Decision(kind="tool", tool_calls=[call]),
                Decision(kind="final", content='{"answer":"ok"}'),
            ]
        )
        agent = Agent(provider, self.tools, max_steps=3)
        result = agent.run("use missing tool")

        self.assertEqual(result["status"], "completed")
        tool_messages = [
            message for message in provider.history[1] if message["role"] == "tool"
        ]
        self.assertIn("unknown tool", tool_messages[0]["content"])

    def test_step_limit_returns_failed_result(self):
        provider = FakeProvider([Decision(kind="tool", tool_calls=[echo_call()])] * 3)
        agent = Agent(provider, self.tools, max_steps=2)
        result = agent.run("never finish")

        self.assertEqual(result["status"], "failed")
        self.assertIn("step limit", result["error"])

    def test_timeout_returns_failed_result(self):
        provider = FakeProvider([TimeoutError("provider request timed out")])
        agent = Agent(provider, self.tools, max_steps=2, timeout=0.01)
        result = agent.run("question")

        self.assertEqual(result["status"], "failed")
        self.assertIn("timed out", result["error"])


if __name__ == "__main__":
    unittest.main()
