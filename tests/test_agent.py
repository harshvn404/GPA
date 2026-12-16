import copy
import unittest

from gpa.agent import Agent
from gpa.models import Decision, ToolCall
from gpa.provider import LLMProvider
from gpa.tools import ToolRegistry
from gpa.tools.builtin import EchoTool


class FakeProvider(LLMProvider):
    def __init__(self, decisions):
        self.decisions = list(decisions)
        self.history = []
        self.tool_schemas = None

    def chat(self, messages, tools=None):
        self.history.append(copy.deepcopy(messages))
        self.tool_schemas = tools
        return self.decisions.pop(0)


def echo_call(text="hello"):
    return ToolCall(
        id="call_1",
        name="echo",
        arguments={"text": text},
        raw_arguments='{"text": "hello"}',
    )


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.tools = ToolRegistry()
        self.tools.register(EchoTool())

    def test_tool_result_is_sent_back_to_provider(self):
        provider = FakeProvider(
            [
                Decision(kind="tool", tool_calls=[echo_call()]),
                Decision(kind="final", content="done"),
            ]
        )
        agent = Agent(provider, self.tools, max_steps=3)
        result = agent.run("repeat hello")

        self.assertEqual(result, "done")
        self.assertTrue(provider.tool_schemas)
        tool_messages = [message for message in provider.history[1] if message["role"] == "tool"]
        self.assertEqual(tool_messages[0]["content"], "hello")

    def test_tool_error_is_sent_back_to_provider(self):
        call = echo_call()
        call.name = "missing_tool"
        provider = FakeProvider(
            [
                Decision(kind="tool", tool_calls=[call]),
                Decision(kind="final", content="done"),
            ]
        )
        agent = Agent(provider, self.tools, max_steps=3)
        agent.run("use missing tool")

        tool_messages = [message for message in provider.history[1] if message["role"] == "tool"]
        self.assertIn("unknown tool", tool_messages[0]["content"])

    def test_step_limit(self):
        provider = FakeProvider([Decision(kind="tool", tool_calls=[echo_call()])] * 3)
        agent = Agent(provider, self.tools, max_steps=2)

        with self.assertRaises(RuntimeError):
            agent.run("never finish")


if __name__ == "__main__":
    unittest.main()
