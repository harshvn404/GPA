from abc import ABC, abstractmethod
import json
import urllib.request

from gpa.models import Decision, ToolCall


class LLMProvider(ABC):
    @abstractmethod
    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> Decision:
        pass


class OpenAICompatibleProvider(LLMProvider):
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> Decision:
        body = self._request_body(messages, tools)
        message = self._post(body)
        return self._to_decision(message)

    def _request_body(self, messages: list[dict], tools: list[dict] | None) -> dict:
        body = {"model": self.model, "messages": messages}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        return body

    def _post(self, body: dict) -> dict:
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.load(response)["choices"][0]["message"]

    def _parse_tool_calls(self, raw_calls: list[dict]) -> list[ToolCall]:
        calls = []
        for index, raw in enumerate(raw_calls):
            function = raw.get("function") or {}
            raw_arguments = function.get("arguments") or "{}"
            error = None
            try:
                arguments = json.loads(raw_arguments)
                if not isinstance(arguments, dict):
                    raise ValueError("arguments must be an object")
            except Exception as exc:
                arguments = {}
                error = f"invalid tool arguments: {exc}"
            calls.append(
                ToolCall(
                    id=raw.get("id") or f"call_{index}",
                    name=function.get("name") or "",
                    arguments=arguments,
                    raw_arguments=raw_arguments,
                    error=error,
                )
            )
        return calls

    def _to_decision(self, message: dict) -> Decision:
        tool_calls = self._parse_tool_calls(message.get("tool_calls") or [])
        if tool_calls:
            return Decision(kind="tool", content=message.get("content"), tool_calls=tool_calls)
        return Decision(kind="final", content=message.get("content") or "")


class DeepSeekProvider(OpenAICompatibleProvider):
    def __init__(self, api_key: str, model: str = "deepseek-chat", timeout: float = 60.0):
        super().__init__(
            api_key=api_key,
            model=model,
            base_url="https://api.deepseek.com",
            timeout=timeout,
        )
