from abc import ABC, abstractmethod
import json
import socket
import urllib.error
import urllib.request

from gpa.models import Decision, ToolCall


class ProviderError(RuntimeError):
    pass


class MalformedResponseError(ProviderError):
    pass


class LLMProvider(ABC):
    name = "llm"
    model = "unknown"

    @abstractmethod
    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        timeout: float | None = None,
        on_text=None,
    ) -> Decision:
        pass


class OpenAICompatibleProvider(LLMProvider):
    name = "openai-compatible"

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
        response_format: dict | None = None,
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.response_format = response_format or {"type": "json_object"}

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        timeout: float | None = None,
        on_text=None,
    ) -> Decision:
        request_timeout = self._request_timeout(timeout)
        body = self._request_body(messages, tools)
        if on_text:
            message = self._post_stream(body, request_timeout, on_text)
        else:
            message = self._post(body, request_timeout)
        return self._to_decision(message)

    def _request_timeout(self, timeout: float | None) -> float:
        if timeout is None:
            request_timeout = self.timeout
        else:
            request_timeout = min(self.timeout, timeout)
        if request_timeout <= 0:
            raise TimeoutError("request exceeded time limit")
        return request_timeout

    def _request_body(self, messages: list[dict], tools: list[dict] | None) -> dict:
        body = {"model": self.model, "messages": messages}
        if self.response_format:
            body["response_format"] = self.response_format
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        return body

    def _post(self, body: dict, timeout: float) -> dict:
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
        except socket.timeout as exc:
            raise TimeoutError("provider request timed out") from exc
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            suffix = f": {detail[:300]}" if detail else ""
            raise ProviderError(f"provider HTTP {exc.code}{suffix}") from exc
        except urllib.error.URLError as exc:
            if isinstance(getattr(exc, "reason", None), TimeoutError):
                raise TimeoutError("provider request timed out") from exc
            raise ProviderError(f"provider connection error: {exc.reason}") from exc

        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise MalformedResponseError(f"provider returned invalid JSON: {exc.msg}") from exc
        return self._extract_message(payload)

    def _post_stream(self, body: dict, timeout: float, on_text) -> dict:
        body = dict(body)
        body["stream"] = True
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        content_parts: list[str] = []
        tool_calls: dict[int, dict] = {}
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                for raw_line in response:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    choices = event.get("choices") or []
                    if not choices or not isinstance(choices[0], dict):
                        continue
                    delta = choices[0].get("delta") or {}
                    text = delta.get("content")
                    if isinstance(text, str) and text:
                        content_parts.append(text)
                        on_text(text)
                    for item in delta.get("tool_calls") or []:
                        if not isinstance(item, dict):
                            continue
                        idx = item.get("index", 0)
                        entry = tool_calls.setdefault(idx, {"id": item.get("id") or f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}})
                        if item.get("id"):
                            entry["id"] = item["id"]
                        fn = item.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += fn["arguments"]
        except socket.timeout as exc:
            raise TimeoutError("provider request timed out") from exc
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            suffix = f": {detail[:300]}" if detail else ""
            raise ProviderError(f"provider HTTP {exc.code}{suffix}") from exc
        except urllib.error.URLError as exc:
            if isinstance(getattr(exc, "reason", None), TimeoutError):
                raise TimeoutError("provider request timed out") from exc
            raise ProviderError(f"provider connection error: {exc.reason}") from exc

        message: dict = {"role": "assistant", "content": "".join(content_parts) or None}
        if tool_calls:
            message["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]
            return message
        if not (message.get("content") or "").strip():
            # fallback to non-stream if stream gave no usable content
            body.pop("stream", None)
            return self._post(body, timeout)
        return message

    def _extract_message(self, payload: object) -> dict:
        if not isinstance(payload, dict):
            raise MalformedResponseError("provider response must be an object")
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise MalformedResponseError("provider response missing choices")
        first = choices[0]
        if not isinstance(first, dict):
            raise MalformedResponseError("provider choice must be an object")
        message = first.get("message")
        if not isinstance(message, dict):
            raise MalformedResponseError("provider response missing message")
        return message

    def _parse_tool_calls(self, raw_calls: object) -> list[ToolCall]:
        if raw_calls is None:
            return []
        if not isinstance(raw_calls, list):
            raise MalformedResponseError("provider tool_calls must be a list")
        calls = []
        for index, raw in enumerate(raw_calls):
            if not isinstance(raw, dict):
                raise MalformedResponseError("provider tool call must be an object")
            function = raw.get("function")
            if not isinstance(function, dict):
                raise MalformedResponseError("provider tool call missing function")
            name = function.get("name")
            if not isinstance(name, str) or not name:
                raise MalformedResponseError("provider tool call missing function name")
            raw_arguments = function.get("arguments")
            if raw_arguments is None:
                raw_arguments = "{}"
            if not isinstance(raw_arguments, str):
                raise MalformedResponseError("provider tool arguments must be a string")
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
                    name=name,
                    arguments=arguments,
                    raw_arguments=raw_arguments,
                    error=error,
                )
            )
        return calls

    def _normalize_content(self, content: object) -> str | None:
        if content is None:
            return None
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            if parts:
                return "".join(parts)
        raise MalformedResponseError("provider message content must be a string")

    def _to_decision(self, message: dict) -> Decision:
        tool_calls = self._parse_tool_calls(message.get("tool_calls"))
        content = self._normalize_content(message.get("content"))
        if tool_calls:
            return Decision(kind="tool", content=content, tool_calls=tool_calls)
        if not content or not content.strip():
            raise MalformedResponseError("provider returned an empty final response")
        return Decision(kind="final", content=content)


class DeepSeekProvider(OpenAICompatibleProvider):
    name = "deepseek"

    def __init__(self, api_key: str, model: str = "deepseek-chat", timeout: float = 60.0):
        super().__init__(
            api_key=api_key,
            model=model,
            base_url="https://api.deepseek.com",
            timeout=timeout,
        )
