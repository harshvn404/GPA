import json
from typing import Callable


class Tool:
    def __init__(
        self,
        name: str,
        description: str,
        parameters: dict,
        fn: Callable[..., object],
    ):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.fn = fn

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def validate(self, arguments: dict) -> None:
        if not isinstance(arguments, dict):
            raise ValueError("arguments must be an object")
        properties = self.parameters.get("properties", {})
        required = self.parameters.get("required", [])
        unknown = sorted(set(arguments) - set(properties))
        if unknown:
            raise ValueError(f"unexpected argument: {unknown[0]}")
        for key in required:
            if key not in arguments:
                raise ValueError(f"missing required argument: {key}")
        for key, value in arguments.items():
            expected = properties.get(key, {}).get("type")
            if expected == "string" and not isinstance(value, str):
                raise ValueError(f"{key} must be a string")
            if expected == "integer" and (isinstance(value, bool) or not isinstance(value, int)):
                raise ValueError(f"{key} must be an integer")
            if expected == "number" and (isinstance(value, bool) or not isinstance(value, (int, float))):
                raise ValueError(f"{key} must be a number")
            if expected == "boolean" and not isinstance(value, bool):
                raise ValueError(f"{key} must be a boolean")

    def run(self, arguments: dict) -> str:
        self.validate(arguments)
        result = self.fn(**arguments)
        if isinstance(result, (dict, list)):
            return json.dumps(result, ensure_ascii=False)
        return str(result)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def schemas(self) -> list[dict]:
        return [tool.schema() for tool in self._tools.values()]

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise ValueError(f"unknown tool: {name}")
        return self._tools[name]

    def execute(self, name: str, arguments: dict) -> str:
        return self.get(name).run(arguments)
