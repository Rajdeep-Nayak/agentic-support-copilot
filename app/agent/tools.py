"""Bridge between MCP tools and the Claude Messages API."""

import copy
import json
from dataclasses import dataclass
from typing import Any

from mcp.client.client import Client

# Injected from the authenticated session, never chosen by the model.
INJECTED_ARGS = ("customer_id", "request_id")


@dataclass
class ToolResult:
    content: str
    is_error: bool


def _to_claude_schema(input_schema: dict) -> dict:
    schema = copy.deepcopy(input_schema)
    schema.pop("title", None)
    for name in INJECTED_ARGS:
        schema.get("properties", {}).pop(name, None)
        if name in schema.get("required", []):
            schema["required"].remove(name)
    for prop in schema.get("properties", {}).values():
        prop.pop("title", None)
    schema["additionalProperties"] = False  # required for strict tool use
    return schema


class ToolGateway:
    """Holds one MCP client session and exposes its tools in Claude's format."""

    def __init__(self, client: Client):
        self._client = client
        self.tool_defs: list[dict] = []
        self.destructive: set[str] = set()
        self._takes_request_id: set[str] = set()

    async def load(self) -> "ToolGateway":
        for tool in (await self._client.list_tools()).tools:
            self.tool_defs.append(
                {
                    "name": tool.name,
                    "description": tool.description or "",
                    "input_schema": _to_claude_schema(tool.input_schema),
                    "strict": True,
                }
            )
            if "request_id" in tool.input_schema.get("properties", {}):
                self._takes_request_id.add(tool.name)
            if tool.annotations and tool.annotations.destructive_hint:
                self.destructive.add(tool.name)
        return self

    def is_destructive(self, name: str) -> bool:
        return name in self.destructive

    async def call(
        self, name: str, args: dict[str, Any], customer_id: str, request_id: str = ""
    ) -> ToolResult:
        safe_args = {k: v for k, v in args.items() if k not in INJECTED_ARGS}
        safe_args["customer_id"] = customer_id
        if name in self._takes_request_id:
            safe_args["request_id"] = request_id
        result = await self._client.call_tool(name, safe_args)
        if result.structured_content is not None:
            text = json.dumps(result.structured_content, ensure_ascii=False)
        else:
            text = "\n".join(c.text for c in result.content if getattr(c, "text", None))
        return ToolResult(text, bool(result.is_error))
