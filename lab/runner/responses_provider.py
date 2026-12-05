"""FinanceHarness's model interface over OpenAI's Responses interface (/v1/responses), outside the FinanceHarness repo.

The public FinanceHarness reaches OpenAI only through Chat Completions, where OpenAI refuses function
tools for GPT-5.6 Luna while its reasoning is on ("use /v1/responses or set reasoning_effort to 'none'"). This is
FinanceHarness's own Provider interface (providers/base.py) over /v1/responses instead, used statelessly
(store=False): each turn's output items, including the encrypted reasoning, ride the history in the slot
FinanceHarness reserves for them (AssistantTurn.native, stored as "_native") and are sent back unchanged next turn.
Settings are those of FinanceHarness's gpt profile (only the output-token budget) plus the reasoning effort in the
profile's extra_body, where fh_one.py puts Vals' level. fh_one.py plugs it in; FinanceHarness itself is not edited.
"""
from types import SimpleNamespace

from financeharness.providers.base import AssistantTurn, Provider, ToolCall
from financeharness.providers.client import client_for


def to_tools(tools):
    """Chat Completions tool schemas -> Responses function tools."""
    out = []
    for tool in tools or []:
        fn = tool.get("function", tool)
        out.append({"type": "function", "name": fn["name"], "description": fn.get("description", ""),
                    "parameters": fn.get("parameters") or {"type": "object", "properties": {}}, "strict": False})
    return out or None


def to_input(messages):
    """FinanceHarness's chat history -> (instructions, Responses input items).

    System messages become the instructions. An assistant turn this provider produced is replayed from its native
    items; one it did not (the grounding review writes its rewrite as plain content) is rebuilt from its content and
    tool calls.
    """
    system, items = [], []
    for m in messages:
        role = m.get("role")
        if role == "system":
            if m.get("content"):
                system.append(m["content"])
        elif role == "tool":
            items.append({"type": "function_call_output", "call_id": m["tool_call_id"],
                          "output": m.get("content") or ""})
        elif role == "assistant" and m.get("_native") is not None:
            items.extend(m["_native"])
        elif role == "assistant":
            if m.get("content"):
                items.append({"role": "assistant", "content": m["content"]})
            for tc in m.get("tool_calls") or []:
                items.append({"type": "function_call", "call_id": tc["id"], "name": tc["function"]["name"],
                              "arguments": tc["function"]["arguments"]})
        else:
            items.append({"role": role, "content": m.get("content") or ""})
    return "\n".join(system) or None, items


def turn_from_response(response, on_delta=None):
    """A Responses result -> FinanceHarness's AssistantTurn, with the output items kept for the next request."""
    output = response.output or []
    text, calls = [], []
    for item in output:
        if item.type == "function_call":
            calls.append(ToolCall(id=item.call_id, name=item.name, arguments=item.arguments))
        elif item.type == "message":
            text.extend(part.text for part in item.content if part.type == "output_text")
    content = "".join(text)
    if on_delta is not None and content:
        on_delta("content", content)  # one delta at the end: research runs do not stream
    reason = getattr(response.incomplete_details, "reason", None)
    if response.status == "incomplete" and reason == "max_output_tokens":
        finish = "length"  # FinanceHarness raises the budget and asks again
    elif calls:
        finish = "tool_calls"
    elif response.status != "completed" or not content:
        finish = "error"  # as FinanceHarness's Gemini provider does for a blocked or empty turn
    else:
        finish = "stop"
    return AssistantTurn(content=content, tool_calls=calls, finish_reason=finish,
                         native=[item.model_dump(exclude_none=True) for item in output])


class ResponsesProvider(Provider):
    """A FinanceHarness backbone on OpenAI's Responses interface. When on_usage is set, it gets each response's
    token counts, which FinanceHarness's AssistantTurn has no field for."""

    on_usage = None

    async def generate(self, messages, *, tools=None, max_tokens=None, on_delta=None):
        instructions, items = to_input(messages)
        request = {"model": self.profile.model, "input": items, "store": False,
                   "include": ["reasoning.encrypted_content"],
                   "max_output_tokens": max_tokens if max_tokens is not None else self.profile.generation.max_tokens}
        if instructions:
            request["instructions"] = instructions
        effort = (self.profile.extra_body or {}).get("reasoning_effort")
        if effort:
            request["reasoning"] = {"effort": effort}
        if tools:
            request["tools"] = to_tools(tools)
        response = await (self.client or client_for(self.profile)).responses.create(**request)
        if self.on_usage is not None:
            self.on_usage(getattr(response, "usage", None))
        return turn_from_response(response, on_delta)


async def complete(profile, messages, *, max_tokens=None, client=None):
    """FinanceHarness's one-shot complete() for its page reader, over the Responses interface: the reader runs at the
    model's level too, and OpenAI accepts Luna's "max" only here. Returns the ChatCompletion fields the reader reads,
    plus the token counts."""
    provider, usage = ResponsesProvider(profile, client), []
    provider.on_usage = usage.append
    turn = await provider.generate(messages, max_tokens=max_tokens)
    message = SimpleNamespace(content=turn.content, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=turn.finish_reason)],
                           usage=usage[0])
