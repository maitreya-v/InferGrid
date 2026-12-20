"""Single user message, streaming subset of OpenAI chat completions."""

import json
from time import time
from uuid import uuid4

from ..backends.ollama import generation_payload


def parse_chat(body, model):
    data = body if isinstance(body, dict) else json.loads(body)
    supported = {"model", "messages", "stream", "max_tokens", "temperature", "stream_options"}
    if (not isinstance(data, dict) or data.keys() - supported or data.get("model") != model
            or data.get("stream") is not True or data.get("temperature", 0) != 0):
        raise ValueError("Expected streaming chat for the configured model with temperature 0")
    messages = data.get("messages")
    if (not isinstance(messages, list) or len(messages) != 1 or not isinstance(messages[0], dict)
            or messages[0].keys() != {"role", "content"} or messages[0]["role"] != "user"):
        raise ValueError("Provide a single user message with text content")
    options = data.get("stream_options", {})
    if (not isinstance(options, dict) or options.keys() - {"include_usage"}
            or type(options.get("include_usage", False)) is not bool):
        raise ValueError("Only stream_options.include_usage is supported")
    return generation_payload(messages[0]["content"], data.get("max_tokens", 48)), options.get("include_usage")


class ChatStream:
    def __init__(self, model, usage):
        self.meta = dict(id=f"chatcmpl-{uuid4().hex}", created=int(time()), model=model,
                         object="chat.completion.chunk")
        self.usage = usage
        self.first = True

    def chunk(self, delta, finish=None):
        item = dict(self.meta, choices=[dict(index=0, delta=delta, finish_reason=finish)])
        return b"data: " + json.dumps(item).encode() + b"\n\n"

    def encode(self, event):
        body = b""
        if self.first:
            body = self.chunk({"role": "assistant"})
            self.first = False
        if event.get("response"):
            body += self.chunk({"content": event["response"]})
        if event.get("done"):
            reason = "length" if event.get("done_reason") == "length" else "stop"
            body += self.chunk({}, reason)
            if self.usage:
                prompt, output = event["prompt_eval_count"], event["eval_count"]
                usage = dict(prompt_tokens=prompt, completion_tokens=output, total_tokens=prompt + output)
                if event.get("prompt_eval_cached_count") is not None:
                    usage["prompt_tokens_details"] = dict(cached_tokens=event["prompt_eval_cached_count"])
                item = dict(self.meta, choices=[], usage=usage)
                body += b"data: " + json.dumps(item).encode() + b"\n\n"
            body += b"data: [DONE]\n\n"
        return body
