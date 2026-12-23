"""Frozen OpenAI-compatible chat and embedding endpoints for MManager-TF."""
from __future__ import annotations

import os
import threading
import time

import httpx

from .runtime import Reply
from .storage import compact


class Endpoints:
    def __init__(self, usage_path):
        self.http = httpx.Client(trust_env=False, timeout=240)
        self.usage_path = usage_path
        self.phase = threading.local()

    def _post(self, url, route, role, payload):
        started = time.monotonic()
        usage = {"role": role, "model": payload["model"], "status": "failed", **vars(self.phase)}
        try:
            key = os.environ.get("MMANAGER_API_KEY")
            headers = {"Authorization": "Bearer " + key} if key else {}
            response = self.http.post(url.rstrip("/") + route, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
            usage.update(status="ok", usage=data.get("usage"))
            if data.get("choices"):
                usage["finish"] = data["choices"][0].get("finish_reason")
            return data
        finally:
            usage["seconds"] = time.monotonic() - started
            with self.usage_path.open("a", encoding="utf-8") as stream:
                stream.write(compact(usage) + "\n")

    def chat(self, url, model, *, manager=False, decode=None):
        template = {"chat_template_kwargs": {"enable_thinking": False}} if "qwen" in model.lower() else {}
        def call(messages, limit, *, response_schema=None):
            payload = {"temperature": 0, "top_p": 1, **template, **(decode or {}),
                       "model": model, "messages": messages, "max_tokens": limit}
            if response_schema is not None:
                payload["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": "mmanager_action", "schema": response_schema, "strict": True}}
            elif manager:
                payload["response_format"] = {"type": "json_object"}
            data = self._post(url, "/chat/completions", "manager" if manager else "executor", payload)
            choice = data["choices"][0]
            usage = data["usage"]
            return Reply(choice["message"]["content"], int(usage["prompt_tokens"]),
                         int(usage["completion_tokens"]), choice["finish_reason"])
        if not manager:
            tokenize_url = url.rstrip("/").removesuffix("/v1")
            tokenizer_available = True
            def tokenize(messages):
                nonlocal tokenizer_available
                if not tokenizer_available:
                    return None
                try:
                    result = self._post(tokenize_url, "/tokenize", "executor_tokenize",
                                        {"model": model, "messages": messages, "add_generation_prompt": True,
                                         **template})
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code in (404, 405):
                        # Vanilla OpenAI-compatible servers need not expose vLLM's tokenizer.
                        tokenizer_available = False
                        return None
                    raise
                return result

            def fits_context(messages, limit):
                result = tokenize(messages)
                if result is not None:
                    return int(result["count"]) + limit <= int(result["max_model_len"])

            def prompt_tokens(messages):
                result = tokenize(messages)
                return int(result["count"]) if result is not None else None

            call.prompt_tokens = prompt_tokens
            call.fits_context = fits_context
        return call

    def user_simulator(self, url, model):
        def generate(messages, **official_options):
            payload = {"model": model, "messages": messages, **official_options}
            if "qwen" in model.lower():
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            for _ in range(3):
                data = self._post(url, "/chat/completions", "feedback", payload)
                choice = data["choices"][0]
                if choice["finish_reason"] == "stop" and choice["message"]["content"]:
                    return choice["message"]["content"]
            raise ValueError("User simulator returned three incomplete feedback decisions")
        return generate

    def embeddings(self, url, model):
        def embed(texts):
            data = self._post(url, "/embeddings", "embedding", {"model": model, "input": texts})
            rows = sorted(data["data"], key=lambda row: row["index"])
            if [row["index"] for row in rows] != list(range(len(texts))):
                raise ValueError("Embedding response is missing an input")
            return [row["embedding"] for row in rows]
        return embed
