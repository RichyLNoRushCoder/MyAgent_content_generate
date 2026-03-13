from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any


class OpenAICompatibleProvider:
    def __init__(self, name: str, config: dict[str, Any]) -> None:
        self.name = name
        self.config = config

    def is_enabled(self) -> bool:
        api_key = os.getenv(self.config.get("api_key_env", ""))
        return bool(self.config.get("enabled")) and bool(api_key)

    def generate(self, prompt: str, model: str | None = None) -> str:
        return self.chat([{"role": "user", "content": prompt}], model=model)

    def chat(self, messages: list[dict[str, str]], model: str | None = None) -> str:
        api_key = os.getenv(self.config.get("api_key_env", ""))
        if not api_key:
            raise RuntimeError(f"Missing API key env: {self.config.get('api_key_env')}")

        payload = {
            "model": model or self.config.get("model", "deepseek-chat"),
            "messages": messages,
        }
        request = urllib.request.Request(
            self.config["base_url"],
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )

        timeout = int(self.config.get("timeout_seconds", 60))
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            response_body = ""
            if exc.fp is not None:
                response_body = exc.fp.read().decode("utf-8", errors="replace")
            detail = f"HTTP {exc.code}"
            if response_body:
                detail = f"{detail}: {response_body}"
            if (
                exc.code == 403
                and "router.huggingface.co" in self.config.get("base_url", "")
                and "Inference Providers" in response_body
            ):
                detail = (
                    f"{detail}. HF token is valid but lacks Inference Providers permission. "
                    "Create/update HF_TOKEN with permission to call Inference Providers."
                )
            raise RuntimeError(f"Provider request failed: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Provider request failed: {exc}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("Provider returned no choices")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not content:
            raise RuntimeError("Provider returned empty content")
        return content
