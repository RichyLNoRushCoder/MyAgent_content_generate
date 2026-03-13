from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .task_schema import TaskRequest


class BrainRouter:
    def __init__(
        self,
        default_draft_path: str,
        default_brand: str = "my_brand",
        default_output_format: str = "markdown",
        router_provider: str = "heuristic",
        router_model: str = "deepseek-chat",
        provider=None,
    ) -> None:
        self.default_draft_path = default_draft_path
        self.default_brand = default_brand
        self.default_output_format = default_output_format
        self.router_provider = router_provider
        self.router_model = router_model
        self.provider = provider

    def route(self, command: str) -> TaskRequest:
        text = command.strip()
        if self.router_provider == "llm":
            if self.provider is None or not self.provider.is_enabled():
                raise RuntimeError(
                    "LLM router is enabled but provider is unavailable. "
                    "Check providers config and DEEPSEEK_API_KEY."
                )
            return self._route_with_llm(text)

        return self._route_with_heuristics(text)

    def _route_with_llm(self, text: str) -> TaskRequest:
        response = self.provider.chat(
            [
                {"role": "system", "content": self._router_system_prompt()},
                {"role": "user", "content": text},
            ],
            model=self.router_model,
        )
        payload = self._parse_router_response(response)
        task = self._task_from_payload(text, payload)
        task.metadata.update(
            {
                "router": "llm",
                "router_model": self.router_model,
                "command_length": len(text),
            }
        )
        return task

    def _route_with_heuristics(self, text: str) -> TaskRequest:
        lowered = text.lower()

        mode = self._detect_mode(text)
        platform = self._detect_platform(lowered)
        tone = self._detect_tone(lowered)
        draft_path = self._detect_draft_path(text) or self.default_draft_path
        use_reasoner = self._needs_reasoner(lowered)

        return TaskRequest(
            mode=mode,
            draft_path=draft_path,
            platform=platform,
            tone=tone,
            brand=self.default_brand,
            output_format=self.default_output_format,
            source_command=text,
            use_reasoner=use_reasoner,
            metadata={
                "router": "heuristic_fallback" if self.router_provider == "llm" else "heuristic",
                "command_length": len(text),
            },
        )

    def _should_use_llm_router(self) -> bool:
        return self.router_provider == "llm" and self.provider is not None and self.provider.is_enabled()

    def _router_system_prompt(self) -> str:
        return "\n".join(
            [
                "You are a routing model for a content generation agent.",
                "Return only one JSON object with no markdown fences.",
                "Infer the user's intent and map it into the schema exactly.",
                'Valid mode values: "prompt", "generate", "hybrid".',
                'Valid platform values: "xiaohongshu", "zhihu", "linkedin".',
                'Valid tone values: null, "casual", "professional".',
                f'Use "{self.default_draft_path}" when no draft path is explicit.',
                f'Use "{self.default_brand}" when no brand is explicit.',
                f'Use "{self.default_output_format}" as output_format unless user overrides.',
                'Set use_reasoner=true only for complex planning, strategy, or multi-platform requests.',
                'Do not select skills. Skill selection is handled by another system component.',
                'JSON schema: {"task_type":"content_rewrite","mode":"prompt|generate|hybrid","draft_path":"string","platform":"xiaohongshu|zhihu|linkedin","tone":null|"casual"|"professional","brand":"string|null","output_format":"markdown","use_reasoner":true|false}',
            ]
        )

    def _parse_router_response(self, response: str) -> dict[str, Any]:
        cleaned = response.strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
        if fenced:
            cleaned = fenced.group(1)

        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if not match:
                raise ValueError("Router model did not return JSON")
            payload = json.loads(match.group(0))

        if not isinstance(payload, dict):
            raise ValueError("Router model returned non-object JSON")
        return payload

    def _task_from_payload(self, source_command: str, payload: dict[str, Any]) -> TaskRequest:
        mode = payload.get("mode")
        if mode not in {"prompt", "generate", "hybrid"}:
            mode = "prompt"

        platform = payload.get("platform")
        if platform not in {"xiaohongshu", "zhihu", "linkedin"}:
            platform = self._detect_platform(source_command.lower())

        tone = payload.get("tone")
        if tone not in {None, "casual", "professional"}:
            tone = self._detect_tone(source_command.lower())

        draft_path = str(payload.get("draft_path") or self._detect_draft_path(source_command) or self.default_draft_path)
        brand = payload.get("brand") or self.default_brand
        output_format = payload.get("output_format") or self.default_output_format
        use_reasoner = bool(payload.get("use_reasoner", self._needs_reasoner(source_command.lower())))

        return TaskRequest(
            task_type=str(payload.get("task_type") or "content_rewrite"),
            mode=mode,
            draft_path=draft_path,
            platform=platform,
            tone=tone,
            brand=str(brand) if brand else None,
            skills=[],
            output_format=str(output_format),
            source_command=source_command,
            use_reasoner=use_reasoner,
            metadata={},
        )

    def _detect_mode(self, text: str) -> str:
        if any(token in text for token in ("先给我prompt再生成", "先给我 prompt 再生成", "同时保存成稿", "同时导出")):
            return "hybrid"
        if any(token in text for token in ("直接生成", "直接改写", "直接输出正文", "帮我写成")):
            return "generate"
        return "prompt"

    def _detect_platform(self, lowered: str) -> str:
        platform_map = {
            "小红书": "xiaohongshu",
            "xiaohongshu": "xiaohongshu",
            "知乎": "zhihu",
            "zhihu": "zhihu",
            "linkedin": "linkedin",
            "领英": "linkedin",
        }
        for token, platform in platform_map.items():
            if token in lowered:
                return platform
        return "xiaohongshu"

    def _detect_tone(self, lowered: str) -> str | None:
        if any(token in lowered for token in ("口语", "casual", "轻松")):
            return "casual"
        if any(token in lowered for token in ("理性", "专业", "professional", "稳重")):
            return "professional"
        return None

    def _detect_draft_path(self, text: str) -> str | None:
        match = re.search(r"([\w./-]+\.md)\b", text)
        if not match:
            return None
        candidate = match.group(1)
        return candidate if Path(candidate).suffix == ".md" else None

    def _needs_reasoner(self, lowered: str) -> bool:
        complex_markers = ("复杂规划", "多平台", "约束", "推理", "策略分析")
        return any(marker in lowered for marker in complex_markers)
