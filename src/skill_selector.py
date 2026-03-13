from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .task_schema import TaskRequest


class SkillSelector:
    def __init__(
        self,
        skills_dir: str | Path,
        selector_provider: str = "llm",
        selector_model: str = "deepseek-chat",
        provider=None,
    ) -> None:
        self.skills_dir = Path(skills_dir)
        self.selector_provider = selector_provider
        self.selector_model = selector_model
        self.provider = provider

    def select(self, task: TaskRequest) -> list[str]:
        if self.selector_provider == "llm":
            if self.provider is None or not self.provider.is_enabled():
                raise RuntimeError(
                    "LLM skill selector is enabled but provider is unavailable. "
                    "Check providers config and DEEPSEEK_API_KEY."
                )
            return self._select_with_llm(task)

        return self._select_with_rules(task)

    def _select_with_llm(self, task: TaskRequest) -> list[str]:
        inventory = self._build_inventory()
        response = self.provider.chat(
            [
                {"role": "system", "content": self._selector_system_prompt(inventory)},
                {"role": "user", "content": self._selector_user_prompt(task)},
            ],
            model=self.selector_model,
        )
        payload = self._parse_selector_response(response)
        selected = payload.get("skills")
        if not isinstance(selected, list):
            raise ValueError("Skill selector model did not return a skills list")

        valid_files = {item["filename"] for item in inventory}
        normalized = []
        for item in selected:
            if not isinstance(item, str):
                continue
            if item in valid_files and item not in normalized:
                normalized.append(item)

        if not normalized:
            raise ValueError("Skill selector model returned no valid local skills")
        return normalized[:4]

    def _select_with_rules(self, task: TaskRequest) -> list[str]:
        selected = ["rewrite_basic.md"]
        platform_skill = f"{task.platform}.md"
        if (self.skills_dir / platform_skill).exists():
            selected.append(platform_skill)

        tone_map = {
            "casual": "tone_casual.md",
            "professional": "tone_professional.md",
        }
        tone_skill = tone_map.get(task.tone or "")
        if tone_skill and (self.skills_dir / tone_skill).exists():
            selected.append(tone_skill)

        return selected[:4]

    def _build_inventory(self) -> list[dict[str, str]]:
        inventory: list[dict[str, str]] = []
        for path in sorted(self.skills_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8").strip()
            summary = self._summarize_skill(text)
            inventory.append(
                {
                    "filename": path.name,
                    "summary": summary,
                }
            )
        if not inventory:
            raise RuntimeError(f"No skill files found in {self.skills_dir}")
        return inventory

    def _summarize_skill(self, text: str) -> str:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return " ".join(lines[:4])[:240]

    def _selector_system_prompt(self, inventory: list[dict[str, str]]) -> str:
        inventory_json = json.dumps(inventory, ensure_ascii=False, indent=2)
        return "\n".join(
            [
                "You are a skill selection model for a content generation agent.",
                "Select only from the provided local skill inventory.",
                "Return only one JSON object with no markdown fences.",
                "Never invent skill names.",
                "Choose 2 to 4 files that best support the task.",
                'JSON schema: {"skills":["existing_file_1.md","existing_file_2.md"]}',
                "Available local skills:",
                inventory_json,
            ]
        )

    def _selector_user_prompt(self, task: TaskRequest) -> str:
        task_payload = {
            "task_type": task.task_type,
            "mode": task.mode,
            "platform": task.platform,
            "tone": task.tone,
            "brand": task.brand,
            "draft_path": task.draft_path,
            "source_command": task.source_command,
        }
        return json.dumps(task_payload, ensure_ascii=False, indent=2)

    def _parse_selector_response(self, response: str) -> dict[str, Any]:
        cleaned = response.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            cleaned = cleaned.replace("json\n", "", 1).strip()
        payload = json.loads(cleaned)
        if not isinstance(payload, dict):
            raise ValueError("Skill selector model returned non-object JSON")
        return payload
