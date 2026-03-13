from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class TaskRequest:
    task_type: str = "content_rewrite"
    mode: str = "prompt"
    draft_path: str = "drafts/article_001.md"
    platform: str = "xiaohongshu"
    tone: str | None = None
    brand: str | None = "my_brand"
    skills: list[str] = field(default_factory=list)
    output_format: str = "markdown"
    source_command: str = ""
    use_reasoner: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def normalized_stem(self) -> str:
        draft_name = Path(self.draft_path).stem or "draft"
        tone_part = f"_{self.tone}" if self.tone else ""
        return f"{draft_name}_{self.platform}{tone_part}"


@dataclass(slots=True)
class LoadedContent:
    title: str
    body: str
    summary: str
    keywords: list[str]
    source_path: str
    removed_lines: int = 0


@dataclass(slots=True)
class PromptBuildResult:
    final_prompt: str
    context_report: str
    selected_skills: list[str]
    loaded_files: list[str]


@dataclass(slots=True)
class GenerationResult:
    mode_executed: str
    output_path: str
    report_path: str
    prompt_path: str | None = None
    provider_used: str | None = None
    fallback_reason: str | None = None
