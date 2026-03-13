from __future__ import annotations

from typing import TypedDict

from .task_schema import GenerationResult, LoadedContent, PromptBuildResult, TaskRequest


class ContentBrainState(TypedDict, total=False):
    command: str
    task: TaskRequest
    selected_skills: list[str]
    draft: LoadedContent
    skill_texts: list[tuple[str, str]]
    brand_text: tuple[str, str] | None
    prompt_result: PromptBuildResult
    generation_result: GenerationResult
    loaded_files: list[str]
