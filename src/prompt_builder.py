from __future__ import annotations

from pathlib import Path

from .task_schema import LoadedContent, PromptBuildResult, TaskRequest


class PromptBuilder:
    def __init__(self, max_context_chars: int = 12000) -> None:
        self.max_context_chars = max_context_chars

    def build(
        self,
        task: TaskRequest,
        draft: LoadedContent,
        skill_texts: list[tuple[str, str]],
        brand_text: tuple[str, str] | None,
    ) -> PromptBuildResult:
        loaded_files = [draft.source_path]
        sections = ["# Final Prompt", "", "## System Rules", "", self._system_rules(task)]

        if brand_text:
            loaded_files.append(brand_text[0])
            sections.extend(["", "## Brand Style", "", brand_text[1]])

        for skill_path, skill_body in skill_texts:
            loaded_files.append(skill_path)
            section_name = Path(skill_path).stem.replace("_", " ").title()
            sections.extend(["", f"## Skill: {section_name}", "", skill_body])

        draft_body = draft.body[: self.max_context_chars]
        sections.extend(
            [
                "",
                "## Draft Content",
                "",
                f"Title: {draft.title}",
                "",
                draft_body,
                "",
                "## Current Task",
                "",
                self._task_block(task, draft),
                "",
                "## Output Requirements",
                "",
                self._output_requirements(task),
            ]
        )

        context_report = self._build_context_report(task, draft, loaded_files, skill_texts, brand_text)
        return PromptBuildResult(
            final_prompt="\n".join(sections).strip() + "\n",
            context_report=context_report,
            selected_skills=[Path(path).name for path, _ in skill_texts],
            loaded_files=loaded_files,
        )

    def _system_rules(self, task: TaskRequest) -> str:
        return "\n".join(
            [
                "- 先理解目标平台和目标语气，再进行改写或提示词生成",
                "- 不得编造原文没有的事实",
                "- 优先保留高价值信息和结构",
                f"- 当前模式: {task.mode}",
            ]
        )

    def _task_block(self, task: TaskRequest, draft: LoadedContent) -> str:
        action = {
            "prompt": "请基于以上上下文，输出一份可直接给模型使用的高质量改写 prompt。",
            "generate": "请基于以上上下文，直接生成适配目标平台的正文。",
            "hybrid": "请先输出一份 prompt，再输出一版直接可用正文。",
        }[task.mode]
        return "\n".join(
            [
                action,
                f"目标平台: {task.platform}",
                f"语气要求: {task.tone or 'default'}",
                f"草稿标题: {draft.title}",
                f"关键词: {', '.join(draft.keywords) if draft.keywords else 'none'}",
            ]
        )

    def _output_requirements(self, task: TaskRequest) -> str:
        if task.mode == "prompt":
            return "\n".join(
                [
                    "- 输出 markdown",
                    "- 包含角色、任务、约束、输入内容使用方式、输出格式",
                    "- 提示词要短而完整，不要空泛",
                ]
            )
        return "\n".join(
            [
                "- 输出 markdown",
                "- 正文结构适配目标平台",
                "- 标题和正文都要给出",
                "- 不要输出多余解释",
            ]
        )

    def _build_context_report(
        self,
        task: TaskRequest,
        draft: LoadedContent,
        loaded_files: list[str],
        skill_texts: list[tuple[str, str]],
        brand_text: tuple[str, str] | None,
    ) -> str:
        lines = [
            "# Context Report",
            "",
            f"- source_command: {task.source_command}",
            f"- mode: {task.mode}",
            f"- platform: {task.platform}",
            f"- tone: {task.tone or 'default'}",
            f"- draft_path: {task.draft_path}",
            f"- used_reasoner: {task.use_reasoner}",
            f"- loaded_files: {', '.join(loaded_files)}",
            f"- selected_skills: {', '.join(path for path, _ in skill_texts)}",
            f"- brand_file: {brand_text[0] if brand_text else 'none'}",
            f"- draft_removed_lines: {draft.removed_lines}",
            f"- draft_summary: {draft.summary}",
        ]
        return "\n".join(lines).strip() + "\n"
