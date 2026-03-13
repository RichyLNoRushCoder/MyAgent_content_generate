from __future__ import annotations

from pathlib import Path

from .task_schema import GenerationResult


class GenerationRouter:
    def __init__(self, exporter, provider=None, provider_name: str | None = None) -> None:
        self.exporter = exporter
        self.provider = provider
        self.provider_name = provider_name

    def execute(self, task, prompt_result, output_root: str | Path) -> GenerationResult:
        if task.mode == "prompt":
            return self.execute_prompt_mode(task, prompt_result, output_root)
        return self.execute_generation_mode(task, prompt_result, output_root)

    def export_prompt_bundle(self, task, prompt_result, output_root: str | Path) -> tuple[Path, Path]:
        output_root = Path(output_root)
        stem = task.normalized_stem()

        prompt_path = output_root / "prompts" / f"{self._artifact_stem(stem, task.mode, 'prompt')}.md"
        report_path = output_root / "reports" / f"{self._artifact_stem(stem, task.mode, 'context_report')}.md"
        self.exporter.export(prompt_path, prompt_result.final_prompt)
        self.exporter.export(report_path, prompt_result.context_report)
        return prompt_path, report_path

    def execute_prompt_mode(self, task, prompt_result, output_root: str | Path) -> GenerationResult:
        prompt_path, report_path = self.export_prompt_bundle(task, prompt_result, output_root)
        return GenerationResult(
            mode_executed="prompt",
            output_path=str(prompt_path),
            report_path=str(report_path),
            prompt_path=str(prompt_path),
        )

    def execute_generation_mode(self, task, prompt_result, output_root: str | Path) -> GenerationResult:
        output_root = Path(output_root)
        stem = task.normalized_stem()
        prompt_path, report_path = self.export_prompt_bundle(task, prompt_result, output_root)
        if self.provider is None or not self.provider.is_enabled():
            raise RuntimeError(
                "LLM generation is required for generate/hybrid mode, but provider is unavailable. "
                "Check providers config and DEEPSEEK_API_KEY."
            )

        generated = self._generate_or_fallback(
            task,
            prompt_result.final_prompt,
            output_root / "results" / f"{self._artifact_stem(stem, task.mode, 'result')}.md",
            report_path,
            prompt_path,
        )
        return generated

    def _generate_or_fallback(self, task, prompt: str, result_path: Path, report_path: Path | None = None, prompt_path: Path | None = None) -> GenerationResult:
        content = self.provider.generate(prompt)
        self.exporter.export(result_path, content)
        return GenerationResult(
            mode_executed="generate",
            output_path=str(result_path),
            report_path=str(report_path) if report_path else "",
            prompt_path=str(prompt_path) if prompt_path else None,
            provider_used=self.provider_name,
        )

    def _fallback_generation(self, task, prompt: str) -> str:
        return "\n".join(
            [
                "# Fallback Result",
                "",
                f"- mode: {task.mode}",
                f"- platform: {task.platform}",
                f"- tone: {task.tone or 'default'}",
                "",
                "API generation is unavailable. Use the exported prompt below with an external model:",
                "",
                prompt,
            ]
        ).strip() + "\n"

    def _artifact_stem(self, stem: str, mode: str, suffix: str) -> str:
        if mode == "prompt":
            return f"{stem}_{suffix}"
        return f"{stem}_{mode}_{suffix}"
