from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.brain_router import BrainRouter
    from src.config_loader import load_config
    from src.env_loader import load_env_file
    from src.exporters.markdown_exporter import MarkdownExporter
    from src.file_reader import FileReader
    from src.generation_router import GenerationRouter
    from src.langgraph_workflow import build_content_brain_graph
    from src.prompt_builder import PromptBuilder
    from src.providers.deepseek_provider import DeepSeekProvider
    from src.providers.openai_compatible_provider import OpenAICompatibleProvider
    from src.skill_selector import SkillSelector
else:
    from .brain_router import BrainRouter
    from .config_loader import load_config
    from .env_loader import load_env_file
    from .exporters.markdown_exporter import MarkdownExporter
    from .file_reader import FileReader
    from .generation_router import GenerationRouter
    from .langgraph_workflow import build_content_brain_graph
    from .prompt_builder import PromptBuilder
    from .providers.deepseek_provider import DeepSeekProvider
    from .providers.openai_compatible_provider import OpenAICompatibleProvider
    from .skill_selector import SkillSelector


def build_app(base_dir: Path) -> dict:
    load_env_file(base_dir / ".env")
    settings = load_config(base_dir / "config" / "settings.yaml")
    providers = load_config(base_dir / "config" / "providers.yaml")

    configured_providers = providers.get("providers", {})

    router_provider_name = settings.get("router_provider_name", providers.get("default_provider", "deepseek"))
    router_provider_config = configured_providers.get(router_provider_name, {})
    router_provider = _build_provider(router_provider_name, router_provider_config) if router_provider_config else None

    selector_provider_name = settings.get("selector_provider_name", router_provider_name)
    selector_provider_config = configured_providers.get(selector_provider_name, {})
    selector_provider = _build_provider(selector_provider_name, selector_provider_config) if selector_provider_config else None

    generation_provider_name = providers.get("default_provider", "deepseek")
    generation_provider_config = configured_providers.get(generation_provider_name, {})
    generation_provider = _build_provider(generation_provider_name, generation_provider_config) if generation_provider_config else None
    if not settings.get("enable_api_generation", True):
        generation_provider = None

    router = BrainRouter(
        default_draft_path=settings.get("default_draft_path", "drafts/article_001.md"),
        default_brand=settings.get("default_brand", "my_brand"),
        default_output_format=settings.get("default_output_format", "markdown"),
        router_provider=settings.get("router_provider", "heuristic"),
        router_model=settings.get("router_model", router_provider_config.get("model", "deepseek-chat")),
        provider=router_provider,
    )
    selector = SkillSelector(
        base_dir / "skills",
        selector_provider=settings.get("selector_provider", "llm"),
        selector_model=settings.get("selector_model", selector_provider_config.get("model", "Qwen/Qwen2.5-3B-Instruct")),
        provider=selector_provider,
    )
    reader = FileReader()
    builder = PromptBuilder(max_context_chars=int(settings.get("max_context_chars", 12000)))
    exporter = MarkdownExporter()

    generator = GenerationRouter(exporter=exporter, provider=generation_provider, provider_name=generation_provider_name)
    graph = build_content_brain_graph(
        {
            "settings": settings,
            "router": router,
            "selector": selector,
            "reader": reader,
            "builder": builder,
            "exporter": exporter,
            "generator": generator,
        },
        base_dir,
    )

    return {
        "settings": settings,
        "router": router,
        "selector": selector,
        "reader": reader,
        "builder": builder,
        "exporter": exporter,
        "generator": generator,
        "graph": graph,
    }


def _build_provider(name: str, config: dict):
    if name == "deepseek":
        return DeepSeekProvider(name, config)
    return OpenAICompatibleProvider(name, config)


def build_graph(base_dir: Path):
    app = build_app(base_dir)
    return app["graph"]


def run(command: str, base_dir: Path) -> dict:
    app = build_app(base_dir)
    state = app["graph"].invoke({"command": command})
    task = state["task"]
    generation_result = state["generation_result"]

    return {
        "task": asdict(task),
        "selected_skills": state.get("selected_skills", []),
        "output": asdict(generation_result),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Content Brain Agent")
    parser.add_argument("command", help="Natural language instruction")
    parser.add_argument("--json", action="store_true", help="Print JSON result")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    result = run(args.command, base_dir)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    output = result["output"]
    print(f"mode_executed: {output['mode_executed']}")
    print(f"output_path: {output['output_path']}")
    print(f"report_path: {output['report_path']}")
    if output.get("prompt_path"):
        print(f"prompt_path: {output['prompt_path']}")
    if output.get("fallback_reason"):
        print(f"fallback_reason: {output['fallback_reason']}")


if __name__ == "__main__":
    main()
