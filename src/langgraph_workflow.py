from __future__ import annotations

from pathlib import Path

from langgraph.graph import END, START, StateGraph

from .graph_state import ContentBrainState


def build_content_brain_graph(app: dict, base_dir: Path):
    graph = StateGraph(ContentBrainState)

    def route_task(state: ContentBrainState) -> ContentBrainState:
        task = app["router"].route(state["command"])
        return {"task": task}

    def select_skills(state: ContentBrainState) -> ContentBrainState:
        selected_skills = app["selector"].select(state["task"])
        return {"selected_skills": selected_skills}

    def load_context(state: ContentBrainState) -> ContentBrainState:
        task = state["task"]
        draft = app["reader"].read_markdown(base_dir / task.draft_path)
        skill_texts = [
            (str(base_dir / "skills" / skill_name), app["reader"].read_text(base_dir / "skills" / skill_name))
            for skill_name in state["selected_skills"]
        ]

        brand_text = None
        if task.brand:
            brand_path = base_dir / "brands" / f"{task.brand}.md"
            if brand_path.exists():
                brand_text = (str(brand_path), app["reader"].read_text(brand_path))

        return {
            "draft": draft,
            "skill_texts": skill_texts,
            "brand_text": brand_text,
        }

    def build_prompt(state: ContentBrainState) -> ContentBrainState:
        prompt_result = app["builder"].build(
            state["task"],
            state["draft"],
            state["skill_texts"],
            state.get("brand_text"),
        )
        return {
            "prompt_result": prompt_result,
            "loaded_files": prompt_result.loaded_files,
        }

    def export_prompt(state: ContentBrainState) -> ContentBrainState:
        generation_result = app["generator"].execute_prompt_mode(
            state["task"],
            state["prompt_result"],
            base_dir / "outputs",
        )
        return {"generation_result": generation_result}

    def generate_content(state: ContentBrainState) -> ContentBrainState:
        generation_result = app["generator"].execute_generation_mode(
            state["task"],
            state["prompt_result"],
            base_dir / "outputs",
        )
        return {"generation_result": generation_result}

    def route_after_prompt_build(state: ContentBrainState) -> str:
        mode = state["task"].mode
        if mode == "prompt":
            return "prompt"
        return "generate"

    graph.add_node("route_task", route_task)
    graph.add_node("select_skills", select_skills)
    graph.add_node("load_context", load_context)
    graph.add_node("build_prompt", build_prompt)
    graph.add_node("export_prompt", export_prompt)
    graph.add_node("generate_content", generate_content)

    graph.add_edge(START, "route_task")
    graph.add_edge("route_task", "select_skills")
    graph.add_edge("select_skills", "load_context")
    graph.add_edge("load_context", "build_prompt")
    graph.add_conditional_edges(
        "build_prompt",
        route_after_prompt_build,
        {
            "prompt": "export_prompt",
            "generate": "generate_content",
        },
    )
    graph.add_edge("export_prompt", END)
    graph.add_edge("generate_content", END)

    return graph.compile(name="content_brain_agent")
