# Content Brain Agent

`Content Brain Agent` is a LangGraph-based content orchestration backend for an OpenClaw-managed media workflow.

It handles:

- Natural language task parsing
- Prompt vs direct generation routing
- Skill and file selection
- Prompt export and API-backed generation with graceful fallback

The runtime workflow is implemented as a `LangGraph StateGraph`, so the agent can be reused later in an agent page, service, or OpenClaw tool wrapper without reworking the orchestration layer.

## Quick start

```bash
cp .env.example .env
# edit .env and fill DEEPSEEK_API_KEY
python -m src.main "读取 drafts/article_001.md，帮我生成一个小红书风格的 prompt"
python -m src.main "读取 drafts/article_001.md，直接生成小红书版本，口语一点"
```

If `.env` contains `DEEPSEEK_API_KEY`, the agent will use DeepSeek for task routing and direct content generation.
If the key is missing or the request fails, the workflow falls back to heuristic routing or prompt export.

The skill selector is also configured to use DeepSeek by default, so one `DEEPSEEK_API_KEY` is enough for routing, skill selection, and generation.

Outputs are written to:

- `outputs/prompts/`
- `outputs/results/`
- `outputs/reports/`

## Layout

```text
contentbrain/
  drafts/
  skills/
  brands/
  outputs/
  config/
  src/
```

## Workflow

```text
START
  -> route_task
  -> select_skills
  -> load_context
  -> build_prompt
  -> [prompt => export_prompt]
  -> [generate/hybrid => generate_content]
  -> END
```

## GitHub-safe setup

The repository includes:

- `.gitignore` to exclude `.env`, generated outputs, and Python cache files
- `.env.example` as the only environment template that should be committed
