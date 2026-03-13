from __future__ import annotations

from pathlib import Path


class MarkdownExporter:
    def export(self, path: str | Path, content: str) -> str:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")
        return str(output_path)
