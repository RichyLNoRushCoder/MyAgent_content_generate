from __future__ import annotations

import re
from pathlib import Path

from .task_schema import LoadedContent


class FileReader:
    def read_markdown(self, path: str | Path) -> LoadedContent:
        file_path = Path(path)
        raw = file_path.read_text(encoding="utf-8")
        lines = raw.splitlines()

        kept_lines: list[str] = []
        removed_lines = 0

        for line in lines:
            if line.strip().startswith("!["):
                removed_lines += 1
                continue
            if line.strip().startswith(">") and len(line.strip()) > 160:
                removed_lines += 1
                continue
            kept_lines.append(line)

        cleaned = "\n".join(kept_lines).strip()
        title = self._extract_title(kept_lines, file_path.stem)
        summary = self._build_summary(cleaned)
        keywords = self._extract_keywords(cleaned)

        return LoadedContent(
            title=title,
            body=cleaned,
            summary=summary,
            keywords=keywords,
            source_path=str(file_path),
            removed_lines=removed_lines,
        )

    def read_text(self, path: str | Path) -> str:
        return Path(path).read_text(encoding="utf-8").strip()

    def _extract_title(self, lines: list[str], fallback: str) -> str:
        for line in lines:
            if line.startswith("#"):
                return line.lstrip("#").strip()
        return fallback

    def _build_summary(self, text: str) -> str:
        plain = re.sub(r"\s+", " ", text)
        return plain[:180].strip()

    def _extract_keywords(self, text: str) -> list[str]:
        candidates = ["AI", "内容运营", "效率", "品牌", "平台", "改写", "prompt"]
        return [word for word in candidates if word.lower() in text.lower()]
