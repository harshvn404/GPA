from pathlib import Path
import os

IGNORED_PARTS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}


class Workspace:
    def __init__(self, root: str | os.PathLike[str] | None = None):
        self.root = Path(root or os.getcwd()).resolve()

    def resolve(self, path: str) -> Path:
        raw = path or "."
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        candidate = candidate.resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise ValueError("path is outside the workspace")
        relative = candidate.relative_to(self.root)
        if self.is_ignored(relative):
            raise ValueError("path is not accessible")
        return candidate

    def relative(self, path: str | os.PathLike[str]) -> str:
        resolved = Path(path).resolve()
        relative = resolved.relative_to(self.root)
        return str(relative) if relative.parts else "."

    def is_ignored(self, path: str | os.PathLike[str]) -> bool:
        parts = Path(path).parts
        if any(part in IGNORED_PARTS for part in parts):
            return True
        return any(part.startswith(".env") for part in parts)
