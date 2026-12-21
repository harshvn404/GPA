import os
import subprocess
from pathlib import Path

from gpa.tools.base import Tool, ToolRegistry
from gpa.tools.paths import Workspace

MAX_LIST_ENTRIES = 200
MAX_FILE_CHARS = 8000
MAX_SEARCH_RESULTS = 50
MAX_SEARCH_FILE_BYTES = 200_000
SNIPPET_CHARS = 160
MAX_WRITE_CHARS = 200_000
MAX_COMMAND_OUTPUT_CHARS = 8000
DEFAULT_COMMAND_TIMEOUT = 30
MAX_COMMAND_TIMEOUT = 120


def _bounded_int(value: object, default: int, maximum: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    return max(1, min(number, maximum))


class ListDirectoryTool(Tool):
    def __init__(self, workspace: Workspace):
        self.workspace = workspace
        super().__init__(
            name="list_directory",
            description="List files and directories inside the workspace.",
            parameters={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "path": {"type": "string", "description": "Directory path, relative to the workspace."},
                    "max_entries": {"type": "integer", "description": "Maximum number of entries to return."},
                },
                "required": [],
            },
            fn=self._list_directory,
        )

    def _list_directory(self, path: str = ".", max_entries: int = MAX_LIST_ENTRIES) -> dict:
        directory = self.workspace.resolve(path)
        if not directory.exists():
            raise ValueError("directory does not exist")
        if not directory.is_dir():
            raise ValueError("path is not a directory")
        limit = _bounded_int(max_entries, MAX_LIST_ENTRIES, MAX_LIST_ENTRIES)
        entries = []
        truncated = False
        for child in sorted(directory.iterdir(), key=lambda item: item.name.lower()):
            relative = self.workspace.relative(child)
            if self.workspace.is_ignored(relative):
                continue
            is_directory = child.is_dir()
            entry = {
                "name": child.name,
                "path": relative,
                "type": "directory" if is_directory else "file",
            }
            if not is_directory and child.is_file():
                entry["size"] = child.stat().st_size
            entries.append(entry)
            if len(entries) >= limit:
                truncated = True
                break
        return {
            "path": self.workspace.relative(directory),
            "truncated": truncated,
            "entries": entries,
        }


class ReadFileTool(Tool):
    def __init__(self, workspace: Workspace):
        self.workspace = workspace
        super().__init__(
            name="read_file",
            description="Read text from a file inside the workspace. Returns JSON with the file content.",
            parameters={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "path": {"type": "string", "description": "File path, relative to the workspace."},
                    "max_chars": {"type": "integer", "description": "Maximum number of characters to return."},
                },
                "required": ["path"],
            },
            fn=self._read_file,
        )

    def _read_file(self, path: str, max_chars: int = MAX_FILE_CHARS) -> dict:
        file_path = self.workspace.resolve(path)
        if not file_path.exists():
            raise ValueError("file does not exist")
        if not file_path.is_file():
            raise ValueError("path is not a file")
        limit = _bounded_int(max_chars, MAX_FILE_CHARS, MAX_FILE_CHARS)
        text = file_path.read_text(encoding="utf-8", errors="replace")
        return {
            "path": self.workspace.relative(file_path),
            "truncated": len(text) > limit,
            "content": text[:limit],
        }


class SearchFilesTool(Tool):
    def __init__(self, workspace: Workspace):
        self.workspace = workspace
        super().__init__(
            name="search_files",
            description="Search file names and text content inside the workspace.",
            parameters={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "query": {"type": "string", "description": "Text to search for."},
                    "path": {"type": "string", "description": "Directory to search, relative to the workspace."},
                    "max_results": {"type": "integer", "description": "Maximum number of results to return."},
                },
                "required": ["query"],
            },
            fn=self._search_files,
        )

    def _search_files(
        self,
        query: str,
        path: str = ".",
        max_results: int = MAX_SEARCH_RESULTS,
    ) -> dict:
        if not query:
            raise ValueError("query must not be empty")
        root = self.workspace.resolve(path)
        if not root.exists():
            raise ValueError("directory does not exist")
        if not root.is_dir():
            raise ValueError("path is not a directory")
        limit = _bounded_int(max_results, MAX_SEARCH_RESULTS, MAX_SEARCH_RESULTS)
        needle = query.lower()
        results = []
        truncated = False
        for dirpath, dirnames, filenames in os.walk(root):
            dir_relative = self.workspace.relative(dirpath)
            dirnames[:] = [
                name
                for name in dirnames
                if not self.workspace.is_ignored(
                    Path(name) if dir_relative == "." else Path(dir_relative) / name
                )
            ]
            for filename in filenames:
                candidate = Path(dirpath) / filename
                relative = self.workspace.relative(candidate)
                if self.workspace.is_ignored(relative):
                    continue
                if needle in filename.lower():
                    results.append({"path": relative, "match": "name"})
                    if len(results) >= limit:
                        truncated = True
                        break
                if not candidate.is_file() or candidate.stat().st_size > MAX_SEARCH_FILE_BYTES:
                    continue
                try:
                    text = candidate.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                index = text.lower().find(needle)
                if index == -1:
                    continue
                start = max(0, index - SNIPPET_CHARS // 2)
                end = min(len(text), index + len(query) + SNIPPET_CHARS // 2)
                results.append(
                    {
                        "path": relative,
                        "match": "content",
                        "snippet": text[start:end].replace("\n", " ").strip(),
                    }
                )
                if len(results) >= limit:
                    truncated = True
                    break
            if truncated:
                break
        return {
            "query": query,
            "path": self.workspace.relative(root),
            "truncated": truncated,
            "results": results,
        }


class WriteFileTool(Tool):
    def __init__(self, workspace: Workspace):
        self.workspace = workspace
        super().__init__(
            name="write_file",
            description="Write text to a file inside the workspace. Creates parent directories when needed.",
            parameters={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "path": {"type": "string", "description": "File path, relative to the workspace."},
                    "content": {"type": "string", "description": "Full file content to write."},
                },
                "required": ["path", "content"],
            },
            fn=self._write_file,
        )

    def _write_file(self, path: str, content: str) -> dict:
        if len(content) > MAX_WRITE_CHARS:
            raise ValueError(f"content is too large (max {MAX_WRITE_CHARS} characters)")
        file_path = self.workspace.resolve(path)
        if file_path.exists() and not file_path.is_file():
            raise ValueError("path is not a file")
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")
        return {
            "path": self.workspace.relative(file_path),
            "bytes_written": len(content.encode("utf-8")),
        }


class EditFileTool(Tool):
    def __init__(self, workspace: Workspace):
        self.workspace = workspace
        super().__init__(
            name="edit_file",
            description="Replace exact text in an existing workspace file.",
            parameters={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "path": {"type": "string", "description": "File path, relative to the workspace."},
                    "old_text": {"type": "string", "description": "Exact text to replace."},
                    "new_text": {"type": "string", "description": "Replacement text."},
                    "replace_all": {"type": "boolean", "description": "Replace all matches. Default false."},
                },
                "required": ["path", "old_text", "new_text"],
            },
            fn=self._edit_file,
        )

    def _edit_file(self, path: str, old_text: str, new_text: str, replace_all: bool = False) -> dict:
        file_path = self.workspace.resolve(path)
        if not file_path.exists() or not file_path.is_file():
            raise ValueError("file does not exist")
        if old_text == "":
            raise ValueError("old_text must not be empty")
        text = file_path.read_text(encoding="utf-8", errors="replace")
        count = text.count(old_text)
        if count == 0:
            raise ValueError("old_text not found")
        if not replace_all and count != 1:
            raise ValueError("old_text matches multiple locations; set replace_all or provide more context")
        updated = text.replace(old_text, new_text) if replace_all else text.replace(old_text, new_text, 1)
        if len(updated) > MAX_WRITE_CHARS:
            raise ValueError(f"updated content is too large (max {MAX_WRITE_CHARS} characters)")
        file_path.write_text(updated, encoding="utf-8")
        return {
            "path": self.workspace.relative(file_path),
            "replacements": count if replace_all else 1,
        }


class RunCommandTool(Tool):
    def __init__(self, workspace: Workspace):
        self.workspace = workspace
        super().__init__(
            name="run_command",
            description="Run a shell command inside the workspace. Use for tests, builds, and coding tasks.",
            parameters={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run."},
                    "timeout_seconds": {"type": "integer", "description": "Timeout in seconds (max 120)."},
                },
                "required": ["command"],
            },
            fn=self._run_command,
        )

    def _run_command(self, command: str, timeout_seconds: int = DEFAULT_COMMAND_TIMEOUT) -> dict:
        command = command.strip()
        if not command:
            raise ValueError("command must not be empty")
        timeout = max(1, min(int(timeout_seconds), MAX_COMMAND_TIMEOUT))
        try:
            completed = subprocess.run(
                command,
                cwd=self.workspace.root,
                shell=True,
                text=True,
                capture_output=True,
                timeout=timeout,
                env=os.environ.copy(),
            )
        except subprocess.TimeoutExpired as exc:
            output = (exc.stdout or "") + (exc.stderr or "")
            return {
                "command": command,
                "exit_code": None,
                "timed_out": True,
                "truncated": len(output) > MAX_COMMAND_OUTPUT_CHARS,
                "output": output[:MAX_COMMAND_OUTPUT_CHARS],
            }
        output = (completed.stdout or "") + (completed.stderr or "")
        return {
            "command": command,
            "exit_code": completed.returncode,
            "timed_out": False,
            "truncated": len(output) > MAX_COMMAND_OUTPUT_CHARS,
            "output": output[:MAX_COMMAND_OUTPUT_CHARS],
        }


class EchoTool(Tool):
    def __init__(self):
        super().__init__(
            name="echo",
            description="Return the supplied text. Useful for checking the tool loop.",
            parameters={
                "type": "object",
                "additionalProperties": False,
                "properties": {"text": {"type": "string", "description": "Text to return."}},
                "required": ["text"],
            },
            fn=self._echo,
        )

    def _echo(self, text: str) -> str:
        return text


def build_default_tools(root: str | os.PathLike[str] | None = None) -> ToolRegistry:
    workspace = Workspace(root)
    registry = ToolRegistry()
    registry.register(ListDirectoryTool(workspace))
    registry.register(ReadFileTool(workspace))
    registry.register(SearchFilesTool(workspace))
    registry.register(WriteFileTool(workspace))
    registry.register(EditFileTool(workspace))
    registry.register(RunCommandTool(workspace))
    registry.register(EchoTool())
    return registry
