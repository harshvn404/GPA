import os
import re
import subprocess
from pathlib import Path

from gpa.tools.base import Tool, ToolRegistry
from gpa.tools.paths import Workspace

MAX_LIST_ENTRIES = 200
MAX_FILE_CHARS = 8000
MAX_SEARCH_RESULTS = 50
MAX_SEARCH_FILE_BYTES = 200_000
SNIPPET_CHARS = 160
MAX_GREP_RESULTS = 100
MAX_GREP_LINE_CHARS = 500
MAX_GREP_PATTERN_CHARS = 1000
GREP_OUTPUT_MODES = {"content", "files_with_matches"}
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


class GrepTool(Tool):
    def __init__(self, workspace: Workspace):
        self.workspace = workspace
        super().__init__(
            name="grep",
            description=(
                "Search file contents inside the workspace with a regular expression. "
                "Returns matching lines with file paths and line numbers."
            ),
            parameters={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regular expression to search for.",
                    },
                    "path": {
                        "type": "string",
                        "description": "File or directory to search, relative to the workspace.",
                    },
                    "glob": {
                        "type": "string",
                        "description": "Only search files matching this glob, for example '*.py' or '**/*.ts'.",
                    },
                    "case_insensitive": {
                        "type": "boolean",
                        "description": "Match without regard to case. Default false.",
                    },
                    "output_mode": {
                        "type": "string",
                        "description": "Either 'content' for matching lines or 'files_with_matches' for file paths. Default 'content'.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of matches to return.",
                    },
                },
                "required": ["pattern"],
            },
            fn=self._grep,
        )

    def _grep(
        self,
        pattern: str,
        path: str = ".",
        glob: str | None = None,
        case_insensitive: bool = False,
        output_mode: str = "content",
        max_results: int = MAX_GREP_RESULTS,
    ) -> dict:
        """Search workspace files for lines that match a regular expression."""
        # Reject inputs that cannot produce a useful search.
        if not pattern:
            raise ValueError("pattern must not be empty")
        if len(pattern) > MAX_GREP_PATTERN_CHARS:
            raise ValueError(f"pattern is too long (max {MAX_GREP_PATTERN_CHARS} characters)")
        if output_mode not in GREP_OUTPUT_MODES:
            raise ValueError("output_mode must be 'content' or 'files_with_matches'")

        # Compile the pattern once so every line is checked against the same expression.
        flags = re.IGNORECASE if case_insensitive else 0
        try:
            regex = re.compile(pattern, flags)
        except re.error as exc:
            raise ValueError(f"invalid pattern: {exc}") from exc

        # resolve() keeps the search inside the workspace and blocks ignored paths.
        target = self.workspace.resolve(path)
        if not target.exists():
            raise ValueError("path does not exist")
        if not target.is_file() and not target.is_dir():
            raise ValueError("path is not a file or directory")

        # Keep the requested limit between 1 and MAX_GREP_RESULTS.
        limit = _bounded_int(max_results, MAX_GREP_RESULTS, MAX_GREP_RESULTS)
        matches: list[dict] = []
        # Files already reported when output_mode is "files_with_matches".
        seen_files: set[str] = set()
        truncated = False

        for candidate in self._iter_files(target):
            relative = self._display_path(candidate)
            # Skip files whose names do not match the optional glob filter.
            if glob and not self._matches_glob(relative, candidate.name, glob):
                continue
            # Binary files are not useful as line-by-line text matches.
            if self._is_binary(candidate):
                continue
            try:
                with candidate.open("r", encoding="utf-8", errors="replace") as handle:
                    # Line numbers start at 1, matching what editors show.
                    for line_number, line in enumerate(handle, start=1):
                        text = line.rstrip("\r\n")
                        if regex.search(text) is None:
                            continue

                        if output_mode == "files_with_matches":
                            # Report each matching file only once.
                            if relative in seen_files:
                                continue
                            # One more matching file exists beyond the limit.
                            if len(matches) >= limit:
                                truncated = True
                                break
                            seen_files.add(relative)
                            matches.append({"path": relative})
                            continue

                        # One more matching line exists beyond the limit.
                        if len(matches) >= limit:
                            truncated = True
                            break
                        item = {
                            "path": relative,
                            "line": line_number,
                            "text": text[:MAX_GREP_LINE_CHARS],
                        }
                        # Mark lines that were shortened to fit the output limit.
                        if len(text) > MAX_GREP_LINE_CHARS:
                            item["line_truncated"] = True
                        matches.append(item)
            except OSError:
                # A file that cannot be opened is skipped rather than failing the search.
                continue
            if truncated:
                break

        return {
            "pattern": pattern,
            "path": self.workspace.relative(target),
            "output_mode": output_mode,
            "truncated": truncated,
            "matches": matches,
        }

    def _iter_files(self, target: Path):
        """Yield the files under target that grep is allowed to read."""
        # The caller named one file directly, so a symlink to that file is allowed.
        if target.is_file():
            if self._is_searchable_file(target, allow_symlink=True):
                yield target
            return

        for dirpath, dirnames, filenames in os.walk(target):
            dir_relative = self._display_path(Path(dirpath))
            # Changing dirnames in place tells os.walk which subdirectories to skip.
            # Ignored directories and symlinked directories are left out.
            dirnames[:] = sorted(
                name
                for name in dirnames
                if not self.workspace.is_ignored(
                    Path(name) if dir_relative == "." else Path(dir_relative) / name
                )
                and not (Path(dirpath) / name).is_symlink()
            )
            # Sort filenames so results come back in a stable order.
            for filename in sorted(filenames):
                candidate = Path(dirpath) / filename
                # Skip symlinked files while walking, so a linked file is not listed twice.
                if self._is_searchable_file(candidate, allow_symlink=False):
                    yield candidate

    def _display_path(self, path: Path) -> str:
        """Return the path relative to the workspace, keeping the name as it appears on disk."""
        try:
            # Do not resolve symlinks here, so the displayed path stays the path that was found.
            relative = path.relative_to(self.workspace.root)
        except ValueError:
            return self.workspace.relative(path)
        return str(relative) if relative.parts else "."

    def _is_searchable_file(self, candidate: Path, allow_symlink: bool) -> bool:
        """Return True when this file may be searched."""
        # During a directory walk, symlinked files are skipped.
        if candidate.is_symlink() and not allow_symlink:
            return False
        # Block ignored names such as .env files, using the path as written.
        if self.workspace.is_ignored(self._display_path(candidate)):
            return False
        try:
            # Follow the symlink to see where the file actually lives.
            resolved = candidate.resolve()
        except OSError:
            return False
        # Refuse files whose real location is outside the workspace.
        if resolved != self.workspace.root and self.workspace.root not in resolved.parents:
            return False
        try:
            resolved_relative = resolved.relative_to(self.workspace.root)
        except ValueError:
            return False
        # A symlink can point at an ignored file inside the workspace, such as .env.
        if self.workspace.is_ignored(resolved_relative):
            return False
        return resolved.is_file()

    def _matches_glob(self, relative: str, filename: str, glob: str) -> bool:
        """Return True when the file matches the glob pattern."""
        # Accept Windows-style separators and a leading "./".
        normalized = glob.replace("\\", "/").removeprefix("./")
        # A glob with a slash is matched against the full relative path.
        # A glob without a slash is matched against the file name only.
        subject = relative if "/" in normalized else filename
        try:
            expression = re.compile(self._glob_to_regex(normalized))
        except re.error as exc:
            raise ValueError(f"invalid glob: {exc}") from exc
        return expression.fullmatch(subject) is not None

    def _glob_to_regex(self, pattern: str) -> str:
        """Translate a glob pattern into a regular expression."""
        parts: list[str] = []
        index = 0
        while index < len(pattern):
            if pattern.startswith("**/", index):
                # "**/" matches zero or more directories, including none.
                parts.append("(?:.*/)?")
                index += 3
            elif pattern.startswith("**", index):
                # "**" matches any characters, including directory separators.
                parts.append(".*")
                index += 2
            elif pattern[index] == "*":
                # "*" matches any characters within one path segment.
                parts.append("[^/]*")
                index += 1
            elif pattern[index] == "?":
                # "?" matches one character within one path segment.
                parts.append("[^/]")
                index += 1
            elif pattern[index] == "[":
                # "[...]" matches one character from the listed set.
                end = pattern.find("]", index + 1)
                if end == -1:
                    # An unclosed "[" is treated as a literal character.
                    parts.append(re.escape("["))
                    index += 1
                    continue
                content = pattern[index + 1 : end]
                # Glob uses "!" for a negated set; regular expressions use "^".
                if content.startswith("!"):
                    content = "^" + content[1:]
                parts.append("[" + content + "]")
                index = end + 1
            else:
                # Ordinary characters must match themselves exactly.
                parts.append(re.escape(pattern[index]))
                index += 1
        return "".join(parts)

    def _is_binary(self, candidate: Path) -> bool:
        """Return True when the file looks binary or cannot be read."""
        try:
            with candidate.open("rb") as handle:
                # Only the beginning of the file is checked.
                chunk = handle.read(8192)
        except OSError:
            # Treat an unreadable file as binary so the search skips it.
            return True
        # A null byte is a common sign that the file is not text.
        return b"\x00" in chunk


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
    registry.register(GrepTool(workspace))
    registry.register(WriteFileTool(workspace))
    registry.register(EditFileTool(workspace))
    registry.register(RunCommandTool(workspace))
    registry.register(EchoTool())
    return registry
