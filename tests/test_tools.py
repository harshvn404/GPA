import json
import tempfile
import unittest
from pathlib import Path

from gpa.tools import build_default_tools


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "hello.txt").write_text("hello world\n", encoding="utf-8")
        (self.root / "notes").mkdir()
        (self.root / "notes" / "data.md").write_text(
            "secret needle here", encoding="utf-8"
        )
        (self.root / ".env.local").write_text("TOKEN=abc", encoding="utf-8")
        self.tools = build_default_tools(root=self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_registers_default_tools(self):
        schemas = self.tools.schemas()
        names = {schema["function"]["name"] for schema in schemas}
        self.assertEqual(
            names,
            {
                "list_directory",
                "read_file",
                "search_files",
                "grep",
                "write_file",
                "edit_file",
                "run_command",
                "echo",
            },
        )

    def test_tool_definitions_cover_usage_parameters_output_and_failures(self):
        for schema in self.tools.schemas():
            function = schema["function"]
            description = function["description"]
            for heading in (
                "When to use:",
                "Parameters:",
                "Output:",
                "If the call fails:",
            ):
                self.assertIn(heading, description, function["name"])
            self.assertIn("truncated", description, function["name"])
            for name, parameter in function["parameters"]["properties"].items():
                self.assertTrue(parameter.get("description"), f"{function['name']}.{name}")

    def test_list_directory(self):
        raw = self.tools.execute("list_directory", {"path": "."})
        data = json.loads(raw)
        names = {entry["name"] for entry in data["entries"]}
        self.assertIn("hello.txt", names)
        self.assertIn("notes", names)
        self.assertNotIn(".env.local", names)

    def test_read_file(self):
        raw = self.tools.execute("read_file", {"path": "hello.txt"})
        data = json.loads(raw)
        self.assertEqual(data["content"], "hello world\n")
        self.assertFalse(data["truncated"])

    def test_read_file_blocks_env(self):
        with self.assertRaises(ValueError):
            self.tools.execute("read_file", {"path": ".env.local"})

    def test_search_files(self):
        raw = self.tools.execute("search_files", {"query": "needle"})
        data = json.loads(raw)
        self.assertTrue(data["results"])
        self.assertEqual(data["results"][0]["path"], "notes/data.md")

    def test_grep_returns_matching_lines(self):
        (self.root / "notes" / "code.py").write_text(
            "def alpha():\n    return 1\n\ndef beta():\n    return 2\n",
            encoding="utf-8",
        )
        raw = self.tools.execute("grep", {"pattern": r"def \w+", "path": "notes"})
        data = json.loads(raw)
        self.assertFalse(data["truncated"])
        self.assertEqual(
            [(item["path"], item["line"], item["text"]) for item in data["matches"]],
            [
                ("notes/code.py", 1, "def alpha():"),
                ("notes/code.py", 4, "def beta():"),
            ],
        )

    def test_grep_glob_and_case_insensitive(self):
        (self.root / "notes" / "code.py").write_text("Needle\n", encoding="utf-8")
        (self.root / "notes" / "other.txt").write_text("needle\n", encoding="utf-8")
        raw = self.tools.execute(
            "grep",
            {
                "pattern": "needle",
                "glob": "*.py",
                "case_insensitive": True,
            },
        )
        data = json.loads(raw)
        self.assertEqual([item["path"] for item in data["matches"]], ["notes/code.py"])

    def test_grep_recursive_glob(self):
        (self.root / "notes" / "code.py").write_text("needle\n", encoding="utf-8")
        (self.root / "notes" / "nested").mkdir()
        (self.root / "notes" / "nested" / "deep.py").write_text(
            "needle\n", encoding="utf-8"
        )
        (self.root / "root.py").write_text("needle\n", encoding="utf-8")

        nested = json.loads(
            self.tools.execute("grep", {"pattern": "needle", "glob": "notes/**/*.py"})
        )
        self.assertEqual(
            [item["path"] for item in nested["matches"]],
            ["notes/code.py", "notes/nested/deep.py"],
        )

        direct = json.loads(
            self.tools.execute("grep", {"pattern": "needle", "glob": "notes/*.py"})
        )
        self.assertEqual(
            [item["path"] for item in direct["matches"]], ["notes/code.py"]
        )

    def test_grep_does_not_duplicate_symlink_targets(self):
        (self.root / "alias.txt").symlink_to(self.root / "hello.txt")
        data = json.loads(self.tools.execute("grep", {"pattern": "hello world"}))
        self.assertEqual([item["path"] for item in data["matches"]], ["hello.txt"])

    def test_grep_files_with_matches(self):
        (self.root / "notes" / "code.py").write_text(
            "needle\nneedle\n", encoding="utf-8"
        )
        raw = self.tools.execute(
            "grep",
            {"pattern": "needle", "output_mode": "files_with_matches"},
        )
        data = json.loads(raw)
        paths = [item["path"] for item in data["matches"]]
        self.assertEqual(paths, ["notes/code.py", "notes/data.md"])

    def test_grep_single_file_and_limits(self):
        (self.root / "many.txt").write_text("hit\nhit\nhit\n", encoding="utf-8")
        raw = self.tools.execute(
            "grep",
            {"pattern": "hit", "path": "many.txt", "max_results": 2},
        )
        data = json.loads(raw)
        self.assertEqual(len(data["matches"]), 2)
        self.assertTrue(data["truncated"])

        exact = json.loads(
            self.tools.execute(
                "grep",
                {"pattern": "hit", "path": "many.txt", "max_results": 3},
            )
        )
        self.assertEqual(len(exact["matches"]), 3)
        self.assertFalse(exact["truncated"])

    def test_grep_skips_env_files_and_rejects_invalid_pattern(self):
        (self.root / ".env.local").write_text("TOKEN=needle", encoding="utf-8")
        raw = self.tools.execute("grep", {"pattern": "TOKEN"})
        data = json.loads(raw)
        self.assertEqual(data["matches"], [])
        with self.assertRaises(ValueError):
            self.tools.execute("grep", {"path": ".env.local", "pattern": "TOKEN"})
        with self.assertRaises(ValueError):
            self.tools.execute("grep", {"pattern": "("})
        with self.assertRaises(ValueError):
            self.tools.execute("grep", {"pattern": "needle", "path": ".."})

    def test_missing_required_argument(self):
        with self.assertRaises(ValueError):
            self.tools.execute("read_file", {})

    def test_write_and_edit_file(self):
        write = self.tools.execute(
            "write_file", {"path": "notes/new.txt", "content": "hello\n"}
        )
        self.assertIn("new.txt", json.loads(write)["path"])
        edit = self.tools.execute(
            "edit_file",
            {"path": "notes/new.txt", "old_text": "hello", "new_text": "hello world"},
        )
        self.assertEqual(json.loads(edit)["replacements"], 1)
        data = json.loads(self.tools.execute("read_file", {"path": "notes/new.txt"}))
        self.assertEqual(data["content"], "hello world\n")

    def test_run_command(self):
        raw = self.tools.execute("run_command", {"command": "echo hello-from-test"})
        data = json.loads(raw)
        self.assertEqual(data["exit_code"], 0)
        self.assertIn("hello-from-test", data["output"])


if __name__ == "__main__":
    unittest.main()
