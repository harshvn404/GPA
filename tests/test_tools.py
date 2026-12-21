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
                "write_file",
                "edit_file",
                "run_command",
                "echo",
            },
        )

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
