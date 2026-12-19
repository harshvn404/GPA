import unittest

from gpa.schema import validate_answer


class SchemaTests(unittest.TestCase):
    def test_valid_answer(self):
        data, errors = validate_answer('{"answer":"ok","notes":["one"]}')
        self.assertEqual(errors, [])
        self.assertEqual(data["answer"], "ok")

    def test_invalid_json(self):
        data, errors = validate_answer("{not json")
        self.assertIsNone(data)
        self.assertTrue(errors[0].startswith("invalid JSON:"))

    def test_missing_answer(self):
        data, errors = validate_answer('{"notes":["x"]}')
        self.assertIsNone(data)
        self.assertTrue(any("answer" in error for error in errors))

    def test_extra_property(self):
        data, errors = validate_answer('{"answer":"ok","extra":1}')
        self.assertIsNone(data)
        self.assertTrue(errors)


if __name__ == "__main__":
    unittest.main()
