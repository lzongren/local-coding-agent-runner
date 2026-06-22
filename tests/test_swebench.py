import tempfile
import unittest
from pathlib import Path

from local_coding_agent_runner.swebench import validate_predictions


class SwebenchTests(unittest.TestCase):
    def test_validate_predictions_accepts_required_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.jsonl"
            path.write_text(
                '{"instance_id":"repo__name-1","model_name_or_path":"model","model_patch":"diff --git a/x b/x\\n"}\n',
                encoding="utf-8",
            )
            self.assertEqual(validate_predictions(path), [])

    def test_validate_predictions_reports_missing_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.jsonl"
            path.write_text('{"instance_id":"repo__name-1"}\n', encoding="utf-8")
            errors = validate_predictions(path)
        self.assertTrue(any("missing model_patch" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
