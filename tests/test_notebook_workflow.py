import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from notebook_workflow import Workflow, validate_selection


class NotebookWorkflowTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "scripts").mkdir()

    def workflow(self, mode):
        return Workflow(self.root, mode, "fixture", sys.executable, ("sample",))

    def test_review_needs_no_inputs_and_writes_nothing(self):
        result = self.workflow("review").run("sample", "missing.py", inputs=(self.root / "missing",))
        self.assertIsNone(result)
        self.assertFalse((self.root / "outputs").exists())
        validate_selection("review", ("unknown",))
        validate_selection("full", ("data", "baselines", "original-graphsage"))
        for mode, stages in (("smoke", ("e4",)), ("full", ("data", "e4")), ("resume", ("e2", "e5"))):
            with self.subTest(mode=mode, stages=stages), self.assertRaises(ValueError):
                validate_selection(mode, stages)

    def test_frozen_scoring_is_blocked(self):
        (self.root / "scripts/final_evaluation.py").touch()
        with self.assertRaisesRegex(ValueError, "held-out"):
            self.workflow("full").run("sample", "./final_evaluation.py")

    def test_resume_verifies_request_and_artifact(self):
        source = self.root / "scripts/fixture.py"
        source.write_text(
            "import sys\nfrom pathlib import Path\n"
            "output = Path(sys.argv[-1])\noutput.mkdir()\n"
            "(output / 'result').write_text('recorded')\n", encoding="utf-8"
        )
        input_path = self.root / "input.txt"
        input_path.write_text("original", encoding="utf-8")
        args = ("sample", source.name)
        inputs = (input_path,)
        output = self.workflow("full").run(*args, inputs=inputs)
        self.assertEqual(self.workflow("resume").run(*args, inputs=inputs), output)
        input_path.write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Input, configuration or source changed"):
            self.workflow("resume").run(*args, inputs=inputs)
        input_path.write_text("original", encoding="utf-8")
        (output / "result").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Artifact changed"):
            self.workflow("resume").run(*args, inputs=inputs)
