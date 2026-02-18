import tempfile
import unittest
from pathlib import Path

from app.memory import decide_memory_write, write_user_memory


class MemoryDecisionTests(unittest.TestCase):
    def test_high_signal_user_memory_is_accepted(self):
        decision = decide_memory_write("User prefers weekly summaries on Mondays.", "USER")
        self.assertTrue(decision.should_write)
        self.assertEqual(decision.target, "USER")
        self.assertEqual(decision.reason, "high_signal")
        self.assertGreaterEqual(decision.confidence, 0.6)

    def test_sensitive_content_is_rejected(self):
        decision = decide_memory_write("My password is hunter2 and email is test@example.com", "USER")
        self.assertFalse(decision.should_write)
        self.assertEqual(decision.reason, "sensitive_content")
        self.assertEqual(decision.confidence, 0.0)

    def test_write_dedupes_existing_memory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "USER_MEMORY.md"
            first = write_user_memory("User prefers weekly summaries on Mondays.", path)
            second = write_user_memory("User prefers weekly summaries on Mondays.", path)
            self.assertTrue(first)
            self.assertFalse(second)


if __name__ == "__main__":
    unittest.main()

