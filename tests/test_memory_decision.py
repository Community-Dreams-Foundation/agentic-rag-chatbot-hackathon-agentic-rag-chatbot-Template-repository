import tempfile
import unittest
from pathlib import Path

from app.memory import decide_memory_write, read_memory_entries, write_user_memory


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

    def test_phone_number_is_rejected(self):
        decision = decide_memory_write("Reach me at 415-555-1212 for updates.", "USER")
        self.assertFalse(decision.should_write)
        self.assertEqual(decision.reason, "sensitive_content")

    def test_write_dedupes_existing_memory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "USER_MEMORY.md"
            first = write_user_memory("User prefers weekly summaries on Mondays.", path)
            second = write_user_memory("User prefers weekly summaries on Mondays.", path)
            self.assertTrue(first)
            self.assertFalse(second)

    def test_low_signal_statement_is_rejected(self):
        decision = decide_memory_write("ok", "USER")
        self.assertFalse(decision.should_write)
        self.assertIn(decision.reason, {"too_short", "low_signal"})

    def test_company_workflow_learning_is_accepted(self):
        decision = decide_memory_write(
            "Recurring workflow bottleneck appears in scanned PDF processing.",
            "COMPANY",
        )
        self.assertTrue(decision.should_write)
        self.assertEqual(decision.target, "COMPANY")

    def test_read_memory_entries_returns_bullets_only(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "USER_MEMORY.md"
            path.write_text(
                "# USER MEMORY\n\n- [2026-02-18] User prefers weekly summaries.\nnot an entry\n",
                encoding="utf-8",
            )
            entries = read_memory_entries(path)
            self.assertEqual(len(entries), 1)
            self.assertTrue(entries[0].startswith("- [2026-02-18]"))


if __name__ == "__main__":
    unittest.main()
