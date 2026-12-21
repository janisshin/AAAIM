"""Software-only regression tests for archival verification safeguards."""

import hashlib
from pathlib import Path, PurePosixPath
import unittest
from unittest.mock import patch

from archival_claims import score_claim
import verify_archival as archive


class ArchivalVerificationTests(unittest.TestCase):
    def test_manifest_paths_cannot_leave_root(self):
        with self.assertRaisesRegex(ValueError, "Invalid archived relative path"):
            archive.confined(Path.cwd(), "../outside")

    def test_git_checkout_conversion_requires_exact_historical_blob(self):
        blob = b'{"one": 1}\n'
        expected = hashlib.sha256(blob).hexdigest()
        entry = PurePosixPath("record.json")
        with patch.object(archive, "git", return_value=blob) as git:
            with patch.object(Path, "read_bytes", return_value=blob.replace(b"\n", b"\r\n")):
                archive.verify_public_digest(Path.cwd(), "abc123", entry, expected)
            git.assert_called_once_with(Path.cwd(), "show", "abc123:record.json")
            with patch.object(Path, "read_bytes", return_value=b'{"one": 2}\r\n'):
                with self.assertRaisesRegex(ValueError, "Public file checksum differs"):
                    archive.verify_public_digest(Path.cwd(), "abc123", entry, expected)
            with patch.object(Path, "read_bytes", return_value=blob.replace(b"\n", b"\r\n")):
                with self.assertRaisesRegex(ValueError, "Public file checksum differs"):
                    archive.verify_public_digest(Path.cwd(), "abc123", entry, "0" * 64)

    def test_lineage_checks_ancestry_without_consulting_branch_name(self):
        revision = "a" * 40
        history = [{"sha": str(n).zfill(40)} for n in range(26)]
        case = Path.cwd()

        def git(repo, command, *args):
            if command == "rev-parse":
                self.assertEqual(args, ("HEAD",))
                return revision.encode()
            self.assertEqual(command, "merge-base")
            self.assertEqual(args[1], revision)
            return args[0].encode()

        with patch.object(archive, "git", side_effect=git) as mocked:
            with patch.object(archive, "read", return_value={"local_git_snapshot": {"case_commits": history}}):
                self.assertEqual(archive.verify_git(case, case), revision)
            self.assertEqual(mocked.call_count, 28)

    def test_archive_supplement_fails_closed_on_changed_manifest(self):
        with patch.object(archive, "sha", return_value="0" * 64):
            with patch.object(archive, "read") as read:
                with self.assertRaisesRegex(ValueError, "support manifest checksum differs"):
                    archive.verify_supplement(Path.cwd())
                read.assert_not_called()

    def test_claim_uses_frozen_denominator_and_rejects_changed_numerator(self):
        definition = {"v": [18, 27], "den": 27, "kind": "ratio"}

        def proportion(n, d):
            return {"percent": 100 * n / d}

        self.assertEqual(score_claim(definition, {"numerator": 18, "denominator": 27, "percent": 66.6667},
                                     {}, proportion, None), (18, 27, "18/27 (66.67%)"))
        with self.assertRaisesRegex(ValueError, "numerator or denominator differs"):
            score_claim(definition, {"numerator": 17, "denominator": 27, "percent": 66.6667},
                        {}, proportion, None)


if __name__ == "__main__":
    unittest.main()
