"""Small negative controls without modifying a local model or requiring a download."""

import hashlib
from pathlib import Path
import tempfile
import unittest

from verify import BUFFER_SIZE, MANIFEST, bounded, manifest, verify_file


class VerifyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "fixture"

    def test_wrong_revision_and_oversized_manifest(self):
        revision = manifest()["revision"].encode("ascii")
        self.path.write_bytes(bounded(MANIFEST, 8192).replace(revision, b"0" * 40))
        with self.assertRaisesRegex(ValueError, "changed model manifest"):
            manifest(self.path)
        self.path.write_bytes(b" " * 8193)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            manifest(self.path)

    def test_missing_truncated_extra_and_changed_tail(self):
        data = b"a" * BUFFER_SIZE + b"b"
        entry = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        with self.assertRaisesRegex(ValueError, "missing"):
            verify_file(self.path, entry)
        self.path.write_bytes(data)
        verify_file(self.path, entry)
        for wrong in (data[:-1], data + b"c"):
            self.path.write_bytes(wrong)
            with self.assertRaisesRegex(ValueError, "length"):
                verify_file(self.path, entry)
        self.path.write_bytes(data[:-1] + b"c")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verify_file(self.path, entry)


if __name__ == "__main__":
    unittest.main()
