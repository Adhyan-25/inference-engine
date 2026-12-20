"""Read-only checks of the frozen local arrays, using temporary copies for failures."""

from pathlib import Path
import shutil
import struct
import tempfile
import unittest

from anchors import Anchors, OUTPUT


class AnchorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.directory = self.root / "stored"
        (self.directory / "chat").mkdir(parents=True)
        shutil.copyfile(OUTPUT / "stored/index.json", self.directory / "index.json")

    def test_single_file_and_wrong_row(self):
        key = "chat/b12.k_store.f32"
        original = (OUTPUT / "stored" / key).read_bytes()
        (self.directory / key).write_bytes(original)
        reader = Anchors(root=self.root)
        values = reader.row("chat", "b12.k_store", 29)
        self.assertEqual(tuple(values), struct.unpack_from("<128f", original, 29 * 128 * 4))
        for position in (-1, 30):
            with self.assertRaises(IndexError):
                reader.row("chat", "b12.k_store", position)
        with self.assertRaises(KeyError):
            reader.row("chat", "logits", 28)
        with self.assertRaises(FileNotFoundError):
            reader.row("chat", "b12.v_store", 29)

    def test_wrong_precision_and_changed_array(self):
        reader = Anchors(root=self.root)
        key = "chat/b0.q.f32"
        original = (OUTPUT / "stored" / key).read_bytes()
        for bad in (original[:-1], original + b"x", bytes([original[0] ^ 1]) + original[1:]):
            (self.directory / key).write_bytes(bad)
            with self.assertRaises(ValueError):
                reader.row("chat", "b0.q", 29)
        shutil.copyfile(OUTPUT / "source/index.json", self.directory / "index.json")
        with self.assertRaises(ValueError):
            Anchors(root=self.root)

    def test_logits_positions_and_splits(self):
        reader = Anchors()
        self.assertEqual(reader.cases["chat"]["split"], "held_out")
        self.assertEqual(reader.cases["uneven"]["split"], "calibration")
        self.assertEqual(reader.cases["raw"]["ids"], [9707])
        for position, winner in ((8, 13), (16, 3555)):
            row = reader.row("uneven", "logits", position)
            self.assertEqual(len(row), 151936)
            self.assertEqual(max(range(151644), key=row.__getitem__), winner)
            self.assertGreater(row[winner], row[151645])
        with self.assertRaises(KeyError):
            reader.row("uneven", "logits", 15)


if __name__ == "__main__":
    unittest.main()
