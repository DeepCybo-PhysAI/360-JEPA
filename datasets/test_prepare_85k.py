import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from prepare_85k import resolve


class ManifestPaths(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.image = self.root / "sample.jpg"
        self.image.write_bytes(b"panorama")
        self.item = (self.image.name, hashlib.sha256(b"panorama").hexdigest())

    def test_same_drive_stays_relative(self):
        output = self.root / "lists" / "train.txt"
        entry = resolve(self.item, self.root, output, True)
        self.assertEqual(entry, os.path.join("..", self.image.name))

    @unittest.skipUnless(os.name == "nt", "Windows drive and share semantics")
    def test_other_drive_or_share_uses_absolute_source(self):
        other = "E:" if self.root.drive.upper() != "E:" else "F:"
        for mount in (other, r"\\server\share"):
            with self.subTest(mount=mount):
                output = Path(mount + r"\lists\train.txt")
                self.assertEqual(resolve(self.item, self.root, output, True), str(self.image))

    def test_bad_checksum_still_fails(self):
        with self.assertRaisesRegex(ValueError, "Source checksum mismatch"):
            resolve((self.image.name, "wrong"), self.root, self.root / "train.txt", True)
