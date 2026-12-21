import unittest
from unittest import mock

from pano_jepa import memory


class HostMemoryTest(unittest.TestCase):
    def test_available_is_positive(self):
        value = memory.available_host_bytes()
        if value is not None:
            self.assertGreater(value, 0)

    def test_require_raises_when_too_large(self):
        with mock.patch.object(memory, "available_host_bytes", return_value=1024**3):
            memory.require_host_bytes(512 * 1024**2, "cache")
            with self.assertRaises(RuntimeError):
                memory.require_host_bytes(2 * 1024**3, "cache")

    def test_unknown_memory_is_not_blocked(self):
        with mock.patch.object(memory, "available_host_bytes", return_value=None):
            memory.require_host_bytes(10**18, "cache")


if __name__ == "__main__":
    unittest.main()
