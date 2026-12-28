"""Model-free controls for the pinned Turing Q8_0 prefill diagnostic."""

import runpy
import struct
import unittest
from pathlib import Path


PROBE = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/qwen_mmq_probe.py"))


class ProbeTests(unittest.TestCase):
    def test_pinned_partitions(self):
        for prefix, width, spans in [
            (15, 112, [[127, 128]]),
            (16, 112, []),
            (17, 112, [[128, 129]]),
            (64, 96, [[128, 160]]),
            (86, 80, [[128, 166]]),
        ]:
            with self.subTest(prefix=prefix):
                result, _ = PROBE["predict"](prefix, 56, 65536)
                self.assertEqual(spans, result["possible_rows"])
                self.assertEqual(128, result["full"]["J"])
                self.assertEqual(width, result["suffix"]["J"])
                self.assertEqual(56, result["suffix"]["grid_blocks"])

    def test_equal_counts_do_not_hide_an_outside_row(self):
        prefix = 86
        _, predicted = PROBE["predict"](prefix, 56, 65536)
        stride = PROBE["M"] * 4
        full = bytes(PROBE["FULL"] * stride)
        suffix = bytearray(full[prefix * stride:])
        for row in sorted(predicted):
            struct.pack_into("<f", suffix, (row - prefix) * stride, 1)
        clean = PROBE["compare"](full, suffix, prefix, predicted)
        self.assertEqual([], clean["outside_predicted_rows"])
        struct.pack_into("<f", suffix, (128 - prefix) * stride, 0)
        struct.pack_into("<f", suffix, (127 - prefix) * stride, 1)
        moved = PROBE["compare"](full, suffix, prefix, predicted)
        self.assertEqual(clean["numeric_differences"], moved["numeric_differences"])
        self.assertEqual([[127, 128]], moved["outside_predicted_rows"])


if __name__ == "__main__":
    unittest.main()
