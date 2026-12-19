"""Five-node C-a medians receipt: sibling JSON agrees with the unified table."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINNED_SHA = "8cdb57cbb880d313736a9bc4e3d3d2485f145b5e19cf33783746e753e82641fc"
RECEIPT_DIR = ROOT / "receipts/2026-12-19-ca-serve-ab-5node"

ARMS = (
    ("../2026-12-01-ca-serve-ab-r44/r44-rtx5060ti-cuda.json", "p1-short", 110.71),
    ("../2026-12-04-ca-serve-ab-g13g/g13g-apple-vulkan.json", "p1-short", 15.21),
)


class FiveNodeReceiptTest(unittest.TestCase):
    def test_gguf_sha_and_table_anchor(self):
        readme = (RECEIPT_DIR / "README.md").read_text()
        self.assertIn(PINNED_SHA, readme)
        for rel, prompt, tokps in ARMS:
            data = json.loads((RECEIPT_DIR / rel).read_text())
            self.assertEqual(data["gguf"]["sha256"], PINNED_SHA)
            self.assertEqual(data["medians"][prompt]["tokps_median"], tokps)


if __name__ == "__main__":
    unittest.main()
