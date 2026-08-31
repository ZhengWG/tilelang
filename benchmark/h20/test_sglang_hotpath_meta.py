"""CPU-only checks for the SGLang hot-path shape tables and CLI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HARNESS = Path(__file__).resolve().parent


def test_preset_invariants():
    sys.path.insert(0, str(HARNESS))
    from sglang_hotpath import (
        FA3_DECODE_PRESETS,
        FA3_PREFILL_PRESETS,
        FP8_GEMM_PRESETS,
        MLA_PAGED_PRESETS,
    )

    for spec in FA3_PREFILL_PRESETS["full"] + FA3_DECODE_PRESETS["full"]:
        assert spec["heads"] % spec["groups"] == 0
        assert spec["dim"] == 128
    for spec in MLA_PAGED_PRESETS["full"]:
        assert spec["page_size"] == 64
        assert spec["dim"] == 512 and spec["pe_dim"] == 64
    for spec in FP8_GEMM_PRESETS["full"]:
        assert spec["K"] % 128 == 0
        assert spec["N"] % 64 == 0
    smoke_tags = {s["tag"] for s in FP8_GEMM_PRESETS["smoke"]}
    assert "decode-m1-4k-1k" in smoke_tags


def test_cli_help_and_dry_run():
    top = subprocess.check_output(
        [sys.executable, str(HARNESS / "run_h20_eval.py"), "-h"],
        text=True,
    )
    assert "sglang" in top
    help_out = subprocess.check_output(
        [sys.executable, str(HARNESS / "run_h20_eval.py"), "sglang", "-h"],
        text=True,
    )
    assert "fa3-prefill" in help_out
    dry = subprocess.check_output(
        [sys.executable, str(HARNESS / "sglang_hotpath.py"), "--dry-run", "--preset", "smoke"],
        text=True,
    )
    assert "decode-m1-4k-1k" in dry
    assert "llama8b-prefill-1k" in dry
    assert "dsv3-mla-b16-2k" in dry


if __name__ == "__main__":
    test_preset_invariants()
    test_cli_help_and_dry_run()
    print("sglang hot-path meta checks passed")
