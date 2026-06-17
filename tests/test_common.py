"""
Tests for nanochat/common.py — shared utilities.

Run: python -m pytest tests/test_common.py -v
"""

import os
import pytest
import torch
from unittest.mock import patch

from nanochat.common import (
    _detect_compute_dtype,
    _DTYPE_MAP,
    ColoredFormatter,
    get_base_dir,
    print0,
    is_ddp_requested,
    is_ddp_initialized,
    get_dist_info,
    autodetect_device_type,
    DummyWandb,
    get_peak_flops,
)


# ---------------------------------------------------------------------------
# _detect_compute_dtype
# ---------------------------------------------------------------------------

class TestDetectComputeDtype:
    def test_env_override_bfloat16(self):
        with patch.dict(os.environ, {"NANOCHAT_DTYPE": "bfloat16"}):
            dtype, reason = _detect_compute_dtype()
            assert dtype == torch.bfloat16
            assert "NANOCHAT_DTYPE" in reason

    def test_env_override_float32(self):
        with patch.dict(os.environ, {"NANOCHAT_DTYPE": "float32"}):
            dtype, reason = _detect_compute_dtype()
            assert dtype == torch.float32

    def test_env_override_float16(self):
        with patch.dict(os.environ, {"NANOCHAT_DTYPE": "float16"}):
            dtype, reason = _detect_compute_dtype()
            assert dtype == torch.float16

    def test_no_env_returns_valid_dtype(self):
        with patch.dict(os.environ, {}, clear=False):
            env = os.environ.pop("NANOCHAT_DTYPE", None)
            try:
                dtype, reason = _detect_compute_dtype()
                assert dtype in (torch.bfloat16, torch.float16, torch.float32)
                assert isinstance(reason, str)
            finally:
                if env is not None:
                    os.environ["NANOCHAT_DTYPE"] = env


# ---------------------------------------------------------------------------
# ColoredFormatter
# ---------------------------------------------------------------------------

class TestColoredFormatter:
    def test_format_info(self):
        import logging
        formatter = ColoredFormatter('%(levelname)s - %(message)s')
        record = logging.LogRecord("test", logging.INFO, "", 0, "loss 1.5 GB", (), None)
        msg = formatter.format(record)
        assert "1.5 GB" in msg

    def test_format_warning(self):
        import logging
        formatter = ColoredFormatter('%(levelname)s - %(message)s')
        record = logging.LogRecord("test", logging.WARNING, "", 0, "careful", (), None)
        msg = formatter.format(record)
        assert "careful" in msg

    def test_format_debug(self):
        import logging
        formatter = ColoredFormatter('%(levelname)s - %(message)s')
        record = logging.LogRecord("test", logging.DEBUG, "", 0, "dbg", (), None)
        msg = formatter.format(record)
        assert "dbg" in msg


# ---------------------------------------------------------------------------
# get_base_dir
# ---------------------------------------------------------------------------

class TestGetBaseDir:
    def test_default_dir(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NANOCHAT_BASE_DIR", None)
            d = get_base_dir()
            assert os.path.isdir(d)
            assert "nanochat" in d

    def test_custom_dir(self, tmp_path):
        custom = str(tmp_path / "custom_nanochat")
        with patch.dict(os.environ, {"NANOCHAT_BASE_DIR": custom}):
            d = get_base_dir()
            assert d == custom
            assert os.path.isdir(d)


# ---------------------------------------------------------------------------
# print0
# ---------------------------------------------------------------------------

class TestPrint0:
    def test_rank_zero_prints(self, capsys):
        with patch.dict(os.environ, {"RANK": "0"}):
            print0("hello")
            out = capsys.readouterr().out
            assert "hello" in out

    def test_non_zero_rank_suppresses(self, capsys):
        with patch.dict(os.environ, {"RANK": "1"}):
            print0("secret")
            out = capsys.readouterr().out
            assert "secret" not in out

    def test_no_rank_env_prints(self, capsys):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RANK", None)
            print0("default")
            out = capsys.readouterr().out
            assert "default" in out


# ---------------------------------------------------------------------------
# DDP helpers
# ---------------------------------------------------------------------------

class TestDDPHelpers:
    def test_is_ddp_requested_false(self):
        with patch.dict(os.environ, {}, clear=False):
            for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
                os.environ.pop(k, None)
            assert is_ddp_requested() is False

    def test_is_ddp_requested_true(self):
        with patch.dict(os.environ, {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1"}):
            assert is_ddp_requested() is True

    def test_is_ddp_initialized_false(self):
        # Without calling dist.init_process_group, should be False
        assert is_ddp_initialized() is False

    def test_get_dist_info_no_ddp(self):
        with patch.dict(os.environ, {}, clear=False):
            for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
                os.environ.pop(k, None)
            ddp, rank, local_rank, world_size = get_dist_info()
            assert ddp is False
            assert rank == 0
            assert local_rank == 0
            assert world_size == 1


# ---------------------------------------------------------------------------
# autodetect_device_type
# ---------------------------------------------------------------------------

class TestAutodetectDeviceType:
    def test_returns_valid_device(self):
        device = autodetect_device_type()
        assert device in ("cuda", "mps", "cpu")


# ---------------------------------------------------------------------------
# DummyWandb
# ---------------------------------------------------------------------------

class TestDummyWandb:
    def test_log_noop(self):
        w = DummyWandb()
        w.log({"loss": 1.0})  # should not raise

    def test_finish_noop(self):
        w = DummyWandb()
        w.finish()  # should not raise


# ---------------------------------------------------------------------------
# get_peak_flops
# ---------------------------------------------------------------------------

class TestGetPeakFlops:
    def test_h100(self):
        flops = get_peak_flops("NVIDIA H100 80GB HBM3")
        assert flops == 989e12

    def test_a100(self):
        flops = get_peak_flops("NVIDIA A100-SXM4-80GB")
        assert flops == 312e12

    def test_v100_unknown(self):
        # V100 is not in the peak flops table → inf
        flops = get_peak_flops("Tesla V100-SXM2-16GB")
        assert flops == float('inf')

    def test_4090(self):
        flops = get_peak_flops("NVIDIA GeForce RTX 4090")
        assert flops == 165.2e12

    def test_unknown_gpu_returns_inf(self):
        flops = get_peak_flops("Some Unknown GPU Model XYZ")
        assert flops == float('inf')

    def test_h100_nvl(self):
        flops = get_peak_flops("NVIDIA H100 NVL")
        assert flops == 835e12

    def test_l40s(self):
        flops = get_peak_flops("NVIDIA L40S")
        assert flops == 362e12

    def test_mi300x(self):
        flops = get_peak_flops("AMD Instinct MI300X")
        assert flops == 1.3074e15
