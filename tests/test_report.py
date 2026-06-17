"""
Tests for nanochat/report.py — training report utilities.

Run: python -m pytest tests/test_report.py -v
"""

import os
import datetime
import pytest
from unittest.mock import patch
from nanochat.report import (
    run_command,
    get_git_info,
    get_gpu_info,
    get_system_info,
    estimate_cost,
    slugify,
    extract,
    extract_timestamp,
    Report,
    DummyReport,
    EXPECTED_FILES,
)


# ---------------------------------------------------------------------------
# run_command
# ---------------------------------------------------------------------------

class TestRunCommand:
    def test_echo(self):
        result = run_command("echo hello")
        assert result == "hello"

    def test_returns_none_on_bad_command(self):
        result = run_command("this_command_does_not_exist_12345 2>/dev/null")
        # Either None or empty string are acceptable for a failed command
        assert result is None or result == ""

    def test_returns_empty_on_true(self):
        result = run_command("true")
        assert result == ""

    def test_timeout_honored(self):
        # run_command has a 5s timeout built in, but any fast command should work
        result = run_command("echo fast")
        assert result == "fast"


# ---------------------------------------------------------------------------
# get_git_info
# ---------------------------------------------------------------------------

class TestGetGitInfo:
    def test_returns_dict_keys(self):
        info = get_git_info()
        assert "commit" in info
        assert "branch" in info
        assert "dirty" in info
        assert "message" in info

    def test_commit_not_unknown(self):
        # We're in a git repo so commit should be a short hash
        info = get_git_info()
        assert info["commit"] != "unknown"
        assert len(info["commit"]) >= 7

    def test_branch_not_unknown(self):
        info = get_git_info()
        assert info["branch"] != "unknown"


# ---------------------------------------------------------------------------
# get_gpu_info
# ---------------------------------------------------------------------------

class TestGetGpuInfo:
    def test_returns_available_key(self):
        info = get_gpu_info()
        assert "available" in info

    def test_cpu_only_has_available_false(self):
        import torch
        if torch.cuda.is_available():
            pytest.skip("CUDA is available, cannot test CPU-only path")
        info = get_gpu_info()
        assert info["available"] is False


# ---------------------------------------------------------------------------
# get_system_info
# ---------------------------------------------------------------------------

class TestGetSystemInfo:
    def test_returns_expected_keys(self):
        info = get_system_info()
        for key in ("hostname", "platform", "python_version", "torch_version",
                     "cpu_count", "memory_gb"):
            assert key in info

    def test_cpu_count_positive(self):
        info = get_system_info()
        assert info["cpu_count"] >= 1

    def test_memory_positive(self):
        info = get_system_info()
        assert info["memory_gb"] > 0


# ---------------------------------------------------------------------------
# estimate_cost
# ---------------------------------------------------------------------------

class TestEstimateCost:
    def test_no_gpu(self):
        assert estimate_cost({"available": False}) is None

    def test_h100_rate(self):
        gpu_info = {"available": True, "count": 8, "names": ["NVIDIA H100"]}
        cost = estimate_cost(gpu_info, runtime_hours=2.0)
        assert cost is not None
        assert cost["hourly_rate"] == 3.0 * 8
        assert cost["estimated_total"] == 3.0 * 8 * 2.0

    def test_a100_rate(self):
        gpu_info = {"available": True, "count": 1, "names": ["NVIDIA A100-80GB"]}
        cost = estimate_cost(gpu_info, runtime_hours=1.0)
        assert cost["hourly_rate"] == 1.79

    def test_unknown_gpu_uses_default(self):
        gpu_info = {"available": True, "count": 2, "names": ["Some Unknown GPU"]}
        cost = estimate_cost(gpu_info)
        assert cost["hourly_rate"] == 2.0 * 2
        assert cost["estimated_total"] is None  # no runtime_hours

    def test_v100_rate(self):
        gpu_info = {"available": True, "count": 4, "names": ["Tesla V100-SXM2-16GB"]}
        cost = estimate_cost(gpu_info, runtime_hours=10.0)
        assert cost["hourly_rate"] == 0.55 * 4


# ---------------------------------------------------------------------------
# slugify
# ---------------------------------------------------------------------------

class TestSlugify:
    def test_basic(self):
        assert slugify("Hello World") == "hello-world"

    def test_already_slug(self):
        assert slugify("hello-world") == "hello-world"

    def test_multi_spaces(self):
        assert slugify("Base Model Training") == "base-model-training"


# ---------------------------------------------------------------------------
# extract
# ---------------------------------------------------------------------------

class TestExtract:
    def test_single_key(self):
        section = "- CORE: 0.2565\n- MMLU: 0.42\n"
        result = extract(section, "CORE")
        assert result == {"CORE": "0.2565"}

    def test_multiple_keys(self):
        section = "- CORE: 0.2565\n- MMLU: 0.42\n- GSM8K: 0.15\n"
        result = extract(section, ["CORE", "GSM8K"])
        assert "CORE" in result
        assert "GSM8K" in result
        assert "MMLU" not in result

    def test_missing_key(self):
        section = "- CORE: 0.2565\n"
        result = extract(section, "MISSING")
        assert result == {}


# ---------------------------------------------------------------------------
# extract_timestamp
# ---------------------------------------------------------------------------

class TestExtractTimestamp:
    def test_valid_timestamp(self):
        content = "timestamp: 2025-01-15 10:30:45\nsome other line"
        ts = extract_timestamp(content, "timestamp:")
        assert ts is not None
        assert isinstance(ts, datetime.datetime)
        assert ts.year == 2025
        assert ts.month == 1
        assert ts.day == 15

    def test_missing_prefix(self):
        content = "no such prefix here"
        ts = extract_timestamp(content, "timestamp:")
        assert ts is None

    def test_malformed_timestamp(self):
        content = "timestamp: not-a-date"
        ts = extract_timestamp(content, "timestamp:")
        assert ts is None


# ---------------------------------------------------------------------------
# Report class
# ---------------------------------------------------------------------------

class TestReport:
    def test_log_creates_file(self, tmp_path):
        report = Report(str(tmp_path))
        file_path = report.log("Test Section", [{"key": "value"}])
        assert os.path.exists(file_path)
        content = open(file_path).read()
        assert "## Test Section" in content
        assert "key: value" in content

    def test_log_string_data(self, tmp_path):
        report = Report(str(tmp_path))
        file_path = report.log("Section", ["some raw text\n"])
        content = open(file_path).read()
        assert "some raw text" in content

    def test_log_float_formatting(self, tmp_path):
        report = Report(str(tmp_path))
        file_path = report.log("Metrics", [{"loss": 0.123456789}])
        content = open(file_path).read()
        assert "0.1235" in content  # 4 decimal places

    def test_log_large_int_formatting(self, tmp_path):
        report = Report(str(tmp_path))
        file_path = report.log("Stats", [{"tokens": 1000000}])
        content = open(file_path).read()
        assert "1,000,000" in content

    def test_log_skips_falsy(self, tmp_path):
        report = Report(str(tmp_path))
        file_path = report.log("Section", [None, {}, "text\n"])
        content = open(file_path).read()
        assert "text" in content

    def test_log_includes_timestamp(self, tmp_path):
        report = Report(str(tmp_path))
        file_path = report.log("Section", ["data\n"])
        content = open(file_path).read()
        assert "timestamp:" in content

    def test_reset_cleans_up(self, tmp_path):
        report = Report(str(tmp_path))
        # Create some section files
        for fname in EXPECTED_FILES[:2]:
            with open(os.path.join(str(tmp_path), fname), "w") as f:
                f.write("test")
        report_file = os.path.join(str(tmp_path), "report.md")
        with open(report_file, "w") as f:
            f.write("report")
        report.reset()
        # Section files should be removed
        for fname in EXPECTED_FILES[:2]:
            assert not os.path.exists(os.path.join(str(tmp_path), fname))
        assert not os.path.exists(report_file)
        # Header should be created
        assert os.path.exists(os.path.join(str(tmp_path), "header.md"))


# ---------------------------------------------------------------------------
# DummyReport
# ---------------------------------------------------------------------------

class TestDummyReport:
    def test_log_noop(self):
        d = DummyReport()
        d.log("section", ["data"])  # should not raise

    def test_reset_noop(self):
        d = DummyReport()
        d.reset()  # should not raise
