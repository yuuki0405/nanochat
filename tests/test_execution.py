"""
Tests for nanochat/execution.py — sandboxed code execution utilities.

Run: python -m pytest tests/test_execution.py -v
"""

import pytest
from nanochat.execution import (
    ExecutionResult,
    WriteOnlyStringIO,
    chdir,
    execute_code,
)


# ---------------------------------------------------------------------------
# ExecutionResult
# ---------------------------------------------------------------------------

class TestExecutionResult:
    def test_repr_success(self):
        r = ExecutionResult(success=True, stdout="hi\n", stderr="")
        s = repr(r)
        assert "success=True" in s
        assert "hi" in s

    def test_repr_timeout(self):
        r = ExecutionResult(success=False, stdout="", stderr="", timeout=True, error="timed out")
        s = repr(r)
        assert "timeout=True" in s
        assert "timed out" in s

    def test_repr_memory(self):
        r = ExecutionResult(success=False, stdout="", stderr="", memory_exceeded=True)
        s = repr(r)
        assert "memory_exceeded=True" in s

    def test_repr_error(self):
        r = ExecutionResult(success=False, stdout="", stderr="", error="SomeError: oops")
        assert "SomeError: oops" in repr(r)

    def test_repr_minimal(self):
        r = ExecutionResult(success=False, stdout="", stderr="")
        s = repr(r)
        assert s.startswith("ExecutionResult(")
        assert s.endswith(")")


# ---------------------------------------------------------------------------
# WriteOnlyStringIO
# ---------------------------------------------------------------------------

class TestWriteOnlyStringIO:
    def test_write_succeeds(self):
        sio = WriteOnlyStringIO()
        sio.write("hello")
        # getvalue inherited from StringIO still works
        assert sio.getvalue() == "hello"

    def test_read_raises(self):
        sio = WriteOnlyStringIO()
        sio.write("data")
        with pytest.raises(IOError):
            sio.read()

    def test_readline_raises(self):
        sio = WriteOnlyStringIO()
        with pytest.raises(IOError):
            sio.readline()

    def test_readlines_raises(self):
        sio = WriteOnlyStringIO()
        with pytest.raises(IOError):
            sio.readlines()

    def test_readable_returns_false(self):
        sio = WriteOnlyStringIO()
        assert sio.readable() is False


# ---------------------------------------------------------------------------
# chdir context manager
# ---------------------------------------------------------------------------

class TestChdir:
    def test_chdir_returns_to_original(self, tmp_path):
        import os
        original = os.getcwd()
        with chdir(str(tmp_path)):
            assert os.getcwd() == str(tmp_path)
        assert os.getcwd() == original

    def test_chdir_dot_is_noop(self):
        import os
        original = os.getcwd()
        with chdir("."):
            assert os.getcwd() == original
        assert os.getcwd() == original


# ---------------------------------------------------------------------------
# execute_code — the main public API
# ---------------------------------------------------------------------------

class TestExecuteCode:
    def test_simple_print(self):
        result = execute_code("print('hello world')")
        assert result.success is True
        assert result.stdout.strip() == "hello world"
        assert result.timeout is False
        assert result.memory_exceeded is False

    def test_stdout_capture(self):
        result = execute_code("for i in range(3): print(i)")
        assert result.success is True
        assert "0" in result.stdout
        assert "1" in result.stdout
        assert "2" in result.stdout

    def test_stderr_capture(self):
        result = execute_code("import sys; sys.stderr.write('err\\n')")
        assert result.success is True
        assert "err" in result.stderr

    def test_syntax_error(self):
        result = execute_code("def f(")
        assert result.success is False
        assert result.error is not None
        assert "SyntaxError" in result.error

    def test_runtime_error(self):
        result = execute_code("1/0")
        assert result.success is False
        assert result.error is not None
        assert "ZeroDivisionError" in result.error

    def test_name_error(self):
        result = execute_code("print(undefined_var)")
        assert result.success is False
        assert "NameError" in result.error

    def test_timeout_short(self):
        result = execute_code("import time; time.sleep(10)", timeout=1.0)
        assert result.success is False
        assert result.timeout is True

    def test_empty_code(self):
        result = execute_code("")
        assert result.success is True
        assert result.stdout == ""

    def test_multiline_code(self):
        code = """
x = 10
y = 20
print(x + y)
"""
        result = execute_code(code)
        assert result.success is True
        assert "30" in result.stdout

    def test_import_math(self):
        result = execute_code("import math; print(math.pi)")
        assert result.success is True
        assert "3.14" in result.stdout

    def test_list_comprehension(self):
        result = execute_code("print([x**2 for x in range(5)])")
        assert result.success is True
        assert "[0, 1, 4, 9, 16]" in result.stdout

    def test_exception_with_variables(self):
        code = "x = [1, 2, 3]; print(x[10])"
        result = execute_code(code)
        assert result.success is False
        assert "IndexError" in result.error
