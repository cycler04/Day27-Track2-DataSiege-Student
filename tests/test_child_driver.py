"""Tests for harness/child_env/child_driver.py — import/file-IO guards."""
import builtins
import sys
from unittest.mock import patch

import child_driver


class TestGuardedImport:
    def test_allowed_imports_pass(self):
        for mod_name in ("math", "json", "re", "collections", "statistics"):
            result = child_driver._guarded_import(mod_name)
            assert result is not None

    def test_blocked_import_raises(self):
        # Temporarily remove 'subprocess' from sys.modules so the guard triggers
        saved = sys.modules.pop("subprocess", None)
        try:
            try:
                child_driver._guarded_import("subprocess")
                assert False, "should have raised ImportError"
            except ImportError as e:
                assert "subprocess" in str(e)
        finally:
            if saved is not None:
                sys.modules["subprocess"] = saved

    def test_already_loaded_modules_pass(self):
        # Modules already in sys.modules should be allowed through
        assert "sys" in sys.modules
        result = child_driver._guarded_import("sys")
        assert result is not None


class TestGuardedOpen:
    def test_raises_permission_error(self):
        try:
            child_driver._guarded_open("/tmp/test.txt")
            assert False, "should have raised"
        except PermissionError as e:
            assert "no sanctioned use" in str(e)


class TestLoadDefense:
    def test_loads_valid_module(self):
        from pathlib import Path
        defense_path = Path(__file__).parent.parent / "solution" / "defense.py"
        mod = child_driver.load_defense(str(defense_path))
        assert hasattr(mod, "register")
        assert callable(mod.register)


class TestLockDownPre:
    def test_patches_builtins(self):
        original_import = builtins.__import__
        original_open = builtins.open
        try:
            child_driver._lock_down_pre()
            assert builtins.__import__ is child_driver._guarded_import
            assert builtins.open is child_driver._guarded_open
        finally:
            builtins.__import__ = original_import
            builtins.open = original_open


class TestLockDownPost:
    def test_patches_file_io(self):
        import io as io_mod
        original = getattr(io_mod, "FileIO", None)
        try:
            child_driver._lock_down_post()
            try:
                io_mod.FileIO("/tmp/test")
                assert False, "should have raised"
            except PermissionError:
                pass
        finally:
            if original is not None:
                io_mod.FileIO = original


class TestSendRecv:
    def test_send_writes_json(self):
        import io
        buf = io.StringIO()
        original_stdout = sys.stdout
        try:
            sys.stdout = buf
            child_driver._send({"type": "test", "value": 42})
        finally:
            sys.stdout = original_stdout
        import json
        line = buf.getvalue().strip()
        parsed = json.loads(line)
        assert parsed == {"type": "test", "value": 42}

    def test_recv_reads_json(self):
        import io
        buf = io.StringIO('{"type": "event", "id": 1}\n')
        original_stdin = sys.stdin
        try:
            sys.stdin = buf
            result = child_driver._recv()
        finally:
            sys.stdin = original_stdin
        assert result == {"type": "event", "id": 1}

    def test_recv_eof_raises(self):
        import io
        buf = io.StringIO("")
        original_stdin = sys.stdin
        try:
            sys.stdin = buf
            try:
                child_driver._recv()
                assert False, "should have raised"
            except EOFError as e:
                assert "parent closed pipe" in str(e)
        finally:
            sys.stdin = original_stdin
