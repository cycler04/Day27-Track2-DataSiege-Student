"""Tests for harness/signing.py — HMAC-SHA256 sign/verify."""
import signing


class TestSign:
    def test_returns_hex_string(self):
        sig = signing.sign({"score": 42}, b"secret")
        assert isinstance(sig, str)
        assert len(sig) == 64  # SHA-256 hex digest

    def test_deterministic(self):
        d = {"a": 1, "b": 2}
        s1 = signing.sign(d, b"key")
        s2 = signing.sign(d, b"key")
        assert s1 == s2

    def test_key_order_independent(self):
        d1 = {"b": 2, "a": 1}
        d2 = {"a": 1, "b": 2}
        assert signing.sign(d1, b"key") == signing.sign(d2, b"key")

    def test_different_secret_different_sig(self):
        d = {"x": 1}
        s1 = signing.sign(d, b"key1")
        s2 = signing.sign(d, b"key2")
        assert s1 != s2

    def test_different_data_different_sig(self):
        s1 = signing.sign({"x": 1}, b"key")
        s2 = signing.sign({"x": 2}, b"key")
        assert s1 != s2


class TestVerify:
    def test_valid_signature(self):
        d = {"score": 99}
        secret = b"my_secret"
        sig = signing.sign(d, secret)
        assert signing.verify(d, sig, secret) is True

    def test_invalid_signature(self):
        d = {"score": 99}
        assert signing.verify(d, "0" * 64, b"secret") is False

    def test_tampered_data(self):
        d = {"score": 99}
        secret = b"s"
        sig = signing.sign(d, secret)
        d["score"] = 100
        assert signing.verify(d, sig, secret) is False

    def test_wrong_secret(self):
        d = {"val": "test"}
        sig = signing.sign(d, b"correct")
        assert signing.verify(d, sig, b"wrong") is False
