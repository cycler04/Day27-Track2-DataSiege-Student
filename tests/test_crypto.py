"""Tests for harness/crypto.py — key generation, encrypt/decrypt round-trip."""
import json

import crypto


class TestGenerateKey:
    def test_returns_bytes(self):
        key = crypto.generate_key()
        assert isinstance(key, bytes)

    def test_keys_are_unique(self):
        k1 = crypto.generate_key()
        k2 = crypto.generate_key()
        assert k1 != k2


class TestEncryptDecrypt:
    def test_round_trip(self):
        key = crypto.generate_key()
        schedule = {"events": [1, 2, 3], "labels": ["a", "b"]}
        ct = crypto.encrypt_schedule(schedule, key)
        assert isinstance(ct, bytes)
        result = crypto.decrypt_schedule(ct, key)
        assert result == schedule

    def test_ciphertext_differs_from_plaintext(self):
        key = crypto.generate_key()
        schedule = {"data": "sensitive"}
        ct = crypto.encrypt_schedule(schedule, key)
        assert json.dumps(schedule).encode() not in ct

    def test_wrong_key_raises(self):
        k1 = crypto.generate_key()
        k2 = crypto.generate_key()
        schedule = {"test": True}
        ct = crypto.encrypt_schedule(schedule, k1)
        try:
            crypto.decrypt_schedule(ct, k2)
            assert False, "should have raised"
        except Exception:
            pass

    def test_empty_dict(self):
        key = crypto.generate_key()
        schedule = {}
        ct = crypto.encrypt_schedule(schedule, key)
        assert crypto.decrypt_schedule(ct, key) == {}

    def test_nested_structure(self):
        key = crypto.generate_key()
        schedule = {"events": [{"type": "data_batch", "payload": {"batch_id": "b-001"}}],
                    "ground_truth": [{"type": "data_batch", "gt": {"row_count": 500}}]}
        ct = crypto.encrypt_schedule(schedule, key)
        assert crypto.decrypt_schedule(ct, key) == schedule
