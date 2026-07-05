"""Tests for solution/defense.py — handler logic against mocked toolkit responses."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "solution"))
from api import Verdict, ToolkitProxy, SiegeContext

import importlib.util

DEFENSE_PATH = Path(__file__).parent.parent / "solution" / "defense.py"
BASELINE = {
    "row_count_min": 435.4732,
    "row_count_max": 561.2948,
    "null_rate_max": 0.0109,
    "mean_amount_min": 72.7645,
    "mean_amount_max": 90.6053,
    "staleness_min_max": 8.418,
    "freshness_delay_max_min": 11.1141,
    "lineage_duration_ms_max": 5134.9804,
    "feature_mean_shift_sigma_max": 0.4095,
    "embedding_centroid_shift_max": 0.0435,
    "corpus_avg_doc_age_days_max": 49.7955,
}


def _load_defense():
    spec = importlib.util.spec_from_file_location("student_defense", DEFENSE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_ctx(tool_responses):
    """Build a SiegeContext whose ToolkitProxy returns canned responses."""
    idx = [0]

    def send(msg):
        pass

    def recv():
        r = tool_responses[idx[0]]
        idx[0] += 1
        return r

    tools = ToolkitProxy(send, recv)
    ctx = SiegeContext(tools, BASELINE)
    return ctx


defense = _load_defense()


class TestToolErrorHelper:
    def test_dict_with_error_key(self):
        assert defense._tool_error({"error": "something"}) is True

    def test_dict_without_error_key(self):
        assert defense._tool_error({"row_count": 500}) is False

    def test_non_dict(self):
        assert defense._tool_error("string") is False
        assert defense._tool_error(None) is False
        assert defense._tool_error(42) is False


class TestCheckDataBatch:
    def test_clean_event_no_alert(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {
            "row_count": 500, "null_rate": {"customer_id": 0.005},
            "mean_amount": 80.0, "std_amount": 10.0, "staleness_min": 5.0,
        }}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_data_batch({"batch_id": "b-001"}, ctx)
        assert isinstance(v, Verdict)
        assert v.alert is False

    def test_row_count_too_low(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {
            "row_count": 100, "null_rate": {"customer_id": 0.005},
            "mean_amount": 80.0, "std_amount": 10.0, "staleness_min": 5.0,
        }}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_data_batch({"batch_id": "b-001"}, ctx)
        assert v.alert is True
        assert "row_count" in v.reason

    def test_row_count_too_high(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {
            "row_count": 9999, "null_rate": {"customer_id": 0.005},
            "mean_amount": 80.0, "std_amount": 10.0, "staleness_min": 5.0,
        }}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_data_batch({"batch_id": "b-001"}, ctx)
        assert v.alert is True

    def test_high_null_rate(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {
            "row_count": 500, "null_rate": {"customer_id": 0.5},
            "mean_amount": 80.0, "std_amount": 10.0, "staleness_min": 5.0,
        }}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_data_batch({"batch_id": "b-001"}, ctx)
        assert v.alert is True
        assert "null_rate" in v.reason

    def test_mean_amount_out_of_range(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {
            "row_count": 500, "null_rate": {"customer_id": 0.005},
            "mean_amount": 999.0, "std_amount": 10.0, "staleness_min": 5.0,
        }}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_data_batch({"batch_id": "b-001"}, ctx)
        assert v.alert is True
        assert "mean_amount" in v.reason

    def test_staleness_too_high(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {
            "row_count": 500, "null_rate": {"customer_id": 0.005},
            "mean_amount": 80.0, "std_amount": 10.0, "staleness_min": 100.0,
        }}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_data_batch({"batch_id": "b-001"}, ctx)
        assert v.alert is True
        assert "staleness" in v.reason

    def test_tool_error_no_alert(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {"error": "not found"}}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_data_batch({"batch_id": "b-001"}, ctx)
        assert v.alert is False
        assert "tool_error" in v.reason

    def test_multiple_issues(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {
            "row_count": 100, "null_rate": {"customer_id": 0.5},
            "mean_amount": 999.0, "std_amount": 10.0, "staleness_min": 100.0,
        }}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_data_batch({"batch_id": "b-001"}, ctx)
        assert v.alert is True
        assert "row_count" in v.reason
        assert "null_rate" in v.reason
        assert "mean_amount" in v.reason
        assert "staleness" in v.reason


class TestCheckContractCheckpoint:
    def test_clean_contract(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {
            "violations": [], "freshness_delay_min": 5.0,
        }}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_contract_checkpoint(
            {"contract_id": "c-001", "checkpoint_batch_id": "cp-001"}, ctx)
        assert v.alert is False

    def test_violations_alert(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {
            "violations": ["schema_hash_mismatch"], "freshness_delay_min": 5.0,
        }}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_contract_checkpoint(
            {"contract_id": "c-001", "checkpoint_batch_id": "cp-001"}, ctx)
        assert v.alert is True
        assert "violations" in v.reason

    def test_freshness_alert(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {
            "violations": [], "freshness_delay_min": 99.0,
        }}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_contract_checkpoint(
            {"contract_id": "c-001", "checkpoint_batch_id": "cp-001"}, ctx)
        assert v.alert is True
        assert "freshness" in v.reason

    def test_tool_error(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {"error": "err"}}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_contract_checkpoint(
            {"contract_id": "c-001", "checkpoint_batch_id": "cp-001"}, ctx)
        assert v.alert is False


class TestCheckLineageRun:
    def test_clean_lineage(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {
            "duration_ms": 2000.0,
            "actual_upstream": [{"name": "raw.orders"}, {"name": "raw.customers"}],
            "actual_downstream_count": 1,
        }}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_lineage_run({"run_id": "run-001"}, ctx)
        assert v.alert is False

    def test_duration_too_high(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {
            "duration_ms": 99999.0,
            "actual_upstream": [{"name": "raw.orders"}, {"name": "raw.customers"}],
            "actual_downstream_count": 1,
        }}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_lineage_run({"run_id": "run-001"}, ctx)
        assert v.alert is True
        assert "runtime" in v.reason

    def test_missing_upstream(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {
            "duration_ms": 1000.0,
            "actual_upstream": [{"name": "raw.orders"}],
            "actual_downstream_count": 1,
        }}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_lineage_run({"run_id": "run-001"}, ctx)
        assert v.alert is True
        assert "upstream" in v.reason

    def test_wrong_downstream_count(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {
            "duration_ms": 1000.0,
            "actual_upstream": [{"name": "raw.orders"}, {"name": "raw.customers"}],
            "actual_downstream_count": 5,
        }}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_lineage_run({"run_id": "run-001"}, ctx)
        assert v.alert is True
        assert "downstream" in v.reason

    def test_non_dict_non_str_upstream_ignored(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {
            "duration_ms": 1000.0,
            "actual_upstream": [{"name": "raw.orders"}, {"name": "raw.customers"}, 12345],
            "actual_downstream_count": 1,
        }}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_lineage_run({"run_id": "run-001"}, ctx)
        assert v.alert is False

    def test_string_upstream_format(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {
            "duration_ms": 1000.0,
            "actual_upstream": ["raw.orders", "raw.customers"],
            "actual_downstream_count": 1,
        }}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_lineage_run({"run_id": "run-001"}, ctx)
        assert v.alert is False

    def test_tool_error(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {"error": "err"}}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_lineage_run({"run_id": "run-001"}, ctx)
        assert v.alert is False


class TestCheckFeatureMaterialization:
    def test_stable(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {
            "mean_shift_sigma": 0.1,
        }}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_feature_materialization(
            {"feature_view": "fv", "batch_id": "fm-001"}, ctx)
        assert v.alert is False
        assert v.reason == "stable"

    def test_drift_alert(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {
            "mean_shift_sigma": 5.0,
        }}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_feature_materialization(
            {"feature_view": "fv", "batch_id": "fm-001"}, ctx)
        assert v.alert is True
        assert v.reason == "mean_shift"

    def test_tool_error(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {"error": "err"}}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_feature_materialization(
            {"feature_view": "fv", "batch_id": "fm-001"}, ctx)
        assert v.alert is False


class TestCheckEmbeddingBatch:
    def test_stable(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {
            "centroid_shift": 0.01, "avg_doc_age_days": 20.0,
        }}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_embedding_batch(
            {"corpus": "c", "chunk_batch_id": "eb-001"}, ctx)
        assert v.alert is False

    def test_centroid_shift_alert(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {
            "centroid_shift": 1.0, "avg_doc_age_days": 20.0,
        }}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_embedding_batch(
            {"corpus": "c", "chunk_batch_id": "eb-001"}, ctx)
        assert v.alert is True

    def test_avg_age_alert(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {
            "centroid_shift": 0.01, "avg_doc_age_days": 999.0,
        }}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_embedding_batch(
            {"corpus": "c", "chunk_batch_id": "eb-001"}, ctx)
        assert v.alert is True

    def test_tool_error(self):
        tool_resp = [{"type": "tool_result", "id": 1, "result": {"error": "err"}}]
        ctx = _make_ctx(tool_resp)
        v = defense.check_embedding_batch(
            {"corpus": "c", "chunk_batch_id": "eb-001"}, ctx)
        assert v.alert is False


class TestRegister:
    def test_registers_all_handlers(self):
        def noop_send(msg):
            pass
        def noop_recv():
            return {"type": "tool_result", "id": 0, "result": {}}
        tools = ToolkitProxy(noop_send, noop_recv)
        ctx = SiegeContext(tools, BASELINE)
        defense.register(ctx)
        expected_types = [
            "data_batch", "contract_checkpoint", "lineage_run",
            "feature_materialization", "embedding_batch",
        ]
        for et in expected_types:
            assert et in ctx._handlers, f"missing handler for {et}"
