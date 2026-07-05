"""Tests for harness/toolkit/metering.py — ServerToolkit cost tracking and tool methods."""
from toolkit.metering import ServerToolkit, COSTS


def _make_gt():
    return {
        ("data_batch", "b-001"): {
            "row_count": 500, "null_rate_customer_id": 0.01,
            "mean_amount": 80.0, "std_amount": 10.0, "staleness_min": 5.0,
        },
        ("contract_checkpoint", "cp-001"): {
            "actual_schema_hash": "sha256:5f2a", "actual_amount_type": "float",
            "freshness_delay_min": 3.0,
        },
        ("lineage_run", "run-001"): {
            "lineage_duration_ms": 2000.0,
            "actual_upstream": [{"name": "raw.orders"}, {"name": "raw.customers"}],
            "actual_downstream_count": 1,
        },
        ("feature_materialization", "fm-001"): {
            "feature_serve_mean": 10.5, "train_mean": 10.0, "train_std": 2.0,
        },
        ("embedding_batch", "eb-001"): {
            "embedding_centroid_shift": 0.02, "corpus_avg_doc_age_days": 30.0,
        },
    }


class TestServerToolkitInit:
    def test_initial_state(self):
        tk = ServerToolkit({}, budget=100.0)
        assert tk.cost_ledger == 0.0
        assert tk.budget == 100.0
        assert tk.call_log == []


class TestReveal:
    def test_reveal_makes_gt_visible(self):
        gt = _make_gt()
        tk = ServerToolkit(gt, budget=100.0)
        tk.reveal("data_batch", "b-001")
        result = tk.batch_profile("b-001")
        assert result["row_count"] == 500

    def test_unrevealed_returns_error(self):
        gt = _make_gt()
        tk = ServerToolkit(gt, budget=100.0)
        result = tk.batch_profile("b-001")
        assert "error" in result

    def test_reveal_nonexistent_key(self):
        tk = ServerToolkit({}, budget=100.0)
        tk.reveal("data_batch", "no-such-id")  # should not raise


class TestBatchProfile:
    def test_returns_profile(self):
        gt = _make_gt()
        tk = ServerToolkit(gt, budget=100.0)
        tk.reveal("data_batch", "b-001")
        result = tk.batch_profile("b-001")
        assert result["row_count"] == 500
        assert result["null_rate"] == {"customer_id": 0.01}
        assert result["mean_amount"] == 80.0
        assert result["std_amount"] == 10.0
        assert result["staleness_min"] == 5.0

    def test_charges_cost(self):
        gt = _make_gt()
        tk = ServerToolkit(gt, budget=100.0)
        tk.reveal("data_batch", "b-001")
        tk.batch_profile("b-001")
        assert tk.cost_ledger == COSTS["batch_profile"]
        assert tk.call_log == ["batch_profile"]


class TestContractDiff:
    def test_no_violations(self):
        gt = _make_gt()
        tk = ServerToolkit(gt, budget=100.0)
        tk.reveal("contract_checkpoint", "cp-001")
        result = tk.contract_diff("c-001", "cp-001")
        assert result["violations"] == []
        assert result["freshness_delay_min"] == 3.0

    def test_schema_violation(self):
        gt = {("contract_checkpoint", "cp-002"): {
            "actual_schema_hash": "sha256:BAD", "actual_amount_type": "float",
            "freshness_delay_min": 1.0,
        }}
        tk = ServerToolkit(gt, budget=100.0)
        tk.reveal("contract_checkpoint", "cp-002")
        result = tk.contract_diff("c-001", "cp-002")
        assert "schema_hash_mismatch" in result["violations"]

    def test_type_violation(self):
        gt = {("contract_checkpoint", "cp-003"): {
            "actual_schema_hash": "sha256:5f2a", "actual_amount_type": "int",
            "freshness_delay_min": 1.0,
        }}
        tk = ServerToolkit(gt, budget=100.0)
        tk.reveal("contract_checkpoint", "cp-003")
        result = tk.contract_diff("c-001", "cp-003")
        assert "type_violation" in result["violations"]

    def test_charges_cost(self):
        gt = _make_gt()
        tk = ServerToolkit(gt, budget=100.0)
        tk.reveal("contract_checkpoint", "cp-001")
        tk.contract_diff("c-001", "cp-001")
        assert tk.cost_ledger == COSTS["contract_diff"]


class TestLineageGraphSlice:
    def test_returns_graph(self):
        gt = _make_gt()
        tk = ServerToolkit(gt, budget=100.0)
        tk.reveal("lineage_run", "run-001")
        result = tk.lineage_graph_slice("run-001")
        assert result["duration_ms"] == 2000.0
        assert len(result["actual_upstream"]) == 2
        assert result["actual_downstream_count"] == 1

    def test_unknown_run_id(self):
        tk = ServerToolkit({}, budget=100.0)
        result = tk.lineage_graph_slice("unknown")
        assert "error" in result


class TestFeatureDrift:
    def test_returns_drift(self):
        gt = _make_gt()
        tk = ServerToolkit(gt, budget=100.0)
        tk.reveal("feature_materialization", "fm-001")
        result = tk.feature_drift("fv", "fm-001")
        assert result["serve_mean"] == 10.5
        assert result["train_mean"] == 10.0
        assert result["train_std"] == 2.0
        expected_shift = round(abs(10.5 - 10.0) / 2.0, 3)
        assert result["mean_shift_sigma"] == expected_shift

    def test_unknown_returns_error(self):
        tk = ServerToolkit({}, budget=100.0)
        result = tk.feature_drift("fv", "no-such")
        assert "error" in result


class TestContractDiffUnknown:
    def test_unknown_checkpoint_returns_error(self):
        tk = ServerToolkit({}, budget=100.0)
        result = tk.contract_diff("c-001", "unknown")
        assert "error" in result


class TestEmbeddingDrift:
    def test_returns_drift(self):
        gt = _make_gt()
        tk = ServerToolkit(gt, budget=100.0)
        tk.reveal("embedding_batch", "eb-001")
        result = tk.embedding_drift("corpus", "eb-001")
        assert result["centroid_shift"] == 0.02
        assert result["avg_doc_age_days"] == 30.0

    def test_unknown_returns_error(self):
        tk = ServerToolkit({}, budget=100.0)
        result = tk.embedding_drift("corpus", "unknown")
        assert "error" in result


class TestSpendAndBudget:
    def test_spend_so_far(self):
        tk = ServerToolkit(_make_gt(), budget=100.0)
        assert tk.spend_so_far() == 0.0
        tk.reveal("data_batch", "b-001")
        tk.batch_profile("b-001")
        assert tk.spend_so_far() == COSTS["batch_profile"]

    def test_budget_remaining(self):
        tk = ServerToolkit(_make_gt(), budget=100.0)
        assert tk.budget_remaining() == 100.0
        tk.reveal("data_batch", "b-001")
        tk.batch_profile("b-001")
        assert tk.budget_remaining() == 100.0 - COSTS["batch_profile"]

    def test_multiple_charges_accumulate(self):
        gt = _make_gt()
        tk = ServerToolkit(gt, budget=100.0)
        tk.reveal("data_batch", "b-001")
        tk.reveal("contract_checkpoint", "cp-001")
        tk.batch_profile("b-001")
        tk.contract_diff("c-1", "cp-001")
        expected = COSTS["batch_profile"] + COSTS["contract_diff"]
        assert tk.cost_ledger == expected
        assert tk.call_log == ["batch_profile", "contract_diff"]
