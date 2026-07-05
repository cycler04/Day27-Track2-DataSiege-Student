"""Tests for harness/scoring.py — score_run, band, banded_diagnostics."""
import scoring


def _make_labels(faulty_flags, pillars=None, tiers=None):
    labels = []
    for i, is_faulty in enumerate(faulty_flags):
        label = {"seq": i, "is_faulty": is_faulty, "pillar": (pillars or [None] * len(faulty_flags))[i]}
        if tiers:
            label["tier"] = tiers[i]
        labels.append(label)
    return labels


# ---------- score_run ----------

class TestScoreRun:
    def test_perfect_detection(self):
        verdicts = [{"alert": True}, {"alert": False}]
        labels = _make_labels([True, False], pillars=["checks", "checks"])
        result = scoring.score_run(verdicts, labels, cost_ledger=0.0, budget=100.0)
        assert result["tp"] == 1
        assert result["fp"] == 0
        assert result["tn"] == 1
        assert result["fn"] == 0
        assert result["tpr"] == 1.0
        assert result["fpr"] == 0.0
        assert result["score"] == 50.0  # 100 * (0.5*1 - 0.3*0 - 0.2*0)

    def test_all_false_negatives(self):
        verdicts = [{"alert": False}, {"alert": False}]
        labels = _make_labels([True, True], pillars=["checks", "checks"])
        result = scoring.score_run(verdicts, labels, cost_ledger=0.0, budget=100.0)
        assert result["tp"] == 0
        assert result["fn"] == 2
        assert result["tpr"] == 0.0
        assert result["score"] == 0.0

    def test_all_false_positives(self):
        verdicts = [{"alert": True}, {"alert": True}]
        labels = _make_labels([False, False], pillars=["checks", "checks"])
        result = scoring.score_run(verdicts, labels, cost_ledger=0.0, budget=100.0)
        assert result["fp"] == 2
        assert result["fpr"] == 1.0
        assert result["score"] == -30.0  # 100 * (0 - 0.3*1 - 0)

    def test_cost_overage_penalty(self):
        verdicts = [{"alert": True}]
        labels = _make_labels([True], pillars=["checks"])
        result = scoring.score_run(verdicts, labels, cost_ledger=200.0, budget=100.0)
        assert result["cost_overage"] == 1.0
        # 100 * (0.5*1 - 0 - 0.2*min(1,1)) = 100 * 0.3 = 30
        assert result["score"] == 30.0

    def test_cost_overage_capped_at_1(self):
        verdicts = [{"alert": True}]
        labels = _make_labels([True], pillars=["checks"])
        result = scoring.score_run(verdicts, labels, cost_ledger=500.0, budget=100.0)
        assert result["cost_overage"] == 4.0
        # min(cost_overage, 1) = 1
        assert result["score"] == 30.0

    def test_zero_budget(self):
        verdicts = [{"alert": True}]
        labels = _make_labels([True], pillars=["checks"])
        result = scoring.score_run(verdicts, labels, cost_ledger=50.0, budget=0)
        assert result["cost_overage"] == 0.0

    def test_per_pillar_breakdown(self):
        verdicts = [{"alert": True}, {"alert": False}, {"alert": True}]
        labels = _make_labels([True, True, False], pillars=["checks", "lineage", "checks"])
        result = scoring.score_run(verdicts, labels, cost_ledger=0.0, budget=100.0)
        assert result["per_pillar"]["checks"]["tp"] == 1
        assert result["per_pillar"]["checks"]["fp"] == 1
        assert result["per_pillar"]["lineage"]["fn"] == 1

    def test_tier_breakdown(self):
        verdicts = [{"alert": True}, {"alert": False}]
        labels = _make_labels([True, True], pillars=["checks", "checks"], tiers=["obvious", "subtle"])
        result = scoring.score_run(verdicts, labels, cost_ledger=0.0, budget=100.0)
        assert result["tier_breakdown"]["obvious"]["caught"] == 1
        assert result["tier_breakdown"]["obvious"]["total"] == 1
        assert result["tier_breakdown"]["subtle"]["caught"] == 0
        assert result["tier_breakdown"]["subtle"]["total"] == 1

    def test_tier_breakdown_skips_clean_events(self):
        verdicts = [{"alert": True}]
        labels = [{"seq": 0, "is_faulty": False, "pillar": "checks", "tier": "obvious"}]
        result = scoring.score_run(verdicts, labels, cost_ledger=0.0, budget=100.0)
        assert result["tier_breakdown"] == {}

    def test_tier_breakdown_skips_na_tier(self):
        verdicts = [{"alert": True}]
        labels = [{"seq": 0, "is_faulty": True, "pillar": "checks", "tier": "n/a"}]
        result = scoring.score_run(verdicts, labels, cost_ledger=0.0, budget=100.0)
        assert result["tier_breakdown"] == {}

    def test_empty_input(self):
        result = scoring.score_run([], [], cost_ledger=0.0, budget=100.0)
        assert result["tp"] == 0
        assert result["tpr"] == 0.0
        assert result["fpr"] == 0.0
        assert result["score"] == 0.0

    def test_null_pillar_uses_na(self):
        verdicts = [{"alert": True}]
        labels = _make_labels([True])
        result = scoring.score_run(verdicts, labels, cost_ledger=0.0, budget=100.0)
        assert "n/a" in result["per_pillar"]

    def test_mixed_scenario(self):
        verdicts = [{"alert": True}, {"alert": False}, {"alert": True}, {"alert": False}]
        labels = _make_labels([True, True, False, False], pillars=["a", "a", "b", "b"])
        result = scoring.score_run(verdicts, labels, cost_ledger=50.0, budget=100.0)
        assert result["tp"] == 1
        assert result["fn"] == 1
        assert result["fp"] == 1
        assert result["tn"] == 1
        assert result["tpr"] == 0.5
        assert result["fpr"] == 0.5


# ---------- band ----------

class TestBand:
    def test_high_band(self):
        assert scoring.band(0.75) == "high"
        assert scoring.band(1.0) == "high"

    def test_medium_band(self):
        assert scoring.band(0.4) == "medium"
        assert scoring.band(0.74) == "medium"

    def test_low_band(self):
        assert scoring.band(0.0) == "low"
        assert scoring.band(0.39) == "low"


# ---------- banded_diagnostics ----------

class TestBandedDiagnostics:
    def test_basic_banding(self):
        result = {
            "per_pillar": {
                "checks": {"tp": 8, "fp": 0, "tn": 0, "fn": 2},
                "lineage": {"tp": 1, "fp": 0, "tn": 0, "fn": 9},
            }
        }
        diag = scoring.banded_diagnostics(result)
        assert diag["checks"] == "high"  # 8/10 = 0.8
        assert diag["lineage"] == "low"  # 1/10 = 0.1

    def test_no_faulty_events(self):
        result = {"per_pillar": {"x": {"tp": 0, "fp": 5, "tn": 5, "fn": 0}}}
        diag = scoring.banded_diagnostics(result)
        assert diag["x"] == "n/a"

    def test_medium_band(self):
        result = {"per_pillar": {"y": {"tp": 5, "fp": 0, "tn": 0, "fn": 5}}}
        diag = scoring.banded_diagnostics(result)
        assert diag["y"] == "medium"  # 5/10 = 0.5
