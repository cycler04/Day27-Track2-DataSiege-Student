"""Tests for harness/isolation.py — IsolatedRun allowed-methods check and toolkit wiring."""
from toolkit.metering import COSTS
from isolation import ALLOWED_METHODS, CHILD_ENV_DIR, CHILD_DRIVER


class TestAllowedMethods:
    def test_matches_cost_keys(self):
        assert ALLOWED_METHODS == set(COSTS.keys())

    def test_includes_all_tools(self):
        expected = {"batch_profile", "contract_diff", "lineage_graph_slice",
                    "feature_drift", "embedding_drift", "spend_so_far", "budget_remaining"}
        assert expected == ALLOWED_METHODS

    def test_no_internal_methods_allowed(self):
        assert "reveal" not in ALLOWED_METHODS
        assert "_charge" not in ALLOWED_METHODS


class TestPaths:
    def test_child_env_dir_exists(self):
        from pathlib import Path
        assert Path(CHILD_ENV_DIR).is_dir()

    def test_child_driver_exists(self):
        from pathlib import Path
        assert Path(CHILD_DRIVER).is_file()
