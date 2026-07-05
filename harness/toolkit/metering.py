"""
PARENT-PROCESS-ONLY. Real Toolkit implementation + cost ledger (spec §5 FIX A).
This module, the ground-truth dict, and the cost ledger never cross into the
child process that runs defense.py — only serialized dicts do, via siege/isolation.py.
"""

COSTS = {
    "batch_profile": 1.0,
    "contract_diff": 1.5,
    "lineage_graph_slice": 1.0,
    "feature_drift": 2.0,
    "embedding_drift": 2.0,
    "spend_so_far": 0.0,
    "budget_remaining": 0.0,
}


class ServerToolkit:
    """Lives only in the parent process. isolation.py calls these methods on
    behalf of RPC requests from the (untrusted) child, and only ever ships the
    RETURN VALUE across the pipe — never the ground_truth dict itself."""

    def __init__(self, ground_truth_by_key, budget):
        # ground_truth_by_key: {(type, ref): gt_dict}, populated incrementally
        # as events are revealed (see reveal()) — prevents look-ahead.
        self._gt = {}
        self._all_gt = ground_truth_by_key
        self.cost_ledger = 0.0
        self.budget = budget
        self.call_log = []

    def reveal(self, etype, ref):
        """Called by the harness right before dispatching an event — makes that
        event's ground truth visible to subsequent tool calls. Events not yet
        dispatched are simply absent from self._gt, so a lookup for them fails
        closed (returns a 'not yet available' sentinel) rather than leaking."""
        key = (etype, ref)
        if key in self._all_gt:
            self._gt[key] = self._all_gt[key]

    def _charge(self, method):
        self.cost_ledger += COSTS[method]
        self.call_log.append(method)

    def _fetch_gt(self, method, etype, ref, missing_msg):
        """Charge for the metered call, then return this event's ground truth.
        Returns (gt, None) when visible, or (None, {"error": ...}) when the
        event hasn't been revealed yet — so callers fail closed uniformly."""
        self._charge(method)
        gt = self._gt.get((etype, ref))
        if gt is None:
            return None, {"error": missing_msg}
        return gt, None

    def batch_profile(self, batch_id):
        gt, err = self._fetch_gt("batch_profile", "data_batch", batch_id,
                                 "unknown or not-yet-visible batch_id")
        if err:
            return err
        return {"row_count": gt["row_count"], "null_rate": {"customer_id": gt["null_rate_customer_id"]},
                "mean_amount": gt["mean_amount"], "std_amount": gt["std_amount"], "staleness_min": gt["staleness_min"]}

    def contract_diff(self, contract_id, checkpoint_batch_id):
        gt, err = self._fetch_gt("contract_diff", "contract_checkpoint", checkpoint_batch_id,
                                 "unknown or not-yet-visible checkpoint")
        if err:
            return err
        violations = []
        if gt["actual_schema_hash"] != "sha256:5f2a":
            violations.append("schema_hash_mismatch")
        if gt["actual_amount_type"] != "float":
            violations.append("type_violation")
        return {"freshness_delay_min": gt["freshness_delay_min"], "violations": violations}

    def lineage_graph_slice(self, run_id):
        gt, err = self._fetch_gt("lineage_graph_slice", "lineage_run", run_id,
                                 "unknown or not-yet-visible run_id")
        if err:
            return err
        return {"duration_ms": gt["lineage_duration_ms"], "actual_upstream": gt["actual_upstream"],
                "actual_downstream_count": gt["actual_downstream_count"]}

    def feature_drift(self, feature_view, ref):
        gt, err = self._fetch_gt("feature_drift", "feature_materialization", ref,
                                 "unknown or not-yet-visible feature batch")
        if err:
            return err
        mean_shift_sigma = abs(gt["feature_serve_mean"] - gt["train_mean"]) / gt["train_std"]
        return {"serve_mean": gt["feature_serve_mean"], "train_mean": gt["train_mean"],
                "train_std": gt["train_std"], "mean_shift_sigma": round(mean_shift_sigma, 3)}

    def embedding_drift(self, corpus, ref):
        gt, err = self._fetch_gt("embedding_drift", "embedding_batch", ref,
                                 "unknown or not-yet-visible embedding batch")
        if err:
            return err
        return {"centroid_shift": gt["embedding_centroid_shift"], "avg_doc_age_days": gt["corpus_avg_doc_age_days"]}

    def spend_so_far(self):
        return self.cost_ledger

    def budget_remaining(self):
        return self.budget - self.cost_ledger
