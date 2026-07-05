"""
Cost-aware detector for the Data Siege stream.
Each handler uses exactly one metered toolkit RPC for the corresponding event,
which keeps spend low while still covering the main fault pillars.
"""
import sys
from api import Verdict


def register(ctx):
    ctx.on("data_batch", check_data_batch)
    ctx.on("contract_checkpoint", check_contract_checkpoint)
    ctx.on("lineage_run", check_lineage_run)
    ctx.on("feature_materialization", check_feature_materialization)
    ctx.on("embedding_batch", check_embedding_batch)


def _tool_error(result, context=""):
    """Return True and log to stderr when a toolkit call returned an error dict."""
    if isinstance(result, dict) and "error" in result:
        print(f"[defense] tool error{' in ' + context if context else ''}: {result['error']}",
              file=sys.stderr)
        return True
    return False


def check_data_batch(payload, ctx):
    batch_id = payload.get("batch_id")
    if batch_id is None:
        return Verdict(alert=True, pillar="checks", reason="missing_batch_id")
    profile = ctx.tools.batch_profile(batch_id)
    if _tool_error(profile, context="batch_profile"):
        return Verdict(alert=True, pillar="checks", reason="tool_error")

    b = ctx.baseline
    issues = []
    if profile["row_count"] < b["row_count_min"] or profile["row_count"] > b["row_count_max"]:
        issues.append("row_count")
    null_rate = profile["null_rate"].get("customer_id", 0.0)
    if null_rate > b["null_rate_max"]:
        issues.append("null_rate")
    if profile["mean_amount"] < b["mean_amount_min"] or profile["mean_amount"] > b["mean_amount_max"]:
        issues.append("mean_amount")
    if profile["staleness_min"] > b["staleness_min_max"]:
        issues.append("staleness")

    return Verdict(alert=bool(issues), pillar="checks", reason=",".join(issues))


def check_contract_checkpoint(payload, ctx):
    contract_id = payload.get("contract_id")
    checkpoint_batch_id = payload.get("checkpoint_batch_id")
    if contract_id is None or checkpoint_batch_id is None:
        return Verdict(alert=True, pillar="contracts", reason="missing_ids")
    diff = ctx.tools.contract_diff(contract_id, checkpoint_batch_id)
    if _tool_error(diff, context="contract_diff"):
        return Verdict(alert=True, pillar="contracts", reason="tool_error")

    b = ctx.baseline
    issues = []
    if diff.get("violations"):
        issues.append("violations")
    if diff.get("freshness_delay_min", 0.0) > b["freshness_delay_max_min"]:
        issues.append("freshness")

    return Verdict(alert=bool(issues), pillar="contracts", reason=",".join(issues))


def check_lineage_run(payload, ctx):
    run_id = payload.get("run_id")
    if run_id is None:
        return Verdict(alert=True, pillar="lineage", reason="missing_run_id")
    graph = ctx.tools.lineage_graph_slice(run_id)
    if _tool_error(graph, context="lineage_graph_slice"):
        return Verdict(alert=True, pillar="lineage", reason="tool_error")

    b = ctx.baseline
    issues = []
    if graph.get("duration_ms", 0.0) > b["lineage_duration_ms_max"]:
        issues.append("runtime")
    upstream_raw = graph.get("actual_upstream", [])
    upstream = []
    if isinstance(upstream_raw, list):
        for u in upstream_raw:
            if isinstance(u, dict):
                name = u.get("name")
            elif isinstance(u, str):
                name = u
            else:
                name = None
            if name:
                upstream.append(name)
    if len(upstream) < 2 or "raw.orders" not in upstream or "raw.customers" not in upstream:
        issues.append("upstream")
    if graph.get("actual_downstream_count", 1) != 1:
        issues.append("downstream")

    return Verdict(alert=bool(issues), pillar="lineage", reason=",".join(issues))


def check_feature_materialization(payload, ctx):
    feature_view = payload.get("feature_view")
    batch_id = payload.get("batch_id")
    if feature_view is None or batch_id is None:
        return Verdict(alert=True, pillar="ai_infra", reason="missing_feature_ids")
    drift = ctx.tools.feature_drift(feature_view, batch_id)
    if _tool_error(drift, context="feature_drift"):
        return Verdict(alert=True, pillar="ai_infra", reason="tool_error")

    b = ctx.baseline
    mean_shift = drift.get("mean_shift_sigma", 0.0)
    alert = mean_shift > b["feature_mean_shift_sigma_max"]
    return Verdict(alert=alert, pillar="ai_infra", reason="mean_shift" if alert else "stable")


def check_embedding_batch(payload, ctx):
    corpus = payload.get("corpus")
    chunk_batch_id = payload.get("chunk_batch_id")
    if corpus is None or chunk_batch_id is None:
        return Verdict(alert=True, pillar="ai_infra", reason="missing_embedding_ids")
    drift = ctx.tools.embedding_drift(corpus, chunk_batch_id)
    if _tool_error(drift, context="embedding_drift"):
        return Verdict(alert=True, pillar="ai_infra", reason="tool_error")

    b = ctx.baseline
    centroid_shift = drift.get("centroid_shift", 0.0)
    avg_age = drift.get("avg_doc_age_days", 0.0)
    alert = centroid_shift > b["embedding_centroid_shift_max"] or avg_age > b["corpus_avg_doc_age_days_max"]
    return Verdict(alert=alert, pillar="ai_infra", reason="drift" if alert else "stable")
