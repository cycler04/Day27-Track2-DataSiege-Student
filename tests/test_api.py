"""Tests for harness/child_env/api.py — Verdict, ToolkitProxy, SiegeContext."""
from dataclasses import asdict

from api import Verdict, ToolkitProxy, SiegeContext


# ---------- Verdict ----------

class TestVerdict:
    def test_defaults(self):
        v = Verdict(alert=True)
        assert v.alert is True
        assert v.confidence == 1.0
        assert v.reason == ""
        assert v.pillar == ""

    def test_custom_fields(self):
        v = Verdict(alert=False, confidence=0.8, reason="ok", pillar="checks")
        assert v.alert is False
        assert v.confidence == 0.8
        assert v.reason == "ok"

    def test_asdict(self):
        v = Verdict(alert=True, reason="bad")
        d = asdict(v)
        assert d == {"alert": True, "confidence": 1.0, "reason": "bad", "pillar": ""}


# ---------- ToolkitProxy ----------

class TestToolkitProxy:
    def _make_proxy(self, responses):
        sent = []
        idx = [0]

        def send(msg):
            sent.append(msg)

        def recv():
            r = responses[idx[0]]
            idx[0] += 1
            return r

        return ToolkitProxy(send, recv), sent

    def test_batch_profile(self):
        resp = {"type": "tool_result", "id": 1, "result": {"row_count": 100}}
        proxy, sent = self._make_proxy([resp])
        result = proxy.batch_profile("b-001")
        assert result == {"row_count": 100}
        assert sent[0]["method"] == "batch_profile"
        assert sent[0]["args"] == {"batch_id": "b-001"}

    def test_contract_diff(self):
        resp = {"type": "tool_result", "id": 1, "result": {"violations": []}}
        proxy, sent = self._make_proxy([resp])
        result = proxy.contract_diff("c-001", "cp-001")
        assert result == {"violations": []}
        assert sent[0]["args"] == {"contract_id": "c-001", "checkpoint_batch_id": "cp-001"}

    def test_lineage_graph_slice(self):
        resp = {"type": "tool_result", "id": 1, "result": {"duration_ms": 500}}
        proxy, sent = self._make_proxy([resp])
        result = proxy.lineage_graph_slice("run-001")
        assert result["duration_ms"] == 500

    def test_feature_drift(self):
        resp = {"type": "tool_result", "id": 1, "result": {"mean_shift_sigma": 0.3}}
        proxy, sent = self._make_proxy([resp])
        result = proxy.feature_drift("fv", "fm-001")
        assert result["mean_shift_sigma"] == 0.3
        assert sent[0]["args"] == {"feature_view": "fv", "ref": "fm-001"}

    def test_embedding_drift(self):
        resp = {"type": "tool_result", "id": 1, "result": {"centroid_shift": 0.01}}
        proxy, sent = self._make_proxy([resp])
        result = proxy.embedding_drift("corpus", "eb-001")
        assert result["centroid_shift"] == 0.01

    def test_spend_so_far(self):
        resp = {"type": "tool_result", "id": 1, "result": 5.0}
        proxy, _ = self._make_proxy([resp])
        assert proxy.spend_so_far() == 5.0

    def test_budget_remaining(self):
        resp = {"type": "tool_result", "id": 1, "result": 95.0}
        proxy, _ = self._make_proxy([resp])
        assert proxy.budget_remaining() == 95.0

    def test_increments_call_ids(self):
        responses = [
            {"type": "tool_result", "id": 1, "result": 0.0},
            {"type": "tool_result", "id": 2, "result": 100.0},
        ]
        proxy, sent = self._make_proxy(responses)
        proxy.spend_so_far()
        proxy.budget_remaining()
        assert sent[0]["id"] == 1
        assert sent[1]["id"] == 2


# ---------- SiegeContext ----------

class TestSiegeContext:
    def _noop_send(self, msg):
        pass

    def _noop_recv(self):
        return {"type": "tool_result", "id": 0, "result": {}}

    def test_register_and_dispatch(self):
        tools = ToolkitProxy(self._noop_send, self._noop_recv)
        ctx = SiegeContext(tools, baseline={})

        def handler(payload, ctx):
            return Verdict(alert=True, reason="test")

        ctx.on("data_batch", handler)
        event = {"type": "data_batch", "payload": {"batch_id": "b-001"}}
        v = ctx.dispatch(event)
        assert v.alert is True
        assert v.reason == "test"

    def test_dispatch_unregistered_type(self):
        tools = ToolkitProxy(self._noop_send, self._noop_recv)
        ctx = SiegeContext(tools, baseline={})
        event = {"type": "unknown_type", "payload": {}}
        v = ctx.dispatch(event)
        assert v.alert is False
        assert "no handler" in v.reason

    def test_state_persistence(self):
        tools = ToolkitProxy(self._noop_send, self._noop_recv)
        ctx = SiegeContext(tools, baseline={})
        ctx.state["counter"] = 0

        def handler(payload, ctx):
            ctx.state["counter"] += 1
            return Verdict(alert=False)

        ctx.on("data_batch", handler)
        ctx.dispatch({"type": "data_batch", "payload": {}})
        ctx.dispatch({"type": "data_batch", "payload": {}})
        assert ctx.state["counter"] == 2

    def test_baseline_accessible(self):
        tools = ToolkitProxy(self._noop_send, self._noop_recv)
        baseline = {"row_count_min": 400}
        ctx = SiegeContext(tools, baseline)
        assert ctx.baseline["row_count_min"] == 400

    def test_multiple_handlers(self):
        tools = ToolkitProxy(self._noop_send, self._noop_recv)
        ctx = SiegeContext(tools, baseline={})

        ctx.on("data_batch", lambda p, c: Verdict(alert=True, reason="batch"))
        ctx.on("lineage_run", lambda p, c: Verdict(alert=False, reason="lineage"))

        assert len(ctx._handlers) == 2
        v1 = ctx.dispatch({"type": "data_batch", "payload": {}})
        v2 = ctx.dispatch({"type": "lineage_run", "payload": {}})
        assert v1.reason == "batch"
        assert v2.reason == "lineage"
