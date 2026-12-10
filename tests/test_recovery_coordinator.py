"""Integration tests for policy rollback, batched replay equivalence, and prediction admission."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from brine_flux.http_api import BrineRouter
from brine_flux.pipeline import BrineFluxCoordinator, ReplayBudget
from brine_flux.pond_state import (
    RecoveryInProgressError,
    ReplayBudgetExceededError,
)


def _fixture() -> dict:
    return json.loads(
        (Path(__file__).resolve().parents[1] / "data" / "brine_batches.json").read_text(encoding="utf-8")
    )


def _renamed(cyc: dict, prefix: str) -> list:
    return [dict(r, reading_key=f"{prefix}-{r['reading_key']}") for r in cyc["readings"]]


def _anomalous(cyc: dict) -> list:
    rows = [dict(r, reading_key=f"AN-{r['reading_key']}", housing_id="NF-H04") for r in cyc["readings"][:2]]
    rows.append(
        {
            "reading_key": "AN-BAD",
            "housing_id": "NF-H09",
            "captured_at": cyc["start_epoch"] + 120,
            "mg_li_ratio": 28.0,
            "transmembrane_bar": 22.0,
            "conductivity_ms": 148.0,
            "brine_temp_c": 21.0,
            "permeate_lmh": 0.4,
            "empty_slot": False,
        }
    )
    return rows


def _agg(eng: BrineFluxCoordinator, cyc: dict, cycle_id: str, readings: list) -> dict:
    return eng.aggregate_cycle(
        cycle_id=cycle_id,
        readings=readings,
        start_epoch=cyc["start_epoch"],
        end_epoch=cyc["end_epoch"],
    )


class TestPolicyRollback(unittest.TestCase):
    def test_switching_back_to_old_policy_restores_historical_parameters(self) -> None:
        cyc = _fixture()
        eng = BrineFluxCoordinator(":memory:")
        try:
            _agg(eng, cyc, "c1", _renamed(cyc, "c1"))
            _agg(eng, cyc, "c2", _renamed(cyc, "c2"))
            historical = eng.live_model_state()
            self.assertNotEqual(historical.theta, tuple(eng._init_theta))

            eng.install_policy(
                {
                    "policy_rev": "nf-mem-v2",
                    "offsets": {"mg_li_ratio": 29.0, "transmembrane_bar": 23.0, "conductivity_ms": 152.0, "brine_temp_c": 22.0},
                    "spreads": {"mg_li_ratio": 4.0, "transmembrane_bar": 2.5, "conductivity_ms": 16.0, "brine_temp_c": 3.0},
                    "step_eta": 0.02,
                }
            )
            _agg(eng, cyc, "c3", _renamed(cyc, "c3"))
            v2_state = eng.live_model_state()
            self.assertEqual(v2_state.policy_rev, "nf-mem-v2")

            # Re-register the OLD revision with its historical parameters.
            eng.install_policy(
                {
                    "policy_rev": "nf-mem-v1",
                    "offsets": {"mg_li_ratio": 28.0, "transmembrane_bar": 22.0, "conductivity_ms": 148.0, "brine_temp_c": 21.0},
                    "spreads": {"mg_li_ratio": 4.5, "transmembrane_bar": 3.0, "conductivity_ms": 18.0, "brine_temp_c": 3.5},
                    "step_eta": 0.03,
                }
            )
            restored = eng.live_model_state()
            self.assertEqual(restored.policy_rev, "nf-mem-v1")
            self.assertEqual(restored.theta, historical.theta)
            self.assertEqual(restored.offset_lmh, historical.offset_lmh)
            self.assertEqual(restored.rev_seq, historical.rev_seq)
        finally:
            eng.close()

    def test_never_calibrated_policy_reports_uncalibrated_and_blocks_prediction(self) -> None:
        eng = BrineFluxCoordinator(":memory:")
        try:
            admission = eng.prediction_admission()
            self.assertEqual(admission.status, "UNCALIBRATED")
            self.assertFalse(admission.usable)
            self.assertIsNone(eng.predict_flux({"mg_li_ratio": 28.0})["prediction_lmh"])
        finally:
            eng.close()


class TestBatchedReplayEquivalence(unittest.TestCase):
    def _build_tainted_engine(self, budget: ReplayBudget) -> BrineFluxCoordinator:
        cyc = _fixture()
        eng = BrineFluxCoordinator(":memory:", replay_budget=budget)
        _agg(eng, cyc, "n1", _renamed(cyc, "n1"))
        _agg(eng, cyc, "late-anomaly", _anomalous(cyc))
        _agg(eng, cyc, "n2", _renamed(cyc, "n2"))
        _agg(eng, cyc, "n3", _renamed(cyc, "n3"))
        return eng

    def test_replayed_normal_cycles_match_engine_that_never_saw_anomaly(self) -> None:
        cyc = _fixture()
        ref = BrineFluxCoordinator(":memory:")
        try:
            _agg(ref, cyc, "n1", _renamed(cyc, "n1"))
            _agg(ref, cyc, "n2", _renamed(cyc, "n2"))
            _agg(ref, cyc, "n3", _renamed(cyc, "n3"))
            ref_head = ref.state_db.latest_checkpoint()

            eng = self._build_tainted_engine(ReplayBudget(max_batch_cycles=1))
            try:
                self.assertGreaterEqual(len(eng.state_db.quarantined_housings()), 1)
                retraction = eng.retract_cycle("late-anomaly")
                self.assertEqual(
                    retraction["recovery_session"]["pending_cycle_ids"], ["n2", "n3"]
                )
                # The clean pre-anomaly head stays live; tainted descendants are hidden but payloads survive.
                self.assertEqual(eng.state_db.latest_checkpoint().cycle_id, "n1")
                self.assertEqual(eng.state_db.load_cycle_payload("n2").cycle_id, "n2")
                self.assertIsNone(eng.state_db.load_cycle_payload("late-anomaly"))

                first = eng.replay_pending_cycles()
                self.assertEqual(first.replayed_cycle_ids, ("n2",))
                self.assertEqual(first.status, "OPEN")
                second = eng.replay_pending_cycles()
                self.assertEqual(second.status, "COMPLETED")
                self.assertTrue(second.reconciled)
                self.assertEqual(second.max_theta_diff, 0.0)
                self.assertEqual(second.max_offset_diff, 0.0)
                self.assertTrue(second.fingerprints_matched)

                healed = eng.state_db.latest_checkpoint()
                self.assertEqual(healed.theta, ref_head.theta)
                self.assertEqual(healed.offset_lmh, ref_head.offset_lmh)
                self.assertEqual(healed.cycle_id, "n3")
                # Replayed lineage chains onto the clean pre-anomaly head.
                self.assertEqual(healed.prev_ckpt_id, eng.state_db.get_receipt("n2").ckpt_id)
                # All stale quarantine verdicts are gone and the fence table is clean.
                self.assertEqual(eng.state_db.quarantined_housings(), [])
                self.assertEqual(eng.prediction_admission().status, "READY")
            finally:
                eng.close()
        finally:
            ref.close()

    def test_recovery_blocks_fresh_aggregation_until_session_completes(self) -> None:
        eng = self._build_tainted_engine(ReplayBudget())
        try:
            cyc = _fixture()
            eng.retract_cycle("late-anomaly")
            with self.assertRaises(RecoveryInProgressError):
                _agg(eng, cyc, "intruder", _renamed(cyc, "intruder"))
            # Drain the session, then aggregation works again.
            report = eng.replay_pending_cycles()
            self.assertTrue(report.reconciled)
            _agg(eng, cyc, "after", _renamed(cyc, "after"))
            self.assertEqual(eng.state_db.latest_checkpoint().cycle_id, "after")
        finally:
            eng.close()

    def test_budget_breach_raises_but_session_remains_resumable(self) -> None:
        # Two pending cycles, one per batch, and a latency cap that trips after the first cycle.
        eng = self._build_tainted_engine(
            ReplayBudget(max_batch_cycles=2, max_batch_ms=0.0, max_peak_mem_kb=512.0)
        )
        try:
            eng.retract_cycle("late-anomaly")
            with self.assertRaises(ReplayBudgetExceededError) as ctx:
                eng.replay_pending_cycles()
            self.assertTrue(ctx.exception.report.blocked_by_budget)
            # Session stays OPEN and can be resumed with a realistic budget.
            self.assertEqual(eng.state_db.open_recovery_session().status, "OPEN")
            eng.replay_budget.max_batch_ms = 400.0
            report = eng.replay_pending_cycles()
            self.assertEqual(report.status, "COMPLETED")
            self.assertTrue(report.reconciled)
        finally:
            eng.close()

    def test_replay_respects_peak_memory_red_line_with_constant_working_set(self) -> None:
        eng = self._build_tainted_engine(
            ReplayBudget(max_batch_cycles=2, max_batch_ms=400.0, max_peak_mem_kb=1.0)
        )
        try:
            eng.retract_cycle("late-anomaly")
            with self.assertRaises(ReplayBudgetExceededError):
                eng.replay_pending_cycles()
        finally:
            eng.close()


class TestPredictionAdmissionLifecycle(unittest.TestCase):
    def test_fallback_prediction_anchors_on_clean_head_during_recovery(self) -> None:
        cyc = _fixture()
        eng = BrineFluxCoordinator(":memory:")
        try:
            _agg(eng, cyc, "n1", _renamed(cyc, "n1"))
            clean_head = eng.state_db.latest_checkpoint()
            _agg(eng, cyc, "late-anomaly", _anomalous(cyc))
            _agg(eng, cyc, "n2", _renamed(cyc, "n2"))

            eng.retract_cycle("late-anomaly")
            admission = eng.prediction_admission()
            self.assertEqual(admission.status, "RECOVERY_FALLBACK")
            self.assertTrue(admission.usable)
            self.assertEqual(admission.anchor_rev_seq, clean_head.rev_seq)
            self.assertEqual(admission.anchor_cycle_id, "n1")

            prediction = eng.predict_flux(
                {"mg_li_ratio": 28.0, "transmembrane_bar": 22.0, "conductivity_ms": 148.0, "brine_temp_c": 21.0}
            )
            self.assertEqual(prediction["anchor_checkpoint"]["cycle_id"], "n1")
            self.assertIsNotNone(prediction["prediction_lmh"])

            eng.replay_pending_cycles()
            self.assertEqual(eng.prediction_admission().status, "READY")
        finally:
            eng.close()

    def test_blocked_when_retraction_wipes_every_live_checkpoint(self) -> None:
        cyc = _fixture()
        eng = BrineFluxCoordinator(":memory:")
        try:
            _agg(eng, cyc, "root", _renamed(cyc, "root"))
            _agg(eng, cyc, "late-anomaly", _anomalous(cyc))
            # Retracting the root invalidates the whole lineage while a replay session stays open,
            # leaving no clean live head for duty control.
            result = eng.retract_cycle("root")
            self.assertIsNotNone(result["recovery_session"])
            self.assertIsNone(eng.state_db.latest_checkpoint())
            admission = eng.prediction_admission()
            self.assertEqual(admission.status, "BLOCKED")
            self.assertFalse(admission.usable)
            self.assertIsNone(eng.predict_flux({"mg_li_ratio": 28.0})["prediction_lmh"])
        finally:
            eng.close()


class TestRecoveryHttpRoutes(unittest.TestCase):
    def test_replay_admission_and_predict_routes(self) -> None:
        cyc = _fixture()
        eng = BrineFluxCoordinator(":memory:")
        router = BrineRouter(eng)
        try:
            router.dispatch("POST", "/brine/v1/aggregate", json.dumps(dict(cyc, cycle_id="n1", readings=_renamed(cyc, "n1"))).encode())
            router.dispatch(
                "POST",
                "/brine/v1/aggregate",
                json.dumps(dict(cyc, cycle_id="late-anomaly", readings=_anomalous(cyc))).encode(),
            )
            router.dispatch("POST", "/brine/v1/aggregate", json.dumps(dict(cyc, cycle_id="n2", readings=_renamed(cyc, "n2"))).encode())

            code, ret = router.dispatch(
                "POST", "/brine/v1/retract", json.dumps({"mode": "retract", "cycle_id": "late-anomaly"}).encode()
            )
            self.assertEqual(code, 200)
            self.assertIn("recovery_session", ret)

            code, blocked = router.dispatch(
                "POST", "/brine/v1/aggregate", json.dumps(dict(cyc, cycle_id="intruder")).encode()
            )
            self.assertEqual(code, 409)
            self.assertEqual(blocked["err"], "recovery_in_progress")

            code, rep = router.dispatch("POST", "/brine/v1/replay", json.dumps({"max_cycles": 1}).encode())
            self.assertEqual(code, 200)
            self.assertTrue(rep["reconciled"])

            code, adm = router.dispatch("GET", "/brine/v1/prediction-admission")
            self.assertEqual(code, 200)
            self.assertEqual(adm["status"], "READY")
        finally:
            eng.close()


if __name__ == "__main__":
    unittest.main()
