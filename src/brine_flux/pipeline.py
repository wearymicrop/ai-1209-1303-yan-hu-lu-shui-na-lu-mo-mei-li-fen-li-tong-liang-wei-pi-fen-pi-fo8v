"""End-to-end brine nanofiltration aggregation coordinator across M1..M7."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time
import tracemalloc
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from brine_flux.flux_stepper import FluxModelState, FluxWeightStepper
from brine_flux.fouling_fence import FoulingFenceRules, MembraneFoulingFence
from brine_flux.ion_ratio import IonRatioScaler
from brine_flux.membrane_fold import MembraneRationalFolder
from brine_flux.permeate_check import PermeateConsistencyChecker
from brine_flux.pond_state import (
    MembranePolicyVersion,
    PondStateDB,
    PredictionAdmission,
    RecoveryInProgressError,
    RecoverySession,
    ReplayBatchReport,
    ReplayBudgetExceededError,
    RetractionResult,
)
from brine_flux.pond_state.contracts import (
    PREDICTION_BLOCKED,
    PREDICTION_READY,
    PREDICTION_RECOVERY_FALLBACK,
    PREDICTION_UNCALIBRATED,
)
from brine_flux.saline_feed import EpochGateConfig, SalineFeedIngestor


def locate_data_directory() -> Path:
    return Path(__file__).resolve().parents[2] / "data"


class ReplayBudget:
    """Production red lines for one replay batch (latency and peak memory)."""

    def __init__(self, max_batch_cycles: int = 8, max_batch_ms: float = 400.0, max_peak_mem_kb: float = 512.0) -> None:
        self.max_batch_cycles = int(max_batch_cycles)
        self.max_batch_ms = float(max_batch_ms)
        self.max_peak_mem_kb = float(max_peak_mem_kb)

    def serialize(self) -> Dict[str, object]:
        return {
            "max_batch_cycles": self.max_batch_cycles,
            "max_batch_ms": self.max_batch_ms,
            "max_peak_mem_kb": self.max_peak_mem_kb,
        }


class BrineFluxCoordinator:
    """Coordinates pond_state, saline_feed, ion_ratio, membrane_fold, fouling_fence, and stepping."""

    def __init__(
        self,
        db_uri: str | Path = ":memory:",
        policy_json_path: Optional[Path] = None,
        replay_budget: Optional[ReplayBudget] = None,
    ) -> None:
        self._db = PondStateDB(db_uri)
        p_path = policy_json_path or (locate_data_directory() / "brine_policy.json")
        self._defaults = json.loads(p_path.read_text(encoding="utf-8"))
        self._fence_rules = FoulingFenceRules(**self._defaults["fouling_rules"])
        self._init_theta = tuple(float(v) for v in self._defaults["init_theta"])
        self._init_offset = float(self._defaults["init_offset_lmh"])
        self._replay_budget = replay_budget or ReplayBudget()
        self._bootstrap_policy()
        cur_policy = self._db.active_policy()
        self._stepper = FluxWeightStepper(cur_policy, rev_seq=self.current_rev_seq())

    @property
    def state_db(self) -> PondStateDB:
        return self._db

    @property
    def fence_rules(self) -> FoulingFenceRules:
        return self._fence_rules

    @property
    def replay_budget(self) -> ReplayBudget:
        return self._replay_budget

    def close(self) -> None:
        self._db.dispose()

    def current_rev_seq(self) -> int:
        ckpt = self._db.latest_checkpoint()
        return ckpt.rev_seq if ckpt is not None else 0

    def live_model_state(self) -> FluxModelState:
        """Return the calibrated state for the active policy, preserving its historical lineage.

        Switching back to an older policy_rev must re-anchor on that policy's last live
        checkpoint instead of silently resetting theta/offset to the factory initial values.
        Only a policy that has *never* committed a cycle starts from the bootstrap parameters.
        """
        policy = self._db.active_policy()
        own = self._db.latest_checkpoint_for_policy(policy.policy_rev)
        if own is not None:
            return FluxModelState(policy.policy_rev, own.rev_seq, own.theta, own.offset_lmh)
        head = self._db.latest_checkpoint()
        seq = head.rev_seq if head is not None else 0
        return FluxModelState(policy.policy_rev, seq, self._init_theta, self._init_offset)

    def install_policy(self, data: Mapping[str, Any], enable: bool = True) -> Dict[str, Any]:
        pol = MembranePolicyVersion(
            policy_rev=str(data["policy_rev"]),
            offsets={k: float(v) for k, v in data["offsets"].items()},
            spreads={k: float(v) for k, v in data["spreads"].items()},
            step_eta=float(data.get("step_eta", 0.03)),
            l2_penalty=float(data.get("l2_penalty", 0.002)),
            norm_clip=float(data.get("norm_clip", 4.0)),
            enabled=enable,
        )
        stored = self._db.save_policy_version(pol, enable=enable)
        switch_rec = self._stepper.activate_policy(stored, self.current_rev_seq()) if enable else None
        return {
            "policy": stored.serialize(),
            "buffer_switch": asdict(switch_rec) if switch_rec is not None else None,
        }

    def aggregate_cycle(
        self,
        *,
        cycle_id: str,
        readings: Sequence[Mapping[str, Any]],
        start_epoch: Optional[int] = None,
        end_epoch: Optional[int] = None,
        chunk_size: int = 4,
        pad_tail_chunk: bool = False,
        expected_rev_seq: Optional[int] = None,
        policy_rev: Optional[str] = None,
    ) -> Dict[str, Any]:
        policy = self._db.read_policy(policy_rev) if policy_rev else self._db.active_policy()
        self._stepper.activate_policy(policy, self.current_rev_seq())

        receipt = self._db.get_receipt(cycle_id)
        if receipt is not None:
            found = next((c for c in self._db.history_checkpoints() if c.ckpt_id == receipt.ckpt_id), self._db.latest_checkpoint())
            return {
                "cycle_id": cycle_id,
                "from_replay_receipt": True,
                "checkpoint": found.serialize() if found else None,
                "report": receipt.report_meta,
            }

        t_start = int(start_epoch if start_epoch is not None else self._defaults["start_epoch"])
        t_end = int(end_epoch if end_epoch is not None else self._defaults["end_epoch"])
        used_chunk = max(1, int(chunk_size))
        feed = SalineFeedIngestor(policy).build_feed_batch(
            cycle_id, readings, EpochGateConfig(t_start, t_end, used_chunk, pad_tail_chunk)
        )
        scaled_chunks = IonRatioScaler(policy).scale_feed(feed)
        model_now = self._model_state_for_policy(policy)

        raw_fold = MembraneRationalFolder(policy).fold_chunks(scaled_chunks, model_now.theta, model_now.offset_lmh)
        fenced = MembraneFoulingFence(policy, self._fence_rules).inspect_fold(raw_fold)

        self._stepper.clear_buffer(model_now.rev_seq)
        self._stepper.accumulate_fold(fenced.fenced_fold)
        upd = self._stepper.commit_step(model_now)

        report_meta = {
            "valid_readings": fenced.fenced_fold.valid_count,
            "empty_slots_ignored": feed.empty_slot_count,
            "future_blocked": len(feed.future_blocked),
            "late_isolated": len(feed.late_isolated),
            "quarantined_housings": list(fenced.quarantined_ids),
            "downweighted_housings": list(fenced.downweighted_ids),
            "high_salinity_kept": list(fenced.high_salinity_kept_ids),
            "raw_l2_norm": upd.raw_l2_norm,
            "clip_triggered": upd.clip_triggered,
        }
        ingest_payload = {
            "start_epoch": t_start,
            "end_epoch": t_end,
            "chunk_size": used_chunk,
            "pad_tail_chunk": bool(pad_tail_chunk),
            "readings": [dict(r) if isinstance(r, Mapping) else asdict(r) for r in readings],
        }
        ckpt, replayed = self._db.persist_cycle_checkpoint(
            cycle_id=cycle_id,
            policy_rev=policy.policy_rev,
            theta=upd.updated.theta,
            offset_lmh=upd.updated.offset_lmh,
            valid_count=fenced.fenced_fold.valid_count,
            fingerprint=feed.fingerprint,
            expected_rev_seq=expected_rev_seq,
            quarantined=fenced.quarantine_rows(),
            report_meta=report_meta,
            ingest_payload=ingest_payload,
        )
        return {
            "cycle_id": cycle_id,
            "from_replay_receipt": replayed,
            "checkpoint": ckpt.serialize(),
            "report": report_meta,
            "housing_verdicts": [asdict(v) for v in fenced.verdicts],
        }

    def verify_cycle(
        self,
        *,
        cycle_id: str,
        readings: Sequence[Mapping[str, Any]],
        start_epoch: Optional[int] = None,
        end_epoch: Optional[int] = None,
    ) -> Dict[str, Any]:
        policy = self._db.active_policy()
        t_start = int(start_epoch if start_epoch is not None else self._defaults["start_epoch"])
        t_end = int(end_epoch if end_epoch is not None else self._defaults["end_epoch"])
        base = self._model_state_for_policy(policy)
        checker = PermeateConsistencyChecker(policy, self._fence_rules)
        parity = checker.audit_five_ways(readings, t_start, t_end, base)
        full_ev = parity.evaluations["full_cycle"]
        post_state = FluxModelState(policy.policy_rev, base.rev_seq + 1, full_ev.theta, full_ev.offset_lmh)
        balance = checker.check_cycle_balance(cycle_id, readings, t_start, t_end, base, post_state)
        return {"five_way": parity.as_summary(), "balance": asdict(balance)}

    def retract_cycle(self, cycle_id: str, cause: str = "api_retract") -> Dict[str, Any]:
        result = self._db.plan_retraction(cycle_id, cause=cause)
        payload = {
            "retracted_cycle_id": result.retracted_cycle_id,
            "current_checkpoint": result.head_checkpoint.serialize() if result.head_checkpoint is not None else None,
            "invalidated_cycle_ids": list(result.invalidated_cycle_ids),
            "recovery_session": self._session_brief(result.recovery_session),
        }
        # Auto-replay is intentionally not triggered here: duty pressure regulation cannot wait
        # for a full replay, so the retraction entry only opens the recovery session and lets
        # replay proceed in bounded batches via replay_pending_cycles().
        return payload

    def replay_pending_cycles(
        self,
        *,
        session_id: Optional[str] = None,
        max_cycles: Optional[int] = None,
        budget: Optional[ReplayBudget] = None,
        supplied_payloads: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
    ) -> ReplayBatchReport:
        """Replay normal cycles in streaming batches; memory stays at one-cycle working set."""
        budget = budget or self._replay_budget
        session = self._require_open_session(session_id)
        cap = budget.max_batch_cycles if max_cycles is None else min(int(max_cycles), budget.max_batch_cycles)
        if cap <= 0:
            raise ValueError("replay batch size must be positive")

        supplied = dict(supplied_payloads or {})
        planned = list(session.pending_cycle_ids[:cap])
        if not planned:
            return self._empty_replay_report(session)

        owns_trace = not tracemalloc.is_tracing()
        if owns_trace:
            tracemalloc.start()
        t_begin = time.perf_counter()
        replayed: List[str] = []
        max_theta_diff = 0.0
        max_offset_diff = 0.0
        fingerprints_ok = True
        blocked = False

        try:
            for cid in planned:
                if len(replayed) >= cap:
                    break
                payload = self._db.load_cycle_payload(cid)
                if payload is None and cid in supplied:
                    payload = self._payload_from_supply(cid, supplied[cid])
                if payload is None:
                    raise KeyError(f"stored ingestion payload missing for cycle {cid}; supply it and retry")

                elapsed_ms = (time.perf_counter() - t_begin) * 1000.0
                if elapsed_ms > budget.max_batch_ms:
                    blocked = True
                    break
                _, peak_b = tracemalloc.get_traced_memory()
                if peak_b / 1024.0 > budget.max_peak_mem_kb:
                    blocked = True
                    break

                result = self._replay_one_cycle(session.session_id, payload)
                replayed.append(cid)
                max_theta_diff = max(max_theta_diff, result[0])
                max_offset_diff = max(max_offset_diff, result[1])
                fingerprints_ok = fingerprints_ok and result[2]
        finally:
            duration = max(1e-9, time.perf_counter() - t_begin)
            _, peak_b = tracemalloc.get_traced_memory()
            if owns_trace:
                tracemalloc.stop()

        refreshed = self._require_open_session(session.session_id, allow_closed=True)
        reconciled = (not blocked) and refreshed.status == "COMPLETED" and fingerprints_ok
        report = ReplayBatchReport(
            session_id=refreshed.session_id,
            replayed_cycle_ids=tuple(replayed),
            replayed_count=len(replayed),
            total_pending=refreshed.total_pending,
            remaining_count=len(refreshed.pending_cycle_ids),
            status=refreshed.status,
            blocked_by_budget=blocked,
            max_theta_diff=max_theta_diff,
            max_offset_diff=max_offset_diff,
            fingerprints_matched=fingerprints_ok,
            reconciled=reconciled,
            peak_mem_kb=peak_b / 1024.0,
            duration_sec=duration,
        )
        if blocked:
            raise ReplayBudgetExceededError(
                f"replay batch red line reached after {len(replayed)} cycle(s); "
                f"resume with another replay_pending_cycles call",
                report=report,
            )
        return report

    def prediction_admission(self, feature_channels: Optional[Mapping[str, float]] = None) -> PredictionAdmission:
        """Decide which flux predictions duty pressure regulation may trust during recovery.

        The system (not the operator) owns this decision. Rules, in order:
        1. BLOCKED while a replay session is open and no clean live head exists — every prior
           prediction descends from retracted, tainted checkpoints.
        2. RECOVERY_FALLBACK while replay is still open but a clean head exists — predictions
           anchored at the pre-anomaly head are usable, flagged as frozen fallback because they
           do not yet include the pending normal cycles.
        3. UNCALIBRATED when the active policy has no committed checkpoint of its own (e.g. a
           freshly installed revision) — factory initial parameters are not measurement-derived.
        4. READY once recovery is closed and the active policy has a live calibrated checkpoint.
        """
        policy = self._db.active_policy()
        head = self._db.latest_checkpoint()
        session = self._db.open_recovery_session()

        if head is None and session is not None:
            # Recovery open and no clean lineage survives: every prior prediction is tainted.
            return PredictionAdmission(
                PREDICTION_BLOCKED, False, policy.policy_rev, None, None,
                "recovery open and no clean checkpoint survives retraction; all prior lineages are tainted",
                session,
            )
        if session is not None:
            return PredictionAdmission(
                PREDICTION_RECOVERY_FALLBACK, True, head.policy_rev, head.rev_seq, head.cycle_id,
                "replay pending; predictions are frozen at the last pre-anomaly clean checkpoint and must "
                "not absorb retracted cycles",
                session,
            )
        if head is None:
            return PredictionAdmission(
                PREDICTION_UNCALIBRATED, False, policy.policy_rev, None, None,
                "no committed checkpoint exists; factory initial theta is not measurement-derived",
                None,
            )
        own = self._db.latest_checkpoint_for_policy(policy.policy_rev)
        if own is None:
            return PredictionAdmission(
                PREDICTION_UNCALIBRATED, False, policy.policy_rev,
                head.rev_seq if head is not None else None,
                head.cycle_id if head is not None else None,
                f"policy {policy.policy_rev} has no committed checkpoint; initial theta is uncalibrated",
                None,
            )
        return PredictionAdmission(
            PREDICTION_READY, True, policy.policy_rev, own.rev_seq, own.cycle_id,
            "active policy has a live calibrated checkpoint and no recovery is in progress",
            None,
        )

    def predict_flux(self, feature_channels: Mapping[str, float]) -> Dict[str, Any]:
        admission = self.prediction_admission()
        response: Dict[str, Any] = {"admission": admission.serialize()}
        if not admission.usable or admission.anchor_rev_seq is None:
            response["prediction_lmh"] = None
            return response
        ckpt = self._db.latest_checkpoint()
        if ckpt is None:
            response["prediction_lmh"] = None
            return response
        ordered = tuple(float(feature_channels.get(k, 0.0)) for k in self._defaults["offsets"])
        state = FluxModelState(ckpt.policy_rev, ckpt.rev_seq, ckpt.theta, ckpt.offset_lmh)
        response["prediction_lmh"] = state.predict_flux(ordered)
        response["anchor_checkpoint"] = ckpt.serialize()
        return response

    def state_report(self) -> Dict[str, Any]:
        pol = self._db.active_policy()
        latest = self._db.latest_checkpoint()
        session = self._db.open_recovery_session()
        admission = self.prediction_admission()
        return {
            "active_policy": pol.serialize(),
            "latest_checkpoint": latest.serialize() if latest is not None else None,
            "checkpoint_count": len(self._db.history_checkpoints()),
            "quarantined_housings": [asdict(q) for q in self._db.quarantined_housings()],
            "audit_log": [asdict(a) for a in self._db.audit_entries()],
            "recovery_session": self._session_brief(session),
            "prediction_admission": admission.serialize(),
            "replay_budget": self._replay_budget.serialize(),
        }

    # ------------------------------------------------------------------ internal helpers

    def _model_state_for_policy(self, policy: MembranePolicyVersion) -> FluxModelState:
        own = self._db.latest_checkpoint_for_policy(policy.policy_rev)
        if own is not None:
            return FluxModelState(policy.policy_rev, own.rev_seq, own.theta, own.offset_lmh)
        head = self._db.latest_checkpoint()
        seq = head.rev_seq if head is not None else 0
        return FluxModelState(policy.policy_rev, seq, self._init_theta, self._init_offset)

    def _replay_one_cycle(
        self,
        session_id: str,
        payload_row: Any,
    ) -> Tuple[float, float, bool]:
        """Deterministically recompute one cycle exactly as if the anomalous data never arrived."""
        cid = payload_row.cycle_id
        policy = self._db.read_policy(payload_row.policy_rev)
        base = self._model_state_for_policy(policy)

        feed = SalineFeedIngestor(policy).build_feed_batch(
            cid,
            payload_row.readings,
            EpochGateConfig(
                payload_row.start_epoch,
                payload_row.end_epoch,
                max(1, payload_row.chunk_size),
                payload_row.pad_tail_chunk,
            ),
        )
        scaled = IonRatioScaler(policy).scale_feed(feed)
        raw_fold = MembraneRationalFolder(policy).fold_chunks(scaled, base.theta, base.offset_lmh)
        fenced = MembraneFoulingFence(policy, self._fence_rules).inspect_fold(raw_fold)

        stepper = FluxWeightStepper(policy, rev_seq=base.rev_seq)
        stepper.accumulate_fold(fenced.fenced_fold)
        upd = stepper.commit_step(base)

        report_meta = {
            "valid_readings": fenced.fenced_fold.valid_count,
            "empty_slots_ignored": feed.empty_slot_count,
            "future_blocked": len(feed.future_blocked),
            "late_isolated": len(feed.late_isolated),
            "quarantined_housings": list(fenced.quarantined_ids),
            "downweighted_housings": list(fenced.downweighted_ids),
            "high_salinity_kept": list(fenced.high_salinity_kept_ids),
            "raw_l2_norm": upd.raw_l2_norm,
            "clip_triggered": upd.clip_triggered,
            "replay": True,
        }
        ckpt = self._db.record_replayed_checkpoint(
            session_id=session_id,
            cycle_id=cid,
            policy_rev=policy.policy_rev,
            theta=upd.updated.theta,
            offset_lmh=upd.updated.offset_lmh,
            valid_count=fenced.fenced_fold.valid_count,
            fingerprint=feed.fingerprint,
            quarantined=fenced.quarantine_rows(),
            report_meta=report_meta,
        )
        # Reconciliation against the pristine path: the fingerprint proves the same canonical
        # rows fed the fold, and exact Fraction arithmetic then guarantees bit-identical theta.
        stored_receipt = self._db.get_receipt(cid)
        fp_match = stored_receipt is not None and stored_receipt.fingerprint == feed.fingerprint
        # Compare against an independent shadow recomputation from the same clean base state.
        shadow = self._shadow_recompute(policy, payload_row, base)
        theta_diff = max((abs(a - b) for a, b in zip(ckpt.theta, shadow[0])), default=0.0)
        offset_diff = abs(ckpt.offset_lmh - shadow[1])
        return theta_diff, offset_diff, fp_match

    def _shadow_recompute(self, policy: MembranePolicyVersion, payload_row: Any, base: FluxModelState) -> Tuple[Tuple[float, ...], float]:
        """Independent single-shot full-cycle path (chunk_size=N) used purely as reconciliation oracle."""
        feed = SalineFeedIngestor(policy).build_feed_batch(
            f"shadow-{payload_row.cycle_id}",
            payload_row.readings,
            EpochGateConfig(payload_row.start_epoch, payload_row.end_epoch, max(1, len(payload_row.readings))),
        )
        scaled = IonRatioScaler(policy).scale_feed(feed)
        raw_fold = MembraneRationalFolder(policy).fold_chunks(scaled, base.theta, base.offset_lmh)
        fenced = MembraneFoulingFence(policy, self._fence_rules).inspect_fold(raw_fold)
        stepper = FluxWeightStepper(policy, rev_seq=base.rev_seq)
        stepper.accumulate_fold(fenced.fenced_fold)
        upd = stepper.commit_step(base)
        return upd.updated.theta, upd.updated.offset_lmh

    def _require_open_session(self, session_id: Optional[str], allow_closed: bool = False) -> RecoverySession:
        if session_id is None:
            session = self._db.open_recovery_session()
            if session is None:
                raise KeyError("no open recovery session; retract an anomalous cycle first")
            return session
        session = self._db.get_recovery_session(session_id)
        if session is None:
            raise KeyError(f"recovery session not found: {session_id}")
        if session.status != "OPEN" and not allow_closed:
            raise RecoveryInProgressError(f"recovery session {session_id} already {session.status}")
        return session

    def _payload_from_supply(self, cycle_id: str, readings: Sequence[Mapping[str, Any]]) -> Any:
        from brine_flux.pond_state import CyclePayloadRow

        t_start = int(self._defaults["start_epoch"])
        t_end = int(self._defaults["end_epoch"])
        row = CyclePayloadRow(
            cycle_id=cycle_id,
            ckpt_id="",
            policy_rev=self._db.active_policy().policy_rev,
            rev_seq=0,
            start_epoch=t_start,
            end_epoch=t_end,
            chunk_size=4,
            pad_tail_chunk=False,
            readings=[dict(r) for r in readings],
        )
        self._db.save_cycle_payload(row)
        return row

    @staticmethod
    def _empty_replay_report(session: RecoverySession) -> ReplayBatchReport:
        done = session.status == "COMPLETED"
        return ReplayBatchReport(
            session_id=session.session_id,
            replayed_cycle_ids=(),
            replayed_count=0,
            total_pending=session.total_pending,
            remaining_count=0,
            status=session.status,
            blocked_by_budget=False,
            max_theta_diff=0.0,
            max_offset_diff=0.0,
            fingerprints_matched=True,
            reconciled=done,
            peak_mem_kb=0.0,
            duration_sec=0.0,
        )

    @staticmethod
    def _session_brief(session: Optional[RecoverySession]) -> Optional[Dict[str, object]]:
        if session is None:
            return None
        return {
            "session_id": session.session_id,
            "retracted_cycle_id": session.retracted_cycle_id,
            "cut_seq": session.cut_seq,
            "total_pending": session.total_pending,
            "replayed_count": session.replayed_count,
            "pending_cycle_ids": list(session.pending_cycle_ids),
            "status": session.status,
            "cause": session.cause,
        }

    def _bootstrap_policy(self) -> None:
        try:
            self._db.active_policy()
        except KeyError:
            self._db.save_policy_version(
                MembranePolicyVersion(
                    policy_rev=str(self._defaults["policy_rev"]),
                    offsets={k: float(v) for k, v in self._defaults["offsets"].items()},
                    spreads={k: float(v) for k, v in self._defaults["spreads"].items()},
                    step_eta=float(self._defaults["step_eta"]),
                    l2_penalty=float(self._defaults["l2_penalty"]),
                    norm_clip=float(self._defaults["norm_clip"]),
                    enabled=True,
                ),
                enable=True,
            )
