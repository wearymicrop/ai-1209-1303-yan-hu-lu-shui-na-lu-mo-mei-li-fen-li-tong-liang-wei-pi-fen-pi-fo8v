"""Tests for precise late-cycle retraction, payload retention, and recovery sessions."""

from __future__ import annotations

import unittest

from brine_flux.pond_state import (
    CyclePayloadRow,
    MembranePolicyVersion,
    PondStateDB,
    RecoveryInProgressError,
)


def _policy(rev: str = "nf-mem-v1") -> MembranePolicyVersion:
    return MembranePolicyVersion(
        policy_rev=rev,
        offsets={"mg_li_ratio": 28.0, "transmembrane_bar": 22.0, "conductivity_ms": 148.0, "brine_temp_c": 21.0},
        spreads={"mg_li_ratio": 4.5, "transmembrane_bar": 3.0, "conductivity_ms": 18.0, "brine_temp_c": 3.5},
        step_eta=0.03,
        l2_penalty=0.002,
        norm_clip=4.0,
    )


def _commit(db: PondStateDB, cycle_id: str, seq: int, theta: float, *, quarantine: bool = False) -> None:
    db.persist_cycle_checkpoint(
        cycle_id=cycle_id,
        policy_rev="nf-mem-v1",
        theta=(theta, 0.4, -0.2, 0.1),
        offset_lmh=24.0 + theta,
        valid_count=6,
        fingerprint=f"fp-{cycle_id}",
        expected_rev_seq=seq - 1,
        quarantined=[("NF-H04", "flux_physical_envelope_violation", 9.9)] if quarantine else (),
        ingest_payload={
            "start_epoch": 1000,
            "end_epoch": 2000,
            "chunk_size": 3,
            "pad_tail_chunk": False,
            "readings": [{"reading_key": cycle_id, "housing_id": "NF-H01", "permeate_lmh": 24.5}],
        },
    )


class TestPreciseRetraction(unittest.TestCase):
    def setUp(self) -> None:
        self.db = PondStateDB(":memory:")
        self.db.save_policy_version(_policy(), enable=True)

    def tearDown(self) -> None:
        self.db.dispose()

    def test_retraction_marks_descendants_but_keeps_payloads_for_replay(self) -> None:
        _commit(self.db, "c1", 1, -0.1)
        _commit(self.db, "c2-anom", 2, -0.2, quarantine=True)
        _commit(self.db, "c3-normal", 3, -0.3)
        _commit(self.db, "c4-normal", 4, -0.4)

        result = self.db.plan_retraction("c2-anom", cause="late_anomaly")
        self.assertEqual(result.cut_seq, 2)
        self.assertEqual(result.invalidated_cycle_ids, ("c2-anom", "c3-normal", "c4-normal"))
        # The normal cycles survive as stored payloads; only the anomaly payload is dropped from replay.
        self.assertIsNone(self.db.load_cycle_payload("c2-anom"))
        self.assertEqual(self.db.load_cycle_payload("c3-normal").cycle_id, "c3-normal")
        self.assertEqual(self.db.load_cycle_payload("c4-normal").cycle_id, "c4-normal")

        session = result.recovery_session
        self.assertIsNotNone(session)
        self.assertEqual(session.pending_cycle_ids, ("c3-normal", "c4-normal"))
        self.assertEqual(session.total_pending, 2)
        self.assertEqual(session.status, "OPEN")
        self.assertEqual(self.db.open_recovery_session().session_id, session.session_id)

        # Head rolls back to the clean pre-anomaly checkpoint.
        self.assertEqual(result.head_checkpoint.cycle_id, "c1")
        self.assertIsNone(self.db.get_receipt("c3-normal"))

    def test_stale_quarantine_of_entire_invalidated_lineage_is_purged(self) -> None:
        _commit(self.db, "c1", 1, -0.1)
        _commit(self.db, "c2-anom", 2, -0.2, quarantine=True)
        _commit(self.db, "c3-normal", 3, -0.3, quarantine=True)
        self.assertEqual(len(self.db.quarantined_housings()), 2)

        self.db.plan_retraction("c2-anom")
        self.assertEqual(self.db.quarantined_housings(), [])

    def test_unknown_cycle_retraction_is_idempotent_noop_without_session(self) -> None:
        _commit(self.db, "c1", 1, -0.1)
        result = self.db.plan_retraction("missing")
        self.assertIsNone(result.cut_seq)
        self.assertIsNone(result.recovery_session)
        self.assertIsNone(self.db.open_recovery_session())
        self.assertEqual(result.head_checkpoint.cycle_id, "c1")
        self.assertEqual(len(self.db.history_checkpoints()), 1)

    def test_fresh_commit_is_blocked_while_recovery_session_stays_open(self) -> None:
        _commit(self.db, "c1", 1, -0.1)
        _commit(self.db, "c2-anom", 2, -0.2)
        _commit(self.db, "c3-normal", 3, -0.3)
        self.db.plan_retraction("c2-anom")
        with self.assertRaises(RecoveryInProgressError):
            _commit(self.db, "intruder", 9, -0.9)

    def test_replayed_checkpoint_rebuilds_lineage_and_closes_session(self) -> None:
        _commit(self.db, "c1", 1, -0.1)
        _commit(self.db, "c2-anom", 2, -0.2)
        _commit(self.db, "c3-normal", 3, -0.3)
        plan = self.db.plan_retraction("c2-anom")
        sid = plan.recovery_session.session_id

        ckpt = self.db.record_replayed_checkpoint(
            session_id=sid,
            cycle_id="c3-normal",
            policy_rev="nf-mem-v1",
            theta=(-0.31, 0.41, -0.21, 0.11),
            offset_lmh=24.31,
            valid_count=6,
            fingerprint="fp-c3-normal",
            quarantined=(),
            report_meta={"replay": True},
        )
        # rev_seq remains globally monotonic: the retracted seqs 2..3 are never reused.
        self.assertEqual(ckpt.rev_seq, 4)
        self.assertEqual(ckpt.prev_ckpt_id, plan.head_checkpoint.ckpt_id)
        closed = self.db.get_recovery_session(sid)
        self.assertEqual(closed.status, "COMPLETED")
        self.assertEqual(closed.replayed_count, 1)
        self.assertIsNone(self.db.open_recovery_session())
        # New cycles are accepted again after recovery closes, chaining on the replayed head.
        _commit(self.db, "c4", 5, -0.4)
        self.assertEqual(self.db.latest_checkpoint().cycle_id, "c4")

    def test_replay_accepts_supplied_payload_persisted_for_replay(self) -> None:
        row = CyclePayloadRow(
            cycle_id="supplied",
            ckpt_id="",
            policy_rev="nf-mem-v1",
            rev_seq=0,
            start_epoch=1,
            end_epoch=2,
            chunk_size=2,
            pad_tail_chunk=False,
            readings=[{"reading_key": "k"}],
        )
        self.db.save_cycle_payload(row)
        loaded = self.db.load_cycle_payload("supplied")
        self.assertEqual(loaded.readings, [{"reading_key": "k"}])
        self.assertEqual(loaded.chunk_size, 2)


if __name__ == "__main__":
    unittest.main()
