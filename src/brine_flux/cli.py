"""Command-line interface for brine_flux demo, bench, fault-replay, and HTTP serve."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional

from brine_flux.http_api import start_brine_http_server
from brine_flux.permeate_check import PermeateConsistencyChecker
from brine_flux.pipeline import BrineFluxCoordinator, ReplayBudget, locate_data_directory
from brine_flux.pond_state import ReplayBudgetExceededError


def _load_fixture_cycle() -> Dict[str, object]:
    src = locate_data_directory() / "brine_batches.json"
    return json.loads(src.read_text(encoding="utf-8"))


def cli_demo(db_uri: str = ":memory:") -> Dict[str, object]:
    cyc = _load_fixture_cycle()
    eng = BrineFluxCoordinator(db_uri=db_uri)
    try:
        agg = eng.aggregate_cycle(
            cycle_id=str(cyc["cycle_id"]),
            readings=cyc["readings"],  # type: ignore[arg-type]
            start_epoch=int(cyc["start_epoch"]),  # type: ignore[arg-type]
            end_epoch=int(cyc["end_epoch"]),  # type: ignore[arg-type]
            chunk_size=3,
        )
        ver = eng.verify_cycle(
            cycle_id=str(cyc["cycle_id"]),
            readings=cyc["readings"],  # type: ignore[arg-type]
            start_epoch=int(cyc["start_epoch"]),  # type: ignore[arg-type]
            end_epoch=int(cyc["end_epoch"]),  # type: ignore[arg-type]
        )
        return {"op": "demo", "aggregate": agg, "verify": ver}
    finally:
        eng.close()


def cli_bench(items: int, batches: int) -> Dict[str, object]:
    eng = BrineFluxCoordinator(db_uri=":memory:")
    try:
        checker = PermeateConsistencyChecker(eng.state_db.active_policy(), eng.fence_rules)
        snap = checker.run_linear_benchmark(items, batches, eng.live_model_state())
        return {"op": "bench", "snapshot": snap.as_summary()}
    finally:
        eng.close()


def cli_fault_replay() -> Dict[str, object]:
    cyc = _load_fixture_cycle()
    eng = BrineFluxCoordinator(db_uri=":memory:")
    try:
        checker = PermeateConsistencyChecker(eng.state_db.active_policy(), eng.fence_rules)
        diag = checker.run_fault_replay(
            cyc["readings"],  # type: ignore[arg-type]
            int(cyc["start_epoch"]),  # type: ignore[arg-type]
            int(cyc["end_epoch"]),  # type: ignore[arg-type]
            eng.live_model_state(),
        )
        return {"op": "fault-replay", "diagnostics": asdict(diag)}
    finally:
        eng.close()


def _make_cycle(cycle_id: str, readings: List[Dict[str, object]], cyc: Dict[str, object]) -> Dict[str, object]:
    return {
        "cycle_id": cycle_id,
        "readings": readings,
        "start_epoch": int(cyc["start_epoch"]),  # type: ignore[arg-type]
        "end_epoch": int(cyc["end_epoch"]),  # type: ignore[arg-type]
    }


def cli_recovery_demo(max_batch_cycles: int = 1) -> Dict[str, object]:
    """Drive the full late-anomaly story: policy rollback, retraction, batched replay, admission."""
    cyc = _load_fixture_cycle()
    base_readings = list(cyc["readings"])  # type: ignore[arg-type]
    # A later anomalous cycle injects an out-of-envelope flux value (fouling false alarm source).
    anomalous = [
        dict(r, reading_key=f"AN-{r['reading_key']}", housing_id="NF-H04")  # type: ignore[index]
        for r in base_readings[:2]
    ] + [
        {
            "reading_key": "AN-BAD", "housing_id": "NF-H04",
            "captured_at": int(cyc["start_epoch"]) + 3600,  # type: ignore[index]
            "mg_li_ratio": 30.0, "transmembrane_bar": 23.0, "conductivity_ms": 150.0,
            "brine_temp_c": 21.5, "permeate_lmh": 0.4, "empty_slot": False,
        }
    ]
    normal_a = [dict(r, reading_key=f"A-{r['reading_key']}") for r in base_readings]  # type: ignore[index]
    normal_b = [dict(r, reading_key=f"B-{r['reading_key']}") for r in base_readings]  # type: ignore[index]

    eng = BrineFluxCoordinator(db_uri=":memory:", replay_budget=ReplayBudget(max_batch_cycles=max_batch_cycles))
    try:
        # Reference engine that never receives the anomalous data.
        ref = BrineFluxCoordinator(db_uri=":memory:")
        try:
            ref.aggregate_cycle(**_make_cycle("norm-a", normal_a, cyc))
            ref.aggregate_cycle(**_make_cycle("norm-b", normal_b, cyc))
            ref_head = ref.state_db.latest_checkpoint()

            eng.aggregate_cycle(**_make_cycle("norm-a", normal_a, cyc))
            pol_before = eng.live_model_state()
            eng.aggregate_cycle(**_make_cycle("late-anomaly", anomalous, cyc))
            eng.aggregate_cycle(**_make_cycle("norm-b", normal_b, cyc))
            tainted_head = eng.state_db.latest_checkpoint()
            tainted_quarantine = len(eng.state_db.quarantined_housings())

            retraction = eng.retract_cycle("late-anomaly", cause="late_anomaly_withdrawal")
            admission_during = eng.prediction_admission().serialize()

            batches: List[Dict[str, object]] = []
            while True:
                try:
                    report = eng.replay_pending_cycles(max_cycles=max_batch_cycles)
                except ReplayBudgetExceededError as exc:
                    batches.append({"budget_breach": str(exc)})
                    continue
                batches.append(asdict(report))
                if report.remaining_count == 0:
                    break
            admission_after = eng.prediction_admission().serialize()
            healed_head = eng.state_db.latest_checkpoint()
            theta_match = healed_head is not None and healed_head.theta == ref_head.theta
            offset_match = healed_head is not None and healed_head.offset_lmh == ref_head.offset_lmh
            return {
                "op": "recovery-demo",
                "policy_before_anomaly": asdict(pol_before),
                "tainted_checkpoint": tainted_head.serialize(),
                "tainted_quarantine_rows": tainted_quarantine,
                "retraction": retraction,
                "admission_during_recovery": admission_during,
                "replay_batches": batches,
                "admission_after_recovery": admission_after,
                "healed_checkpoint": healed_head.serialize() if healed_head else None,
                "reference_checkpoint": ref_head.serialize() if ref_head else None,
                "normal_cycles_match_no_anomaly_path": bool(theta_match and offset_match),
                "stale_quarantine_cleared": len(eng.state_db.quarantined_housings()) == 0,
            }
        finally:
            ref.close()
    finally:
        eng.close()



def create_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brine_flux",
        description="Salt-lake brine nanofiltration Mg/Li flux alignment CLI",
    )
    sub = parser.add_subparsers(dest="action", required=True)

    d_cmd = sub.add_parser("demo", help="Aggregate sample salt-pond cycle and verify 5-way parity")
    d_cmd.add_argument("--db-uri", default=":memory:", help="SQLite database path")

    b_cmd = sub.add_parser("bench", help="Measure O(N) throughput, P95 latency, and peak memory")
    b_cmd.add_argument("--items", type=int, default=1200, help="Total synthetic readings")
    b_cmd.add_argument("--batches", type=int, default=8, help="Number of cycles")

    sub.add_parser("fault-replay", help="Replay 5-way parity, huge offset, idempotency, and lock conflicts")

    r_cmd = sub.add_parser(
        "recovery-demo",
        help="Retract a late anomalous cycle, stream-replay normal cycles, and show prediction admission",
    )
    r_cmd.add_argument("--max-batch-cycles", type=int, default=1, help="Replay cycles per bounded batch")

    s_cmd = sub.add_parser("serve", help="Serve brine_flux HTTP API")
    s_cmd.add_argument("--host", default="0.0.0.0", help="Bind address")
    s_cmd.add_argument("--port", type=int, default=8000, help="Bind TCP port")
    s_cmd.add_argument(
        "--db-uri",
        default=os.environ.get("BRINE_STATE_DB", "/tmp/brine_flux.sqlite3"),
        help="SQLite WAL path",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = create_cli_parser().parse_args(argv)
    if args.action == "demo":
        print(json.dumps(cli_demo(args.db_uri), ensure_ascii=False, indent=2))
        return 0
    if args.action == "bench":
        print(json.dumps(cli_bench(args.items, args.batches), ensure_ascii=False, indent=2))
        return 0
    if args.action == "fault-replay":
        res = cli_fault_replay()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["diagnostics"]["overall_ok"] else 1  # type: ignore[index]
    if args.action == "recovery-demo":
        print(json.dumps(cli_recovery_demo(args.max_batch_cycles), ensure_ascii=False, indent=2))
        return 0
    if args.action == "serve":
        target = Path(args.db_uri)
        if str(target) != ":memory:":
            target.parent.mkdir(parents=True, exist_ok=True)
        eng = BrineFluxCoordinator(db_uri=str(target))
        srv = start_brine_http_server(args.host, args.port, eng)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
            eng.close()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
