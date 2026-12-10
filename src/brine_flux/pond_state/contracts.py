"""Data contracts and domain exceptions for brine_flux pond_state storage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


class PondRevisionConflictError(RuntimeError):
    """Raised when concurrent commit carries a stale expected rev_seq."""


class PolicyRevNotFoundError(KeyError):
    """Raised when a membrane policy revision cannot be located in pond_state."""


class RecoveryInProgressError(RuntimeError):
    """Raised when a fresh aggregation is attempted while a replay recovery session is open."""


class ReplayBudgetExceededError(RuntimeError):
    """Raised when a batched replay batch would breach the production latency/memory red lines."""

    def __init__(self, message: str, report: Optional[object] = None) -> None:
        super().__init__(message)
        self.report = report


ION_CHANNEL_KEYS: Tuple[str, ...] = (
    "mg_li_ratio",
    "transmembrane_bar",
    "conductivity_ms",
    "brine_temp_c",
)


@dataclass
class MembranePolicyVersion:
    policy_rev: str
    offsets: Dict[str, float]
    spreads: Dict[str, float]
    step_eta: float
    l2_penalty: float
    norm_clip: float
    enabled: bool = True

    def serialize(self) -> Dict[str, object]:
        return {
            "policy_rev": self.policy_rev,
            "offsets": dict(self.offsets),
            "spreads": dict(self.spreads),
            "step_eta": self.step_eta,
            "l2_penalty": self.l2_penalty,
            "norm_clip": self.norm_clip,
            "enabled": self.enabled,
        }


@dataclass
class PondCheckpoint:
    ckpt_id: str
    rev_seq: int
    policy_rev: str
    theta: Tuple[float, ...]
    offset_lmh: float
    valid_count: int
    cycle_id: str
    prev_ckpt_id: Optional[str] = None
    is_retracted: bool = False

    def serialize(self) -> Dict[str, object]:
        return {
            "ckpt_id": self.ckpt_id,
            "rev_seq": self.rev_seq,
            "policy_rev": self.policy_rev,
            "theta": list(self.theta),
            "offset_lmh": self.offset_lmh,
            "valid_count": self.valid_count,
            "cycle_id": self.cycle_id,
            "prev_ckpt_id": self.prev_ckpt_id,
            "is_retracted": self.is_retracted,
        }


@dataclass
class ReplayReceipt:
    cycle_id: str
    ckpt_id: str
    policy_rev: str
    fingerprint: str
    report_meta: Dict[str, object] = field(default_factory=dict)


@dataclass
class FouledHousingRow:
    row_id: int
    cycle_id: str
    housing_id: str
    policy_rev: str
    tag_reason: str
    z_value: float


@dataclass
class RetractionAuditRow:
    log_id: int
    op_type: str
    cycle_id: str
    policy_rev: str
    details: Dict[str, object] = field(default_factory=dict)


@dataclass
class CyclePayloadRow:
    """Raw ingestion payload of a committed cycle, retained for deterministic replay."""

    cycle_id: str
    ckpt_id: str
    policy_rev: str
    rev_seq: int
    start_epoch: int
    end_epoch: int
    chunk_size: int
    pad_tail_chunk: bool
    readings: List[Dict[str, object]] = field(default_factory=list)


@dataclass
class RetractionResult:
    """Outcome of a precise cycle retraction; normal descendants survive as replay payloads."""

    retracted_cycle_id: str
    cut_seq: Optional[int]
    recovery_session: Optional[RecoverySession]
    invalidated_count: int
    invalidated_cycle_ids: Tuple[str, ...]
    head_checkpoint: Optional[PondCheckpoint]


@dataclass
class RecoverySession:
    """State of a late-data retraction and its batched replay recovery."""

    session_id: str
    retracted_cycle_id: str
    cut_seq: int
    total_pending: int
    replayed_count: int
    pending_cycle_ids: Tuple[str, ...]
    status: str  # OPEN | COMPLETED
    opened_at_epoch: int
    cause: str


@dataclass
class ReplayBatchReport:
    """Result of one streaming replay batch (constant-memory, one cycle at a time)."""

    session_id: str
    replayed_cycle_ids: Tuple[str, ...]
    replayed_count: int
    total_pending: int
    remaining_count: int
    status: str
    blocked_by_budget: bool
    max_theta_diff: float
    max_offset_diff: float
    fingerprints_matched: bool
    reconciled: bool
    peak_mem_kb: float
    duration_sec: float


# Lifecycle states for predictions while a recovery session is open.
PREDICTION_READY = "READY"
PREDICTION_RECOVERY_FALLBACK = "RECOVERY_FALLBACK"
PREDICTION_BLOCKED = "BLOCKED"
PREDICTION_UNCALIBRATED = "UNCALIBRATED"


@dataclass
class PredictionAdmission:
    """Gate decision for duty pressure-regulation predictions during recovery."""

    status: str
    usable: bool
    policy_rev: Optional[str]
    anchor_rev_seq: Optional[int]
    anchor_cycle_id: Optional[str]
    reason: str
    recovery: Optional[RecoverySession] = None

    def serialize(self) -> Dict[str, object]:
        return {
            "status": self.status,
            "usable": self.usable,
            "policy_rev": self.policy_rev,
            "anchor_rev_seq": self.anchor_rev_seq,
            "anchor_cycle_id": self.anchor_cycle_id,
            "reason": self.reason,
            "recovery_session": _recovery_brief(self.recovery),
        }


def _recovery_brief(session: Optional[RecoverySession]) -> Optional[Dict[str, object]]:
    if session is None:
        return None
    return {
        "session_id": session.session_id,
        "retracted_cycle_id": session.retracted_cycle_id,
        "cut_seq": session.cut_seq,
        "replayed_count": session.replayed_count,
        "total_pending": session.total_pending,
        "pending_cycle_ids": list(session.pending_cycle_ids),
        "status": session.status,
        "cause": session.cause,
    }
