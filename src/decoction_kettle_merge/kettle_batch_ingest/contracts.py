"""Multi-kettle batch ingestion, slicing, and temporal fence contracts."""

from __future__ import annotations

from dataclasses import dataclass, field


DEFAULT_SHARD_ID = "line-A"


class BatchIngestError(ValueError):
    """Raised when batch configuration or kettle record structure is invalid."""


@dataclass(frozen=True, slots=True)
class KettleAssayRecord:
    """Single refractometer and steam-header assay sample from a decoction kettle."""

    run_id: str
    kettle_id: str
    shard_id: str
    assay_ts: float
    brix_pct: float | None
    relative_density: float | None
    steam_flow_kg_h: float | None
    vacuum_kpa: float | None
    target_paste_brix: float | None
    is_wash_slot: bool = False
    sample_weight: float = 1.0

    def to_dict(self) -> dict[str, object]:
        """Serialize assay record to a JSON-compatible dictionary."""
        return {
            "run_id": self.run_id,
            "kettle_id": self.kettle_id,
            "shard_id": self.shard_id,
            "assay_ts": self.assay_ts,
            "brix_pct": self.brix_pct,
            "relative_density": self.relative_density,
            "steam_flow_kg_h": self.steam_flow_kg_h,
            "vacuum_kpa": self.vacuum_kpa,
            "target_paste_brix": self.target_paste_brix,
            "is_wash_slot": self.is_wash_slot,
            "sample_weight": self.sample_weight,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> KettleAssayRecord:
        """Construct a KettleAssayRecord from raw mapping fields."""
        if not isinstance(raw, dict):
            raise BatchIngestError("record payload must be an object")
        run_id = str(raw.get("run_id", "")).strip()
        kettle_id = str(raw.get("kettle_id", "")).strip()
        shard_id = str(raw.get("shard_id", DEFAULT_SHARD_ID)).strip() or DEFAULT_SHARD_ID
        try:
            assay_ts = float(raw["assay_ts"])
        except (KeyError, TypeError, ValueError) as exc:
            raise BatchIngestError("missing or invalid assay_ts") from exc
        weight_raw = raw.get("sample_weight", 1.0)
        try:
            sample_weight = float(weight_raw) if weight_raw is not None else 0.0
        except (TypeError, ValueError):
            sample_weight = 0.0
        return cls(
            run_id=run_id,
            kettle_id=kettle_id,
            shard_id=shard_id,
            assay_ts=assay_ts,
            brix_pct=_opt_float(raw.get("brix_pct")),
            relative_density=_opt_float(raw.get("relative_density")),
            steam_flow_kg_h=_opt_float(raw.get("steam_flow_kg_h")),
            vacuum_kpa=_opt_float(raw.get("vacuum_kpa")),
            target_paste_brix=_opt_float(raw.get("target_paste_brix")),
            is_wash_slot=bool(raw.get("is_wash_slot", False)),
            sample_weight=sample_weight,
        )


def _opt_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def validate_batch_size(batch_size: int) -> int:
    """Validate micro-batch slice size as a positive integer."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise BatchIngestError(f"batch_size must be >= 1, got {batch_size!r}")
    return batch_size


@dataclass(frozen=True, slots=True)
class IngestSlice:
    """Deterministic micro-batch slice bound to an optional cutoff timestamp."""

    slice_index: int
    batch_id: str
    records: tuple[KettleAssayRecord, ...]
    cutoff_ts: float | None = None


@dataclass(frozen=True, slots=True)
class IngestReport:
    """Summary of multi-kettle intake, wash-slot tagging, and future-timestamp fencing."""

    batch_id: str
    accepted: tuple[KettleAssayRecord, ...]
    wash_slot_ids: tuple[str, ...] = field(default_factory=tuple)
    fenced_future_ids: tuple[str, ...] = field(default_factory=tuple)
    duplicate_run_ids: tuple[str, ...] = field(default_factory=tuple)
    slices: tuple[IngestSlice, ...] = field(default_factory=tuple)
    cutoff_ts: float | None = None
