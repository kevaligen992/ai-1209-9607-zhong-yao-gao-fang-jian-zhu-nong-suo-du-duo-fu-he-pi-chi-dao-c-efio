"""Multi-kettle batch intake, deterministic slicing, and temporal fence service."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from .contracts import (
    BatchIngestError,
    IngestReport,
    IngestSlice,
    KettleAssayRecord,
    validate_batch_size,
)


class KettleBatchIngestor:
    """Validates, fences, orders, and slices multi-kettle decoction assay streams."""

    @staticmethod
    def canonical_key(record: KettleAssayRecord) -> tuple[str, str, float, str]:
        """Return deterministic ordering key independent of arrival order."""
        ts_key = record.assay_ts if math.isfinite(record.assay_ts) else float("inf")
        return (record.run_id, record.kettle_id, ts_key, record.shard_id)

    @staticmethod
    def is_wash_or_pad_slot(record: KettleAssayRecord) -> bool:
        """Identify CIP wash-cycle slots, empty kettle IDs, or non-positive weights."""
        if record.is_wash_slot:
            return True
        if not record.kettle_id.strip() or not record.run_id.strip():
            return True
        if not math.isfinite(record.sample_weight) or record.sample_weight <= 0.0:
            return True
        return False

    @staticmethod
    def is_future_cook(record: KettleAssayRecord, cutoff_ts: float | None) -> bool:
        """Return True if assay timestamp exceeds batch cutoff or is non-finite."""
        if not math.isfinite(record.assay_ts):
            return True
        if cutoff_ts is None:
            return False
        if not math.isfinite(cutoff_ts):
            raise BatchIngestError(f"cutoff_ts must be finite, got {cutoff_ts!r}")
        return record.assay_ts > cutoff_ts

    def ingest_and_slice(
        self,
        records: Iterable[KettleAssayRecord],
        batch_id: str,
        batch_size: int = 4,
        cutoff_ts: float | None = None,
        deduplicate: bool = True,
        sort_canonical: bool = True,
    ) -> IngestReport:
        """Fence future assays, tag wash slots, deduplicate run IDs, and build slices."""
        clean_batch_id = batch_id.strip()
        if not clean_batch_id:
            raise BatchIngestError("batch_id must be non-empty")
        size = validate_batch_size(batch_size)
        if cutoff_ts is not None and not math.isfinite(cutoff_ts):
            raise BatchIngestError(f"cutoff_ts must be finite, got {cutoff_ts!r}")

        accepted_list: list[KettleAssayRecord] = []
        wash_slot_ids: list[str] = []
        fenced_future_ids: list[str] = []
        duplicate_run_ids: list[str] = []
        seen_runs: set[str] = set()

        for rec in records:
            if not isinstance(rec, KettleAssayRecord):
                raise BatchIngestError("all items must be KettleAssayRecord instances")
            run_tag = rec.run_id.strip() or "<empty-run>"
            if self.is_future_cook(rec, cutoff_ts):
                fenced_future_ids.append(run_tag)
                continue
            if deduplicate and rec.run_id.strip():
                if rec.run_id in seen_runs:
                    duplicate_run_ids.append(rec.run_id)
                    continue
                seen_runs.add(rec.run_id)
            if self.is_wash_or_pad_slot(rec):
                wash_slot_ids.append(run_tag)
            accepted_list.append(rec)

        if sort_canonical:
            accepted_list.sort(key=self.canonical_key)
            wash_slot_ids.sort()
            fenced_future_ids.sort()
            duplicate_run_ids.sort()

        accepted_tuple = tuple(accepted_list)
        slices = self.slice_records(
            accepted_tuple,
            batch_id=clean_batch_id,
            batch_size=size,
            cutoff_ts=cutoff_ts,
        )
        return IngestReport(
            batch_id=clean_batch_id,
            accepted=accepted_tuple,
            wash_slot_ids=tuple(wash_slot_ids),
            fenced_future_ids=tuple(fenced_future_ids),
            duplicate_run_ids=tuple(duplicate_run_ids),
            slices=slices,
            cutoff_ts=cutoff_ts,
        )

    @staticmethod
    def slice_records(
        records: Sequence[KettleAssayRecord],
        batch_id: str,
        batch_size: int,
        cutoff_ts: float | None = None,
    ) -> tuple[IngestSlice, ...]:
        """Split a sequence of records into contiguous micro-batches."""
        size = validate_batch_size(batch_size)
        if not records:
            return ()
        slices: list[IngestSlice] = []
        for idx in range(0, len(records), size):
            chunk = tuple(records[idx : idx + size])
            slices.append(
                IngestSlice(
                    slice_index=len(slices),
                    batch_id=batch_id,
                    records=chunk,
                    cutoff_ts=cutoff_ts,
                )
            )
        return tuple(slices)

    def partition_by_shard(
        self,
        records: Iterable[KettleAssayRecord],
        cutoff_ts: float | None = None,
    ) -> dict[str, tuple[KettleAssayRecord, ...]]:
        """Group non-future records into canonically sorted workshop-line shards."""
        buckets: dict[str, list[KettleAssayRecord]] = {}
        for rec in records:
            if self.is_future_cook(rec, cutoff_ts):
                continue
            shard_key = rec.shard_id.strip() or "line-A"
            buckets.setdefault(shard_key, []).append(rec)
        ordered: dict[str, tuple[KettleAssayRecord, ...]] = {}
        for shard_key in sorted(buckets):
            items = buckets[shard_key]
            items.sort(key=self.canonical_key)
            ordered[shard_key] = tuple(items)
        return ordered

    @staticmethod
    def pad_batch_with_wash_slots(
        records: Sequence[KettleAssayRecord],
        target_width: int,
        batch_ts: float = 0.0,
    ) -> tuple[KettleAssayRecord, ...]:
        """Pad a batch up to target_width using inert CIP wash-cycle records."""
        if target_width <= len(records):
            return tuple(records)
        padded = list(records)
        needed = target_width - len(records)
        for idx in range(needed):
            padded.append(
                KettleAssayRecord(
                    run_id=f"pad-wash-{idx:04d}",
                    kettle_id="",
                    shard_id="wash-bay",
                    assay_ts=batch_ts,
                    brix_pct=0.0,
                    relative_density=1.0,
                    steam_flow_kg_h=0.0,
                    vacuum_kpa=0.0,
                    target_paste_brix=0.0,
                    is_wash_slot=True,
                    sample_weight=0.0,
                )
            )
        return tuple(padded)
