"""Unit tests for multi-kettle batch ingestion, wash-slot tagging, and temporal fence."""

from __future__ import annotations

import unittest

from decoction_kettle_merge.kettle_batch_ingest import (
    BatchIngestError,
    KettleAssayRecord,
    KettleBatchIngestor,
)


def _rec(
    run_id: str,
    kettle_id: str = "K-01",
    shard_id: str = "line-A",
    assay_ts: float = 100.0,
    is_wash_slot: bool = False,
    sample_weight: float = 1.0,
) -> KettleAssayRecord:
    return KettleAssayRecord(
        run_id=run_id,
        kettle_id=kettle_id,
        shard_id=shard_id,
        assay_ts=assay_ts,
        brix_pct=42.0,
        relative_density=1.18,
        steam_flow_kg_h=210.0,
        vacuum_kpa=45.0,
        target_paste_brix=61.0,
        is_wash_slot=is_wash_slot,
        sample_weight=sample_weight,
    )


class TestKettleBatchIngest(unittest.TestCase):
    """Tests for KettleBatchIngestor."""

    def setUp(self) -> None:
        self.ingestor = KettleBatchIngestor()

    def test_canonical_ordering_independent_of_arrival(self) -> None:
        r1 = _rec("run-03", assay_ts=300.0)
        r2 = _rec("run-01", assay_ts=100.0)
        r3 = _rec("run-02", assay_ts=200.0)
        rep_a = self.ingestor.ingest_and_slice([r1, r2, r3], batch_id="b1", batch_size=2)
        rep_b = self.ingestor.ingest_and_slice([r2, r3, r1], batch_id="b1", batch_size=2)
        self.assertEqual([r.run_id for r in rep_a.accepted], ["run-01", "run-02", "run-03"])
        self.assertEqual(rep_a.accepted, rep_b.accepted)
        self.assertEqual(rep_a.slices, rep_b.slices)

    def test_wash_slot_and_empty_kettle_tagging(self) -> None:
        records = [
            _rec("run-a", kettle_id="K-01", is_wash_slot=False),
            _rec("run-b", kettle_id="K-02", is_wash_slot=True),
            _rec("run-c", kettle_id="", is_wash_slot=False),
            _rec("run-d", kettle_id="K-03", sample_weight=0.0),
        ]
        rep = self.ingestor.ingest_and_slice(records, batch_id="b-wash", batch_size=2)
        self.assertEqual(rep.wash_slot_ids, ("run-b", "run-c", "run-d"))
        self.assertEqual(len(rep.accepted), 4)

    def test_future_cook_timestamp_fence_blocks_leakage(self) -> None:
        records = [
            _rec("run-past", assay_ts=950.0),
            _rec("run-edge", assay_ts=1000.0),
            _rec("run-future", assay_ts=1000.1),
            _rec("run-nan", assay_ts=float("nan")),
        ]
        rep = self.ingestor.ingest_and_slice(records, batch_id="b-fence", cutoff_ts=1000.0)
        self.assertEqual([r.run_id for r in rep.accepted], ["run-edge", "run-past"])
        self.assertEqual(rep.fenced_future_ids, ("run-future", "run-nan"))

    def test_duplicate_run_id_deduplication(self) -> None:
        records = [_rec("run-01", assay_ts=10.0), _rec("run-01", assay_ts=20.0), _rec("run-02", assay_ts=30.0)]
        rep = self.ingestor.ingest_and_slice(records, batch_id="b-dup", deduplicate=True)
        self.assertEqual([r.run_id for r in rep.accepted], ["run-01", "run-02"])
        self.assertEqual(rep.duplicate_run_ids, ("run-01",))

    def test_micro_batch_slicing_and_shard_partition(self) -> None:
        records = [
            _rec("run-1", shard_id="line-B", assay_ts=10.0),
            _rec("run-2", shard_id="line-A", assay_ts=20.0),
            _rec("run-3", shard_id="line-A", assay_ts=30.0),
            _rec("run-4", shard_id="line-C", assay_ts=999.0),
        ]
        rep = self.ingestor.ingest_and_slice(records, batch_id="b-slc", batch_size=2, cutoff_ts=100.0)
        self.assertEqual([len(s.records) for s in rep.slices], [2, 1])
        shards = self.ingestor.partition_by_shard(records, cutoff_ts=100.0)
        self.assertEqual(list(shards.keys()), ["line-A", "line-B"])
        self.assertEqual([r.run_id for r in shards["line-A"]], ["run-2", "run-3"])

    def test_invalid_batch_size_and_payload_rejected(self) -> None:
        with self.assertRaises(BatchIngestError):
            self.ingestor.ingest_and_slice([], batch_id="b", batch_size=0)
        with self.assertRaises(BatchIngestError):
            self.ingestor.ingest_and_slice([], batch_id="", batch_size=2)
        with self.assertRaises(BatchIngestError):
            KettleAssayRecord.from_dict({"run_id": "x"})
