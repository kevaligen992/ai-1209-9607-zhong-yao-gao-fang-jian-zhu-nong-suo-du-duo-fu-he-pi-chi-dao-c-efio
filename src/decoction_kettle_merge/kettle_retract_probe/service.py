"""Multi-split parity verifier, retraction replay probe, and linear scaling benchmark."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from decoction_kettle_merge.apothecary_wal_db.contracts import RecipeSnapshot
from decoction_kettle_merge.apothecary_wal_db.service import ApothecaryWalLedger
from decoction_kettle_merge.boil_weight_accum.contracts import ScheduleConfig
from decoction_kettle_merge.boil_weight_accum.service import BoilWeightAccumulator
from decoction_kettle_merge.brix_null_mask.service import BrixNullMasker
from decoction_kettle_merge.decoct_drift_fence.contracts import DriftFenceConfig
from decoction_kettle_merge.decoct_drift_fence.service import DecoctDriftFence
from decoction_kettle_merge.herbal_shard_fold.contracts import ModelParameters
from decoction_kettle_merge.herbal_shard_fold.service import HerbalShardFolder
from decoction_kettle_merge.kettle_batch_ingest.contracts import KettleAssayRecord
from decoction_kettle_merge.kettle_batch_ingest.service import KettleBatchIngestor

from .contracts import BenchProbeResult, FaultReplaySummary, ParityComparison


class KettleRetractProbe:
    """Probes numeric parity, masking isolation, retraction correctness, and O(N) scaling."""

    def __init__(self) -> None:
        self._ingestor = KettleBatchIngestor()
        self._masker = BrixNullMasker()
        self._folder = HerbalShardFolder()
        self._accum = BoilWeightAccumulator(self._folder)
        self._fence = DecoctDriftFence()

    @staticmethod
    def generate_synthetic_kettles(
        count: int,
        seed: int = 42,
        include_wash: bool = True,
        include_sentinels: bool = True,
        steam_offset: float = 0.0,
    ) -> list[KettleAssayRecord]:
        """Generate reproducible multi-kettle assay streams with optional wash/sentinel slots."""
        rng = random.Random(seed)
        shards = ("line-A", "line-B", "line-C")
        records: list[KettleAssayRecord] = []
        for idx in range(count):
            kettle = f"K-{(idx % 6) + 1:02d}"
            shard = shards[idx % len(shards)]
            ts = 1000.0 + idx * 5.0
            if include_wash and idx % 9 == 4:
                records.append(KettleAssayRecord(f"run-{idx:05d}", kettle, shard, ts, 0.0, 1.0, 0.0, 0.0, 0.0, True, 1.0))
                continue
            if include_sentinels and idx % 11 == 7:
                records.append(KettleAssayRecord(f"run-{idx:05d}", kettle, shard, ts, -999.0, 1.18, steam_offset + 210.0, 45.0, 62.0, False, 1.0))
                continue
            brix = 32.0 + (idx % 12) * 1.4 + rng.uniform(-0.3, 0.3)
            density = 1.12 + (brix - 32.0) * 0.008
            steam = steam_offset + 180.0 + (idx % 7) * 14.5 + rng.uniform(-1.5, 1.5)
            vac = 35.0 + (idx % 5) * 4.2
            target = 58.0 + 0.45 * (brix - 35.0) + 12.0 * (density - 1.14)
            records.append(KettleAssayRecord(f"run-{idx:05d}", kettle, shard, ts, brix, density, steam, vac, target, False, 1.0 + (idx % 3) * 0.25))
        return records

    def _run_sliced_step(
        self,
        records: Sequence[KettleAssayRecord],
        snapshot: RecipeSnapshot,
        schedule_cfg: ScheduleConfig,
        batch_size: int,
        cutoff_ts: float | None = None,
    ) -> ModelParameters:
        report = self._ingestor.ingest_and_slice(records, batch_id="parity-batch", batch_size=batch_size, cutoff_ts=cutoff_ts)
        masked = self._masker.mask_records(report.accepted, cutoff_ts=cutoff_ts)
        moments = self._masker.compute_moments(masked)
        normalized = self._masker.scale_samples(masked, moments, snapshot.brix_scales)
        norm_by_id = {item.run_id: item for item in normalized}
        acc = self._accum.init_from_snapshot(snapshot)
        for slc in report.slices:
            slice_norm = [norm_by_id[rec.run_id] for rec in slc.records if rec.run_id in norm_by_id]
            acc = self._accum.accumulate_fold(acc, self._folder.fold_samples(slice_norm, acc.params))
        _, receipt = self._accum.step(acc, schedule_cfg, expected_snapshot=snapshot)
        return receipt.updated_params

    def _run_sharded_step(
        self,
        records: Sequence[KettleAssayRecord],
        snapshot: RecipeSnapshot,
        schedule_cfg: ScheduleConfig,
        cutoff_ts: float | None = None,
    ) -> ModelParameters:
        report = self._ingestor.ingest_and_slice(records, batch_id="shard-batch", batch_size=max(len(records), 1), cutoff_ts=cutoff_ts)
        masked = self._masker.mask_records(report.accepted, cutoff_ts=cutoff_ts)
        moments = self._masker.compute_moments(masked)
        normalized = self._masker.scale_samples(masked, moments, snapshot.brix_scales)
        shards: dict[str, list] = {}
        for item in normalized:
            shards.setdefault(item.shard_id, []).append(item)
        acc = self._accum.init_from_snapshot(snapshot)
        for shard_key in sorted(shards):
            acc = self._accum.accumulate_fold(acc, self._folder.fold_samples(shards[shard_key], acc.params))
        _, receipt = self._accum.step(acc, schedule_cfg, expected_snapshot=snapshot)
        return receipt.updated_params

    def verify_five_way_parity(
        self,
        records: Sequence[KettleAssayRecord],
        snapshot: RecipeSnapshot | None = None,
        schedule_cfg: ScheduleConfig | None = None,
        cutoff_ts: float | None = None,
        tol: float = 1e-12,
    ) -> ParityComparison:
        """Compare single-item, micro-batch, full-batch, shuffled, and sharded weight updates."""
        snap = snapshot or RecipeSnapshot("v1", (1.0, 1.0, 1.0, 1.0), (0.12, 0.08, -0.05, 0.04), 0.0, 0, 1, 1, 0.0)
        cfg = schedule_cfg or ScheduleConfig()
        shuffled = list(records)
        random.Random(99).shuffle(shuffled)

        p_single = self._run_sliced_step(records, snap, cfg, batch_size=1, cutoff_ts=cutoff_ts)
        p_micro = self._run_sliced_step(records, snap, cfg, batch_size=3, cutoff_ts=cutoff_ts)
        p_full = self._run_sliced_step(records, snap, cfg, batch_size=max(len(records), 1), cutoff_ts=cutoff_ts)
        p_shuf = self._run_sliced_step(shuffled, snap, cfg, batch_size=4, cutoff_ts=cutoff_ts)
        p_shard = self._run_sharded_step(shuffled, snap, cfg, cutoff_ts=cutoff_ts)

        variants = (p_single, p_micro, p_full, p_shuf, p_shard)
        max_w_diff = max(abs(v.weights[j] - p_full.weights[j]) for v in variants for j in range(4))
        max_b_diff = max(abs(v.bias - p_full.bias) for v in variants)
        return ParityComparison(
            max_weight_diff=max_w_diff,
            max_bias_diff=max_b_diff,
            single_weights=p_single.weights,
            micro_weights=p_micro.weights,
            full_weights=p_full.weights,
            shuffled_weights=p_shuf.weights,
            sharded_weights=p_shard.weights,
            all_match=(max_w_diff <= tol and max_b_diff <= tol),
        )

    def run_linear_bench(self, items: int = 800) -> BenchProbeResult:
        """Benchmark throughput, P95 slice latency, peak memory, and O(N) scaling."""
        n_full = max(int(items), 40)
        n_half = max(n_full // 2, 20)
        snap = RecipeSnapshot("v1", (1.0, 1.0, 1.0, 1.0), (0.1, 0.05, -0.02, 0.03), 0.0, 0, 1, 1, 0.0)
        cfg = ScheduleConfig()

        half_records = self.generate_synthetic_kettles(n_half, seed=11)
        t_h0 = time.perf_counter()
        self._run_sliced_step(half_records, snap, cfg, batch_size=16)
        half_ms = (time.perf_counter() - t_h0) * 1000.0

        full_records = self.generate_synthetic_kettles(n_full, seed=22)
        slice_latencies: list[float] = []
        t0 = time.perf_counter()
        report = self._ingestor.ingest_and_slice(full_records, batch_id="bench", batch_size=16)
        masked = self._masker.mask_records(report.accepted)
        normalized = self._masker.scale_samples(masked, self._masker.compute_moments(masked), snap.brix_scales)
        norm_by_id = {item.run_id: item for item in normalized}
        acc = self._accum.init_from_snapshot(snap)
        for slc in report.slices:
            ts0 = time.perf_counter()
            slc_norm = [norm_by_id[r.run_id] for r in slc.records if r.run_id in norm_by_id]
            acc = self._accum.accumulate_fold(acc, self._folder.fold_samples(slc_norm, acc.params))
            slice_latencies.append((time.perf_counter() - ts0) * 1000.0)
        self._accum.step(acc, cfg, expected_snapshot=snap)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        tracemalloc.start()
        self._run_sliced_step(full_records, snap, cfg, batch_size=16)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        slice_latencies.sort()
        p95_idx = min(len(slice_latencies) - 1, int(0.95 * len(slice_latencies)))
        p95_ms = slice_latencies[p95_idx] if slice_latencies else 0.0
        throughput = (n_full / (elapsed_ms / 1000.0)) if elapsed_ms > 0.0 else 0.0
        ratio = (elapsed_ms / half_ms) if half_ms > 0.0 else 1.0
        return BenchProbeResult(n_full, elapsed_ms, throughput, p95_ms, peak_bytes / 1024.0, half_ms, ratio, ratio < 3.5)

    def run_fault_replay(self, db_path: str = ":memory:") -> FaultReplaySummary:
        """Execute deterministic fault-replay suite across masking, scale, retraction, and rollback."""
        base = self.generate_synthetic_kettles(24, seed=7, include_wash=False, include_sentinels=False)
        parity = self.verify_five_way_parity(base)

        padded = list(base) + [
            KettleAssayRecord(f"wash-pad-{k:03d}", "" if k % 2 == 0 else "K-99", "wash-bay", 1050.0, -999.0 if k % 2 else 40.0, 1.1, 200.0, 40.0, 60.0, k % 2 == 0, 1.0)
            for k in range(12)
        ]
        parity_padded = self.verify_five_way_parity(padded)
        wash_zero_ok = parity_padded.all_match and parity_padded.full_weights == parity.full_weights

        future_rec = KettleAssayRecord("future-999", "K-01", "line-A", 99999.0, 88.0, 1.45, 500.0, 80.0, 92.0)
        parity_future = self.verify_five_way_parity(base + [future_rec], cutoff_ts=2000.0)
        future_ok = parity_future.all_match and parity_future.full_weights == parity.full_weights

        offset_parity = self.verify_five_way_parity(self.generate_synthetic_kettles(16, seed=13, steam_offset=1e11))
        const_records = [KettleAssayRecord(f"const-{i}", f"K-0{i + 1}", "line-A", 100.0 + i, 55.0, 1.22, 1e12, 42.0, 65.0) for i in range(4)]
        const_masked = self._masker.mask_records(const_records)
        const_norm = self._masker.scale_samples(const_masked, self._masker.compute_moments(const_masked))
        extreme_ok = offset_parity.all_match and all(math.isfinite(x) and x == 0.0 for s in const_norm for x in s.x_norm)

        ledger = ApothecaryWalLedger(db_path)
        try:
            snap_v1 = ledger.seed_recipe("v1", (1.0, 1.0, 1.0, 1.0), (0.1, 0.05, -0.02, 0.03), 0.0, True)
            ledger.seed_recipe("v2", (1.2, 0.9, 1.1, 0.8), (0.2, 0.1, -0.04, 0.06), 0.05, False)
            subset = base[:8]
            p_all = self._run_sliced_step(subset, snap_v1, ScheduleConfig(), batch_size=4)
            ledger.commit_batch("b-01", "idem-01", snap_v1.lock_rev, "v1", p_all.weights, p_all.bias, p_all.step_index, [r.to_dict() for r in subset])
            retract_res = ledger.retract_kettle_runs([subset[-1].run_id], expected_lock_rev=snap_v1.lock_rev + 1)
            retract_ok = len(retract_res.retracted_run_ids) == 1 and len(retract_res.remaining_active_runs) == 7 and retract_res.new_epoch == snap_v1.state_epoch + 1

            acc_v1 = self._accum.init_from_snapshot(retract_res.reset_snapshot)
            rb_snap = ledger.rollback_recipe_version("v2", expected_lock_rev=retract_res.lock_rev)
            isolated_acc, did_isolate = self._fence.reconcile_accumulator(ledger, acc_v1, self._accum)
            verdict_stale = self._fence.evaluate_gate((), acc_v1.params, acc_v1.params, rb_snap, acc_v1.checkpoint_epoch, DriftFenceConfig())
            rollback_ok = did_isolate and isolated_acc.recipe_version == "v2" and not verdict_stale.approved
        finally:
            ledger.close()

        all_ok = parity.all_match and wash_zero_ok and future_ok and extreme_ok and retract_ok and rollback_ok
        return FaultReplaySummary(
            parity_ok=parity.all_match,
            wash_mask_zero_ok=wash_zero_ok,
            future_fence_ok=future_ok,
            extreme_scale_ok=extreme_ok,
            retraction_ok=retract_ok,
            rollback_isolation_ok=rollback_ok,
            all_passed=all_ok,
            details={"max_weight_diff": parity.max_weight_diff, "max_bias_diff": parity.max_bias_diff, "offset_max_diff": offset_parity.max_weight_diff},
        )
