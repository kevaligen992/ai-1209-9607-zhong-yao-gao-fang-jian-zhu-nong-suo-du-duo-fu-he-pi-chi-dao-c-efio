"""End-to-end orchestration across ingestion, masking, folding, drift fencing, and WAL."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from decoction_kettle_merge.apothecary_wal_db.contracts import (
    RecipeNotFoundError,
    RecipeSnapshot,
)
from decoction_kettle_merge.apothecary_wal_db.service import ApothecaryWalLedger
from decoction_kettle_merge.boil_weight_accum.contracts import (
    ScheduleConfig,
    WeightAccumulatorState,
)
from decoction_kettle_merge.boil_weight_accum.service import BoilWeightAccumulator
from decoction_kettle_merge.brix_null_mask.contracts import SensorBounds
from decoction_kettle_merge.brix_null_mask.service import BrixNullMasker
from decoction_kettle_merge.decoct_drift_fence.contracts import (
    DriftFenceConfig,
    StaleVersionFenceError,
)
from decoction_kettle_merge.decoct_drift_fence.service import DecoctDriftFence
from decoction_kettle_merge.herbal_shard_fold.contracts import ModelParameters
from decoction_kettle_merge.herbal_shard_fold.service import HerbalShardFolder
from decoction_kettle_merge.kettle_batch_ingest.contracts import KettleAssayRecord
from decoction_kettle_merge.kettle_batch_ingest.service import KettleBatchIngestor
from decoction_kettle_merge.kettle_retract_probe.service import KettleRetractProbe


class DecoctionCoordinator:
    """Coordinates versioned kettle calibration, drift gating, and retraction recompute."""

    def __init__(
        self,
        db_path: str = ":memory:",
        config_path: str | Path | None = None,
    ) -> None:
        cfg = self._load_config(config_path)
        bounds_cfg = cfg.get("sensor_bounds", {})
        self.schedule_cfg = ScheduleConfig(
            base_lr=float(cfg.get("schedule", {}).get("base_lr", 0.08)),
            decay_gamma=float(cfg.get("schedule", {}).get("decay_gamma", 0.95)),
            max_grad_norm=float(cfg.get("schedule", {}).get("max_grad_norm", 5.0)),
            l2_reg=float(cfg.get("schedule", {}).get("l2_reg", 1e-4)),
        )
        self.drift_cfg = DriftFenceConfig(
            max_residual_z=float(cfg.get("drift_fence", {}).get("max_residual_z", 3.5)),
            outlier_temp=float(cfg.get("drift_fence", {}).get("outlier_temp", 1.5)),
            min_active_ratio=float(cfg.get("drift_fence", {}).get("min_active_ratio", 0.05)),
            max_weight_drift=float(cfg.get("drift_fence", {}).get("max_weight_drift", 2.0)),
        )
        self.bounds = SensorBounds(
            brix_range=(float(bounds_cfg.get("brix_min", 0.0)), float(bounds_cfg.get("brix_max", 95.0))),
            density_range=(float(bounds_cfg.get("density_min", 0.8)), float(bounds_cfg.get("density_max", 1.8))),
            steam_min=float(bounds_cfg.get("steam_min", 0.0)),
            vacuum_range=(float(bounds_cfg.get("vacuum_min", 0.0)), float(bounds_cfg.get("vacuum_max", 150.0))),
            target_range=(float(bounds_cfg.get("target_min", 0.0)), float(bounds_cfg.get("target_max", 98.0))),
            zero_var_eps=float(bounds_cfg.get("zero_var_eps", 1e-12)),
        )

        self.ledger = ApothecaryWalLedger(db_path)
        self.ingestor = KettleBatchIngestor()
        self.masker = BrixNullMasker(self.bounds)
        self.folder = HerbalShardFolder()
        self.accumulator = BoilWeightAccumulator(self.folder)
        self.fence = DecoctDriftFence(self.drift_cfg)
        self.probe = KettleRetractProbe()

        self._bootstrap_recipes(cfg)
        self.acc_state: WeightAccumulatorState = self.accumulator.init_from_snapshot(
            self.ledger.get_active_snapshot()
        )

    @staticmethod
    def _load_config(config_path: str | Path | None) -> dict[str, dict]:
        candidate = Path(config_path) if config_path else Path(__file__).resolve().parents[2] / "config" / "defaults.json"
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))
        return {
            "active_recipe": "v1",
            "recipes": {
                "v1": {"brix_scales": [1.0, 1.0, 1.0, 1.0], "weights": [0.12, 0.08, -0.05, 0.04], "bias": 0.0},
                "v2": {"brix_scales": [1.15, 0.95, 1.05, 0.9], "weights": [0.18, 0.1, -0.04, 0.06], "bias": 0.05},
            },
        }

    def _bootstrap_recipes(self, cfg: dict[str, dict]) -> None:
        try:
            self.ledger.get_active_snapshot()
            return
        except RecipeNotFoundError:
            pass
        active_name = str(cfg.get("active_recipe", "v1"))
        recipes = cfg.get("recipes", {})
        for ver, spec in recipes.items():
            scales = tuple(float(x) for x in spec.get("brix_scales", [1.0, 1.0, 1.0, 1.0]))
            weights = tuple(float(x) for x in spec.get("weights", [0.0, 0.0, 0.0, 0.0]))
            bias = float(spec.get("bias", 0.0))
            self.ledger.seed_recipe(
                recipe_version=ver,
                brix_scales=(scales[0], scales[1], scales[2], scales[3]),
                weights=(weights[0], weights[1], weights[2], weights[3]),
                bias=bias,
                make_active=(ver == active_name),
            )

    def close(self) -> None:
        """Close persistent SQLite ledger resources."""
        self.ledger.close()

    def active_status(self) -> dict[str, object]:
        """Return current active recipe snapshot, active run count, and journal mode."""
        snap = self.ledger.get_active_snapshot()
        runs = self.ledger.list_active_runs(snap.recipe_version)
        return {
            "snapshot": snap.to_dict(),
            "active_run_count": len(runs),
            "audit_events": self.ledger.count_audit_events(),
            "journal_mode": self.ledger.journal_mode(),
            "accumulator_epoch": self.acc_state.checkpoint_epoch,
            "accumulator_version": self.acc_state.recipe_version,
        }

    def process_and_commit(
        self,
        batch_id: str,
        records: Sequence[KettleAssayRecord],
        idempotency_key: str,
        expected_lock_rev: int,
        batch_size: int = 4,
        cutoff_ts: float | None = None,
    ) -> dict[str, object]:
        """Run full multi-kettle alignment pipeline, drift gate, and atomic WAL commit."""
        snap = self.ledger.get_active_snapshot()
        self.acc_state, _ = self.fence.reconcile_accumulator(self.ledger, self.acc_state, self.accumulator)
        baseline_params = ModelParameters(
            recipe_version=snap.recipe_version,
            weights=snap.weights,
            bias=snap.bias,
            step_index=snap.step_index,
        )

        report = self.ingestor.ingest_and_slice(
            records,
            batch_id=batch_id,
            batch_size=batch_size,
            cutoff_ts=cutoff_ts,
        )
        masked = self.masker.mask_records(report.accepted, cutoff_ts=cutoff_ts)
        moments = self.masker.compute_moments(masked)
        normalized = self.masker.scale_samples(masked, moments, snap.brix_scales)
        norm_by_id = {item.run_id: item for item in normalized}

        working_acc = self.acc_state
        for slc in report.slices:
            slc_norm = [norm_by_id[r.run_id] for r in slc.records if r.run_id in norm_by_id]
            fold = self.folder.fold_samples(slc_norm, working_acc.params)
            working_acc = self.accumulator.accumulate_fold(working_acc, fold)

        stepped_acc, step_receipt = self.accumulator.step(
            working_acc,
            self.schedule_cfg,
            expected_snapshot=snap,
        )
        verdict = self.fence.evaluate_gate(
            samples=normalized,
            proposed_params=stepped_acc.params,
            baseline_params=baseline_params,
            active_snapshot=snap,
            expected_epoch=stepped_acc.checkpoint_epoch,
            config=self.drift_cfg,
        )
        if not verdict.approved:
            raise StaleVersionFenceError(f"commit blocked by drift fence: {verdict.block_reason}")

        run_entries = [rec.to_dict() for rec in report.accepted]
        commit_receipt = self.ledger.commit_batch(
            batch_id=batch_id,
            idempotency_key=idempotency_key,
            expected_lock_rev=expected_lock_rev,
            recipe_version=snap.recipe_version,
            new_weights=stepped_acc.params.weights,
            new_bias=stepped_acc.params.bias,
            new_step_index=stepped_acc.params.step_index,
            run_entries=run_entries,
        )
        if not commit_receipt.deduplicated:
            self.acc_state = stepped_acc
        return {
            "ingest": {
                "batch_id": report.batch_id,
                "accepted_count": len(report.accepted),
                "wash_slot_count": len(report.wash_slot_ids),
                "fenced_future_count": len(report.fenced_future_ids),
                "slice_count": len(report.slices),
            },
            "verdict": verdict.to_dict(),
            "step": step_receipt.to_dict(),
            "commit": commit_receipt.to_dict(),
        }

    def retract_and_recompute(
        self,
        run_ids: Sequence[str],
        expected_lock_rev: int,
        batch_size: int = 4,
    ) -> dict[str, object]:
        """Retract late kettle runs and rebuild model checkpoint cleanly from remaining assays."""
        retraction = self.ledger.retract_kettle_runs(run_ids, expected_lock_rev=expected_lock_rev)
        self.acc_state = self.accumulator.reset_to_snapshot(retraction.reset_snapshot)
        remaining_records = [
            KettleAssayRecord.from_dict(json.loads(item.payload_json))
            for item in retraction.remaining_active_runs
        ]
        if not remaining_records:
            return {
                "retracted_run_ids": list(retraction.retracted_run_ids),
                "remaining_count": 0,
                "old_epoch": retraction.old_epoch,
                "new_epoch": retraction.new_epoch,
                "snapshot": retraction.reset_snapshot.to_dict(),
            }
        recompute_res = self.process_and_commit(
            batch_id=f"recompute-epoch-{retraction.new_epoch}",
            records=remaining_records,
            idempotency_key=f"recompute-epoch-{retraction.new_epoch}-rev-{retraction.lock_rev}",
            expected_lock_rev=retraction.lock_rev,
            batch_size=batch_size,
        )
        return {
            "retracted_run_ids": list(retraction.retracted_run_ids),
            "remaining_count": len(remaining_records),
            "old_epoch": retraction.old_epoch,
            "new_epoch": retraction.new_epoch,
            "recompute": recompute_res,
        }

    def rollback_version(self, target_version: str, expected_lock_rev: int) -> dict[str, object]:
        """Roll back active recipe version and isolate any stale pending accumulator state."""
        new_snap = self.ledger.rollback_recipe_version(
            target_version=target_version,
            expected_lock_rev=expected_lock_rev,
        )
        self.acc_state, isolated = self.fence.reconcile_accumulator(
            self.ledger,
            self.acc_state,
            self.accumulator,
        )
        return {
            "isolated_stale_accumulator": isolated,
            "snapshot": new_snap.to_dict(),
        }
