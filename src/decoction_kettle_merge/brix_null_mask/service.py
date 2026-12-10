"""Refractometer sentinel filtering, wash-slot zeroing, and scale-safe normalization."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Sequence

from decoction_kettle_merge.kettle_batch_ingest.contracts import KettleAssayRecord

from .contracts import (
    MISSING_SENTINELS,
    BatchFeatureMoments,
    MaskedKettleSample,
    NormalizedKettleSample,
    SensorBounds,
)


def _safe_fraction_sqrt(frac: Fraction) -> float:
    """Compute square root of a non-negative Fraction without float overflow or underflow."""
    if frac <= 0:
        return 0.0
    num = frac.numerator
    den = frac.denominator
    shift_bits = num.bit_length() - den.bit_length()
    even_shift = shift_bits if shift_bits % 2 == 0 else shift_bits - 1
    if even_shift >= 0:
        scaled = Fraction(num, den << even_shift)
    else:
        scaled = Fraction(num << (-even_shift), den)
    root_scaled = math.sqrt(float(scaled))
    return math.ldexp(root_scaled, even_shift // 2)


def _safe_fraction_to_float(frac: Fraction) -> float:
    """Convert Fraction to float safely even when numerator/denominator exceed float range."""
    if frac == 0:
        return 0.0
    sign = -1 if frac < 0 else 1
    num = abs(frac.numerator)
    den = frac.denominator
    shift = num.bit_length() - den.bit_length()
    if -900 <= shift <= 900:
        return float(frac)
    if shift >= 0:
        scaled = float(Fraction(num, den << shift))
    else:
        scaled = float(Fraction(num << (-shift), den))
    return sign * math.ldexp(scaled, shift)


class BrixNullMasker:
    """Masks wash slots, missing sentinels, and future assays; scales active features safely."""

    def __init__(self, bounds: SensorBounds | None = None) -> None:
        self.bounds = bounds or SensorBounds()

    @staticmethod
    def is_valid_channel(
        value: float | None,
        lower: float | None = None,
        upper: float | None = None,
    ) -> bool:
        """Check whether a sensor reading is finite, non-sentinel, and within bounds."""
        if value is None or isinstance(value, bool):
            return False
        if not math.isfinite(value):
            return False
        if value in MISSING_SENTINELS:
            return False
        if lower is not None and value < lower:
            return False
        if upper is not None and value > upper:
            return False
        return True

    def mask_records(
        self,
        records: Sequence[KettleAssayRecord],
        cutoff_ts: float | None = None,
    ) -> tuple[MaskedKettleSample, ...]:
        """Convert raw kettle records into masked samples with inert slots strictly zeroed."""
        masked: list[MaskedKettleSample] = []
        b = self.bounds
        for rec in records:
            reason = self._classify_inactive_reason(rec, cutoff_ts)
            if reason:
                masked.append(
                    MaskedKettleSample(
                        run_id=rec.run_id,
                        kettle_id=rec.kettle_id,
                        shard_id=rec.shard_id,
                        assay_ts=rec.assay_ts,
                        active=False,
                        mask_reason=reason,
                        features=(0.0, 0.0, 0.0, 0.0),
                        target=0.0,
                        weight=0.0,
                    )
                )
                continue
            feats = (
                float(rec.brix_pct),  # type: ignore[arg-type]
                float(rec.relative_density),  # type: ignore[arg-type]
                float(rec.steam_flow_kg_h),  # type: ignore[arg-type]
                float(rec.vacuum_kpa),  # type: ignore[arg-type]
            )
            masked.append(
                MaskedKettleSample(
                    run_id=rec.run_id,
                    kettle_id=rec.kettle_id,
                    shard_id=rec.shard_id,
                    assay_ts=rec.assay_ts,
                    active=True,
                    mask_reason="",
                    features=feats,
                    target=float(rec.target_paste_brix),  # type: ignore[arg-type]
                    weight=float(rec.sample_weight),
                )
            )
        return tuple(masked)

    def _classify_inactive_reason(
        self,
        rec: KettleAssayRecord,
        cutoff_ts: float | None,
    ) -> str:
        b = self.bounds
        if rec.is_wash_slot:
            return "wash_slot"
        if not rec.kettle_id.strip() or not rec.run_id.strip():
            return "empty_slot_id"
        if not math.isfinite(rec.sample_weight) or rec.sample_weight <= 0.0:
            return "non_positive_weight"
        if not math.isfinite(rec.assay_ts):
            return "invalid_timestamp"
        if cutoff_ts is not None and rec.assay_ts > cutoff_ts:
            return "future_cutoff_fenced"
        if not self.is_valid_channel(rec.brix_pct, b.brix_range[0], b.brix_range[1]):
            return "invalid_brix"
        if not self.is_valid_channel(rec.relative_density, b.density_range[0], b.density_range[1]):
            return "invalid_density"
        if not self.is_valid_channel(rec.steam_flow_kg_h, b.steam_min, None):
            return "invalid_steam_flow"
        if not self.is_valid_channel(rec.vacuum_kpa, b.vacuum_range[0], b.vacuum_range[1]):
            return "invalid_vacuum"
        if not self.is_valid_channel(rec.target_paste_brix, b.target_range[0], b.target_range[1]):
            return "invalid_target_brix"
        return ""

    def compute_moments(self, masked: Sequence[MaskedKettleSample]) -> BatchFeatureMoments:
        """Compute shifted exact-rational batch means and scale-safe standard deviations."""
        active_items = sorted(
            (item for item in masked if item.active and item.weight > 0.0),
            key=lambda item: (item.run_id, item.kettle_id, item.assay_ts),
        )
        if not active_items:
            return BatchFeatureMoments(
                active_count=0,
                total_weight=0.0,
                means=(0.0, 0.0, 0.0, 0.0),
                stds=(0.0, 0.0, 0.0, 0.0),
                target_mean=0.0,
                target_std=0.0,
            )

        anchor_x = tuple(Fraction(v) for v in active_items[0].features)
        anchor_y = Fraction(active_items[0].target)
        sum_w = Fraction(0)
        sum_dx = [Fraction(0), Fraction(0), Fraction(0), Fraction(0)]
        sum_dx2 = [Fraction(0), Fraction(0), Fraction(0), Fraction(0)]
        sum_dy = Fraction(0)
        sum_dy2 = Fraction(0)

        for item in active_items:
            w = Fraction(item.weight)
            sum_w += w
            for j in range(4):
                dx = Fraction(item.features[j]) - anchor_x[j]
                sum_dx[j] += w * dx
                sum_dx2[j] += w * dx * dx
            dy = Fraction(item.target) - anchor_y
            sum_dy += w * dy
            sum_dy2 += w * dy * dy

        means_f: list[float] = []
        stds_f: list[float] = []
        eps = self.bounds.zero_var_eps
        for j in range(4):
            mean_dx = sum_dx[j] / sum_w
            mean_frac = anchor_x[j] + mean_dx
            var_frac = (sum_dx2[j] / sum_w) - (mean_dx * mean_dx)
            if var_frac < 0:
                var_frac = Fraction(0)
            std_val = _safe_fraction_sqrt(var_frac)
            means_f.append(_safe_fraction_to_float(mean_frac))
            stds_f.append(0.0 if std_val <= eps else std_val)

        mean_dy = sum_dy / sum_w
        t_mean = _safe_fraction_to_float(anchor_y + mean_dy)
        t_var = (sum_dy2 / sum_w) - (mean_dy * mean_dy)
        if t_var < 0:
            t_var = Fraction(0)
        t_std = _safe_fraction_sqrt(t_var)
        return BatchFeatureMoments(
            active_count=len(active_items),
            total_weight=_safe_fraction_to_float(sum_w),
            means=(means_f[0], means_f[1], means_f[2], means_f[3]),
            stds=(stds_f[0], stds_f[1], stds_f[2], stds_f[3]),
            target_mean=t_mean,
            target_std=0.0 if t_std <= eps else t_std,
        )

    def scale_samples(
        self,
        masked: Sequence[MaskedKettleSample],
        moments: BatchFeatureMoments,
        recipe_scales: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    ) -> tuple[NormalizedKettleSample, ...]:
        """Normalize active samples with zero-variance guard; keep inactive slots zeroed."""
        eps = self.bounds.zero_var_eps
        scaled: list[NormalizedKettleSample] = []
        for item in masked:
            if not item.active or item.weight <= 0.0:
                scaled.append(
                    NormalizedKettleSample(
                        run_id=item.run_id,
                        kettle_id=item.kettle_id,
                        shard_id=item.shard_id,
                        assay_ts=item.assay_ts,
                        active=False,
                        x_norm=(0.0, 0.0, 0.0, 0.0),
                        y_centered=0.0,
                        weight=0.0,
                    )
                )
                continue
            vec: list[float] = []
            for j in range(4):
                std_j = moments.stds[j]
                if std_j <= eps:
                    vec.append(0.0)
                else:
                    delta = float(Fraction(item.features[j]) - Fraction(moments.means[j]))
                    vec.append((delta / std_j) * recipe_scales[j])
            y_c = float(Fraction(item.target) - Fraction(moments.target_mean))
            scaled.append(
                NormalizedKettleSample(
                    run_id=item.run_id,
                    kettle_id=item.kettle_id,
                    shard_id=item.shard_id,
                    assay_ts=item.assay_ts,
                    active=True,
                    x_norm=(vec[0], vec[1], vec[2], vec[3]),
                    y_centered=y_c,
                    weight=item.weight,
                )
            )
        return tuple(scaled)
