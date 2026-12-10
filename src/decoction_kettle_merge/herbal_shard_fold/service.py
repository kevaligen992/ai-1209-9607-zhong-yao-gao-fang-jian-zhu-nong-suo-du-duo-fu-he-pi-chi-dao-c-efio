"""Deterministic kettle-shard feature and gradient folding service."""

from __future__ import annotations

import hashlib
import math
from fractions import Fraction
from typing import Sequence

from decoction_kettle_merge.brix_null_mask.contracts import NormalizedKettleSample

from .contracts import (
    FoldedBatchMetrics,
    ModelParameters,
    ShardFoldState,
    VersionMismatchError,
)


def _frac_sqrt(frac: Fraction) -> float:
    if frac <= 0:
        return 0.0
    num = frac.numerator
    den = frac.denominator
    shift = num.bit_length() - den.bit_length()
    even_shift = shift if shift % 2 == 0 else shift - 1
    if even_shift >= 0:
        scaled = Fraction(num, den << even_shift)
    else:
        scaled = Fraction(num << (-even_shift), den)
    return math.ldexp(math.sqrt(float(scaled)), even_shift // 2)


def _frac_to_float(frac: Fraction) -> float:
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


class HerbalShardFolder:
    """Folds normalized kettle samples and merges shards with strict order invariance."""

    @staticmethod
    def empty_state(recipe_version: str) -> ShardFoldState:
        """Create an empty ShardFoldState bound to recipe_version."""
        zeros = (Fraction(0), Fraction(0), Fraction(0), Fraction(0))
        return ShardFoldState(
            recipe_version=recipe_version,
            active_count=0,
            total_weight=Fraction(0),
            anchor_key=None,
            anchor_x=None,
            sum_dx=zeros,
            sum_dx2=zeros,
            grad_w=zeros,
            grad_b=Fraction(0),
            loss_sum=Fraction(0),
            run_ids=(),
        )

    def fold_samples(
        self,
        samples: Sequence[NormalizedKettleSample],
        params: ModelParameters,
    ) -> ShardFoldState:
        """Fold active normalized samples into an exact rational gradient and moment state."""
        active = sorted(
            (s for s in samples if s.active and s.weight > 0.0),
            key=lambda s: (s.run_id, s.kettle_id, s.assay_ts),
        )
        if not active:
            return self.empty_state(params.recipe_version)

        first = active[0]
        anchor_key = (first.run_id, first.kettle_id, first.assay_ts)
        anchor_x = (
            Fraction(first.x_norm[0]),
            Fraction(first.x_norm[1]),
            Fraction(first.x_norm[2]),
            Fraction(first.x_norm[3]),
        )
        w_vec = tuple(Fraction(w) for w in params.weights)
        bias_f = Fraction(params.bias)

        sum_w = Fraction(0)
        sum_dx = [Fraction(0), Fraction(0), Fraction(0), Fraction(0)]
        sum_dx2 = [Fraction(0), Fraction(0), Fraction(0), Fraction(0)]
        grad_w = [Fraction(0), Fraction(0), Fraction(0), Fraction(0)]
        grad_b = Fraction(0)
        loss_sum = Fraction(0)
        run_ids: list[str] = []

        for sample in active:
            wt = Fraction(sample.weight)
            sum_w += wt
            x_frac = [Fraction(sample.x_norm[j]) for j in range(4)]
            pred = bias_f
            for j in range(4):
                dx = x_frac[j] - anchor_x[j]
                sum_dx[j] += wt * dx
                sum_dx2[j] += wt * dx * dx
                pred += w_vec[j] * x_frac[j]
            err = pred - Fraction(sample.y_centered)
            loss_sum += Fraction(1, 2) * wt * err * err
            grad_b += wt * err
            for j in range(4):
                grad_w[j] += wt * err * x_frac[j]
            run_ids.append(sample.run_id)

        return ShardFoldState(
            recipe_version=params.recipe_version,
            active_count=len(active),
            total_weight=sum_w,
            anchor_key=anchor_key,
            anchor_x=anchor_x,
            sum_dx=(sum_dx[0], sum_dx[1], sum_dx[2], sum_dx[3]),
            sum_dx2=(sum_dx2[0], sum_dx2[1], sum_dx2[2], sum_dx2[3]),
            grad_w=(grad_w[0], grad_w[1], grad_w[2], grad_w[3]),
            grad_b=grad_b,
            loss_sum=loss_sum,
            run_ids=tuple(run_ids),
        )

    def merge_states(self, states: Sequence[ShardFoldState]) -> ShardFoldState:
        """Associatively merge multiple micro-batch or shard fold states."""
        if not states:
            raise VersionMismatchError("cannot merge empty state list")
        versions = {st.recipe_version for st in states}
        if len(versions) > 1:
            raise VersionMismatchError(f"cannot fold states across recipe versions: {sorted(versions)}")
        version = states[0].recipe_version
        non_empty = [st for st in states if st.active_count > 0 and st.anchor_key is not None]
        if not non_empty:
            return self.empty_state(version)

        non_empty.sort(key=lambda st: st.anchor_key)  # type: ignore[arg-type, return-value]
        base = non_empty[0]
        target_anchor_key = base.anchor_key
        target_anchor_x = base.anchor_x
        assert target_anchor_x is not None

        total_count = 0
        total_weight = Fraction(0)
        sum_dx = [Fraction(0), Fraction(0), Fraction(0), Fraction(0)]
        sum_dx2 = [Fraction(0), Fraction(0), Fraction(0), Fraction(0)]
        grad_w = [Fraction(0), Fraction(0), Fraction(0), Fraction(0)]
        grad_b = Fraction(0)
        loss_sum = Fraction(0)
        merged_runs: list[str] = []

        for st in non_empty:
            assert st.anchor_x is not None
            total_count += st.active_count
            total_weight += st.total_weight
            grad_b += st.grad_b
            loss_sum += st.loss_sum
            merged_runs.extend(st.run_ids)
            for j in range(4):
                grad_w[j] += st.grad_w[j]
                shift = st.anchor_x[j] - target_anchor_x[j]
                sum_dx[j] += st.sum_dx[j] + st.total_weight * shift
                sum_dx2[j] += (
                    st.sum_dx2[j]
                    + Fraction(2) * shift * st.sum_dx[j]
                    + st.total_weight * shift * shift
                )

        merged_runs.sort()
        return ShardFoldState(
            recipe_version=version,
            active_count=total_count,
            total_weight=total_weight,
            anchor_key=target_anchor_key,
            anchor_x=target_anchor_x,
            sum_dx=(sum_dx[0], sum_dx[1], sum_dx[2], sum_dx[3]),
            sum_dx2=(sum_dx2[0], sum_dx2[1], sum_dx2[2], sum_dx2[3]),
            grad_w=(grad_w[0], grad_w[1], grad_w[2], grad_w[3]),
            grad_b=grad_b,
            loss_sum=loss_sum,
            run_ids=tuple(merged_runs),
        )

    def finalize_metrics(
        self,
        state: ShardFoldState,
        zero_var_eps: float = 1e-12,
    ) -> FoldedBatchMetrics:
        """Convert exact rational fold state into averaged float gradients, moments, and digest."""
        if state.active_count == 0 or state.total_weight <= 0 or state.anchor_x is None:
            return FoldedBatchMetrics(
                recipe_version=state.recipe_version,
                active_count=0,
                total_weight=0.0,
                avg_grad_w=(0.0, 0.0, 0.0, 0.0),
                avg_grad_b=0.0,
                mean_loss=0.0,
                feature_means=(0.0, 0.0, 0.0, 0.0),
                feature_stds=(0.0, 0.0, 0.0, 0.0),
                digest=self._compute_digest(state.recipe_version, (), (0.0, 0.0, 0.0, 0.0), 0.0),
            )

        inv_w = state.total_weight
        avg_gw = tuple(_frac_to_float(state.grad_w[j] / inv_w) for j in range(4))
        avg_gb = _frac_to_float(state.grad_b / inv_w)
        mean_loss = _frac_to_float(state.loss_sum / inv_w)

        f_means: list[float] = []
        f_stds: list[float] = []
        for j in range(4):
            mean_dx = state.sum_dx[j] / inv_w
            var_f = (state.sum_dx2[j] / inv_w) - (mean_dx * mean_dx)
            if var_f < 0:
                var_f = Fraction(0)
            std_v = _frac_sqrt(var_f)
            f_means.append(_frac_to_float(state.anchor_x[j] + mean_dx))
            f_stds.append(0.0 if std_v <= zero_var_eps else std_v)

        digest = self._compute_digest(
            state.recipe_version,
            state.run_ids,
            (avg_gw[0], avg_gw[1], avg_gw[2], avg_gw[3]),
            avg_gb,
        )
        return FoldedBatchMetrics(
            recipe_version=state.recipe_version,
            active_count=state.active_count,
            total_weight=_frac_to_float(state.total_weight),
            avg_grad_w=(avg_gw[0], avg_gw[1], avg_gw[2], avg_gw[3]),
            avg_grad_b=avg_gb,
            mean_loss=mean_loss,
            feature_means=(f_means[0], f_means[1], f_means[2], f_means[3]),
            feature_stds=(f_stds[0], f_stds[1], f_stds[2], f_stds[3]),
            digest=digest,
        )

    @staticmethod
    def _compute_digest(
        recipe_version: str,
        run_ids: tuple[str, ...],
        avg_grad_w: tuple[float, float, float, float],
        avg_grad_b: float,
    ) -> str:
        h = hashlib.sha256()
        h.update(recipe_version.encode("utf-8"))
        for rid in run_ids:
            h.update(b"|")
            h.update(rid.encode("utf-8"))
        h.update(f"|{avg_grad_w[0]:.15g},{avg_grad_w[1]:.15g},{avg_grad_w[2]:.15g},{avg_grad_w[3]:.15g},{avg_grad_b:.15g}".encode("utf-8"))
        return h.hexdigest()[:16]
