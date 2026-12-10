"""SQLite WAL recipe ledger, optimistic concurrency, and retraction contracts."""

from __future__ import annotations

from dataclasses import dataclass


class OptimisticLockError(RuntimeError):
    """Raised when expected_lock_rev does not match current authoritative ledger revision."""


class RecipeNotFoundError(KeyError):
    """Raised when a requested recipe version does not exist in the ledger."""


@dataclass(frozen=True, slots=True)
class RecipeSnapshot:
    """Authoritative versioned decoction concentration recipe and model state."""

    recipe_version: str
    brix_scales: tuple[float, float, float, float]
    weights: tuple[float, float, float, float]
    bias: float
    step_index: int
    lock_rev: int
    state_epoch: int
    updated_at: float
    base_weights: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    base_bias: float = 0.0

    def to_dict(self) -> dict[str, object]:
        """Convert recipe snapshot into JSON-serializable dictionary."""
        return {
            "recipe_version": self.recipe_version,
            "brix_scales": list(self.brix_scales),
            "weights": list(self.weights),
            "bias": self.bias,
            "step_index": self.step_index,
            "lock_rev": self.lock_rev,
            "state_epoch": self.state_epoch,
            "updated_at": self.updated_at,
            "base_weights": list(self.base_weights),
            "base_bias": self.base_bias,
        }


@dataclass(frozen=True, slots=True)
class CommittedRunRecord:
    """Persisted kettle assay entry stored inside the recipe ledger."""

    run_id: str
    batch_id: str
    kettle_id: str
    shard_id: str
    recipe_version: str
    state_epoch: int
    payload_json: str
    retracted: bool = False


@dataclass(frozen=True, slots=True)
class CommitReceipt:
    """Receipt returned by an idempotent batch commit operation."""

    batch_id: str
    idempotency_key: str
    deduplicated: bool
    snapshot: RecipeSnapshot
    committed_run_count: int

    def to_dict(self) -> dict[str, object]:
        """Serialize receipt for CLI and HTTP responses."""
        return {
            "batch_id": self.batch_id,
            "idempotency_key": self.idempotency_key,
            "deduplicated": self.deduplicated,
            "committed_run_count": self.committed_run_count,
            "snapshot": self.snapshot.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class RetractionResult:
    """Summary of late-kettle retraction and state epoch advancement."""

    retracted_run_ids: tuple[str, ...]
    remaining_active_runs: tuple[CommittedRunRecord, ...]
    recipe_version: str
    old_epoch: int
    new_epoch: int
    lock_rev: int
    reset_snapshot: RecipeSnapshot
