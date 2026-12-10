"""Public exports for kettle batch ingestion and temporal fencing."""

from .contracts import (
    DEFAULT_SHARD_ID,
    BatchIngestError,
    IngestReport,
    IngestSlice,
    KettleAssayRecord,
    validate_batch_size,
)
from .service import KettleBatchIngestor

__all__ = [
    "BatchIngestError",
    "DEFAULT_SHARD_ID",
    "IngestReport",
    "IngestSlice",
    "KettleAssayRecord",
    "KettleBatchIngestor",
    "validate_batch_size",
]
