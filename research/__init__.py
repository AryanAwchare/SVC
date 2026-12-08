"""Structured research paper schema and compatibility synthesis tools."""
from .schema import PaperExtract, TensorContract, CompatibilityReport
from .compatibility import (
    load_papers_db,
    find_papers_for_failure_mode,
    check_pipeline_compatibility,
    propose_hybrid_architecture,
)

__all__ = [
    "PaperExtract",
    "TensorContract",
    "CompatibilityReport",
    "load_papers_db",
    "find_papers_for_failure_mode",
    "check_pipeline_compatibility",
    "propose_hybrid_architecture",
]
