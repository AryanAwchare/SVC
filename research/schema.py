"""Pydantic schemas for structured extraction of SVC research papers."""
from typing import List, Optional
from pydantic import BaseModel, Field


class TensorContract(BaseModel):
    input_sr_hz: int = 44100
    output_sr_hz: int = 44100
    requires_f0: bool = True
    requires_speaker_embedding: bool = True
    uses_discrete_content_tokens: bool = False
    uses_ddsp_prior: bool = False
    uses_rl_alignment: bool = False


class PaperExtract(BaseModel):
    paper_id: str
    title: str
    venue_or_arxiv: str
    year: int
    target_failure_modes: List[str] = Field(default_factory=list)
    contract: TensorContract
    core_mechanisms: List[str] = Field(default_factory=list)
    key_losses: List[str] = Field(default_factory=list)
    known_limitations: List[str] = Field(default_factory=list)


class CompatibilityReport(BaseModel):
    compatible: bool
    selected_papers: List[str]
    covered_failure_modes: List[str]
    uncovered_failure_modes: List[str]
    bottleneck_warnings: List[str]
    recommended_bridges: List[str]
