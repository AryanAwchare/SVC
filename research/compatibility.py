"""Compatibility checking and hybrid architecture synthesis from extracted papers."""
import json
import os
from typing import List, Optional, Set
from .schema import PaperExtract, CompatibilityReport


DEFAULT_DB_PATH = os.path.join(os.path.dirname(__file__), "papers_db.json")


def load_papers_db(db_path: Optional[str] = None) -> List[PaperExtract]:
    """Loads structured paper extracts from JSON."""
    target = db_path or DEFAULT_DB_PATH
    with open(target, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [PaperExtract.model_validate(item) for item in raw]


def find_papers_for_failure_mode(failure_mode: str, db_path: Optional[str] = None) -> List[PaperExtract]:
    """Returns all papers whose target_failure_modes include the requested failure mode."""
    papers = load_papers_db(db_path)
    return [p for p in papers if failure_mode in p.target_failure_modes]


def check_pipeline_compatibility(
    paper_ids: List[str],
    desired_failure_modes: Optional[List[str]] = None,
    db_path: Optional[str] = None
) -> CompatibilityReport:
    """Checks tensor-contract compatibility and failure-mode coverage across selected papers."""
    papers_by_id = {p.paper_id: p for p in load_papers_db(db_path)}
    selected: List[PaperExtract] = []
    warnings: List[str] = []
    bridges: List[str] = []

    for pid in paper_ids:
        if pid not in papers_by_id:
            warnings.append(f"Unknown paper_id '{pid}' in selection.")
        else:
            selected.append(papers_by_id[pid])

    covered: Set[str] = set()
    for p in selected:
        covered.update(p.target_failure_modes)
        if p.contract.input_sr_hz < 44100:
            warnings.append(
                f"{p.paper_id} consumes {p.contract.input_sr_hz} Hz input; "
                "requires parallel 44.1 kHz F0/harmonic bypass to avoid upper-band loss."
            )
            bridges.append(f"Bypass 44.1 kHz RMVPE F0 + DDSP scaffold around {p.paper_id} feature extractor.")

    has_ddsp = any(p.contract.uses_ddsp_prior for p in selected)
    has_rl = any(p.contract.uses_rl_alignment for p in selected)
    if not has_ddsp:
        warnings.append("No DDSP / additive harmonic prior selected; cross-gender formants may drift.")
        bridges.append("Add DDSP / additive synthesis scaffold (HQ-SVC / kNN-SVC) before neural refinement.")
    if not has_rl:
        warnings.append("No RL / Flow-GRPO perceptual alignment selected; in-mix intelligibility unoptimized.")
        bridges.append("Add Flow-GRPO post-training with mix-level reward (YingMusic-SVC extension).")

    desired = desired_failure_modes or []
    uncovered = [m for m in desired if m not in covered]

    return CompatibilityReport(
        compatible=len(selected) > 0 and not uncovered,
        selected_papers=[p.paper_id for p in selected],
        covered_failure_modes=sorted(covered),
        uncovered_failure_modes=uncovered,
        bottleneck_warnings=warnings,
        recommended_bridges=bridges,
    )


def propose_hybrid_architecture(
    desired_failure_modes: List[str],
    db_path: Optional[str] = None
) -> CompatibilityReport:
    """Greedily selects a minimal set of complementary papers covering target failure modes."""
    papers = load_papers_db(db_path)
    remaining = set(desired_failure_modes)
    chosen_ids: List[str] = []

    while remaining:
        best_paper: Optional[PaperExtract] = None
        best_gain = 0
        for p in papers:
            if p.paper_id in chosen_ids:
                continue
            gain = len(remaining.intersection(p.target_failure_modes))
            if gain > best_gain:
                best_gain = gain
                best_paper = p
        if best_paper is None:
            break
        chosen_ids.append(best_paper.paper_id)
        remaining -= set(best_paper.target_failure_modes)

    return check_pipeline_compatibility(chosen_ids, desired_failure_modes, db_path=db_path)
