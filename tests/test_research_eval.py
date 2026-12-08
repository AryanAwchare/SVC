"""Tests for Phase 1 evaluation metrics and Phase 2 research paper synthesis tools."""
import numpy as np

from eval.metrics import (
    compute_f0_rmse_cents,
    compute_spectral_convergence,
    compute_bleed_leakage_ratio,
    evaluate_pair,
)
from eval.run_benchmark import export_scorecard_markdown
from research.compatibility import (
    load_papers_db,
    find_papers_for_failure_mode,
    check_pipeline_compatibility,
    propose_hybrid_architecture,
)


def test_eval_metrics_and_scorecard(tmp_path):
    sr = 16000
    t = np.linspace(0, 0.5, sr // 2, endpoint=False)
    ref_sig = np.sin(2 * np.pi * 220.0 * t)
    pred_sig = np.sin(2 * np.pi * 220.0 * t)
    inst_sig = np.sin(2 * np.pi * 330.0 * t)

    f0_ref = np.array([220.0, 220.0, 0.0, 440.0])
    f0_pred = np.array([220.0, 220.0, 0.0, 440.0])
    rmse, vuv = compute_f0_rmse_cents(f0_ref, f0_pred)
    assert rmse == 0.0
    assert vuv == 1.0

    assert compute_spectral_convergence(ref_sig, pred_sig) == 0.0
    assert compute_bleed_leakage_ratio(pred_sig, inst_sig) < 0.05

    rec = evaluate_pair("track_01", "hybrid-svc", ref_sig, pred_sig, inst_sig, f0_ref, f0_pred)
    md_path = tmp_path / "scorecard.md"
    md = export_scorecard_markdown([rec], str(md_path))
    assert "track_01" in md
    assert "hybrid-svc" in md


def test_research_paper_synthesis_and_compatibility():
    papers = load_papers_db()
    assert len(papers) >= 5

    formant_papers = find_papers_for_failure_mode("cross_gender_formant_drift")
    assert any(p.paper_id in ("hq-svc", "knn-svc") for p in formant_papers)

    report = propose_hybrid_architecture(
        ["timbre_leakage", "cross_gender_formant_drift", "harmony_interference"]
    )
    assert report.compatible is True
    assert report.uncovered_failure_modes == []
    assert len(report.selected_papers) >= 2

    # Check warning when 16kHz extractor (knn-svc) is included without RL alignment
    knn_only = check_pipeline_compatibility(["knn-svc"])
    assert any("16000 Hz" in w for w in knn_only.bottleneck_warnings)
    assert any("Flow-GRPO" in b for b in knn_only.recommended_bridges)
