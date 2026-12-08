"""Scorecard generator and CLI runner for SVC benchmarking."""
import json
import argparse
from typing import List
from .metrics import BenchmarkRecord


def export_scorecard_markdown(records: List[BenchmarkRecord], out_path: str) -> str:
    """Writes a formatted Markdown comparison table from benchmark records."""
    lines = [
        "# SVC Benchmark Scorecard",
        "",
        "| Track | Engine | F0 RMSE (cents) | V/UV Acc | Spectral Conv | Bleed Ratio | Peak (dBFS) | Clip Ratio |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in records:
        f0_s = f"{r.f0_rmse_cents:.2f}" if r.f0_rmse_cents is not None else "N/A"
        vuv_s = f"{r.vuv_accuracy:.3f}" if r.vuv_accuracy is not None else "N/A"
        bleed_s = f"{r.bleed_leakage_ratio:.4f}" if r.bleed_leakage_ratio is not None else "N/A"
        lines.append(
            f"| {r.track_id} | {r.engine} | {f0_s} | {vuv_s} | {r.spectral_convergence:.4f} | {bleed_s} | {r.peak_dbfs:.2f} | {r.clipping_ratio:.5f} |"
        )
    content = "\n".join(lines) + "\n"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(content)
    return content


def main():
    parser = argparse.ArgumentParser(description="Export SVC benchmark JSON records to Markdown scorecard")
    parser.add_argument("--input-json", required=True, help="Path to JSON list of BenchmarkRecord objects")
    parser.add_argument("--output-md", required=True, help="Path to write Markdown scorecard")
    args = parser.parse_args()

    with open(args.input_json, "r", encoding="utf-8") as f:
        raw = json.load(f)
    records = [BenchmarkRecord(**item) for item in raw]
    export_scorecard_markdown(records, args.output_md)
    print(f"Exported {len(records)} records to {args.output_md}")


if __name__ == "__main__":
    main()
