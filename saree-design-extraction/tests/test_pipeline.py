"""End to end on synthetic photos: features -> sort -> borders -> mine -> specs -> evaluate."""

import argparse

from saree_design import cli
from saree_design.evaluate import evaluate


def test_demo_pipeline(tmp_path, spark):
    work = tmp_path / "work"
    cli.cmd_demo(argparse.Namespace(work=str(work), n=6))

    assert (work / "contact_sheets" / "index.html").exists()
    assert any((work / "tiles").glob("*.png"))
    assert (work / "swatches" / "demo_new_design.png").exists()
    assert (work / "gold" / "design_rules").exists() and (work / "gold" / "border_families").exists()

    report = evaluate(work, work / "raw_truth.json")
    assert report["motif_period_accuracy"] >= 0.8
    assert report["body_layout_accuracy"] >= 0.8

    # Rerunning the Python steps skips work already done.
    from saree_design.extract import run_extraction
    from saree_design.features import extract_features

    assert extract_features(work / "raw", work / "bronze" / "images", source="synthetic", progress=False) == 0
    assert run_extraction(work / "silver" / "manifest", work / "raw", work, progress=False) == 0
