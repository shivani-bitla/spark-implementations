"""Command line for every step. All outputs go under one work directory:

    WORK/bronze/images          features per image            (features)
    WORK/bronze/clip_tags       CLIP view and tags            (tag, optional)
    WORK/silver/manifest        dedupe, quality, view         (sort, Spark)
    WORK/contact_sheets/        thumbnails for manual review  (sort)
    WORK/bronze/border_bands    bands per border strip        (borders)
    WORK/bronze/body_repeats    body layout per panel         (borders)
    WORK/tiles/                 one repeat unit per motif band (borders)
    WORK/bronze/tile_embeddings DINOv2 tile embeddings        (embed, optional)
    WORK/public/met.jsonl       Met records                   (ingest-met)
    WORK/silver/catalog         all sources                   (catalog, Spark)
    WORK/gold/...               itemsets, rules, families, motifs, specs   (mine, specs; Spark)
    WORK/swatches/              rendered specs                (specs)

Run `python -m saree_design.cli demo --work WORK` to try everything on synthetic images.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _spark():
    from saree_design.spark import get_spark

    spark = get_spark()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def _exists(path: Path) -> bool:
    return path.exists() and any(path.glob("*.parquet"))


def cmd_features(args):
    from saree_design.features import extract_features

    n = extract_features(args.input, Path(args.work) / "bronze" / "images", source=args.source,
                         licence=args.licence, chunk_size=args.chunk_size)
    print(f"features: {n} new images")


def cmd_tag(args):
    from saree_design.models import tag_images

    work = Path(args.work)
    tag_images(work / "bronze" / "images", args.input, work / "bronze" / "clip_tags", batch_size=args.batch_size)


def cmd_sort(args):
    import pandas as pd

    from saree_design.contact_sheet import make_contact_sheets
    from saree_design.spark.manifest import build_manifest, read_reviews, summary

    work = Path(args.work)
    spark = _spark()
    images = spark.read.parquet(str(work / "bronze" / "images"))
    tags_path = work / "bronze" / "clip_tags"
    tags = spark.read.parquet(str(tags_path)) if _exists(tags_path) else None
    reviews_path = Path(args.reviews) if args.reviews else work / "reviews.csv"
    reviews = read_reviews(spark, str(reviews_path)) if reviews_path.exists() else None
    manifest = build_manifest(images, tags, reviews, max_distance=args.max_distance,
                              min_side=args.min_side, blur_threshold=args.blur_threshold)
    manifest.write.mode("overwrite").parquet(str(work / "silver" / "manifest"))
    summary(spark.read.parquet(str(work / "silver" / "manifest"))).show(50, truncate=False)
    if args.input and not args.no_sheets:
        pdf = pd.read_parquet(work / "silver" / "manifest",
                              columns=["image_id", "path", "view", "quality_flag", "is_canonical"])
        sheets = make_contact_sheets(pdf, args.input, work / "contact_sheets")
        print(f"contact sheets: {len(sheets)} in {work / 'contact_sheets'} (open index.html)")


def cmd_borders(args):
    from saree_design.extract import run_extraction

    work = Path(args.work)
    n = run_extraction(work / "silver" / "manifest", args.input, work, chunk_size=args.chunk_size)
    print(f"borders: {n} photos analysed")
    import pandas as pd

    photos = pd.read_parquet(work / "bronze" / "photos")
    failed = photos[photos["error"].notna()]
    print(f"borders: {int((photos['strips'] > 0).sum())} photos with a border strip, {len(failed)} errors")
    if len(failed):
        print(failed["error"].value_counts().head(5).to_string())


def cmd_embed(args):
    from saree_design.models import embed_tiles

    work = Path(args.work)
    n = embed_tiles(work / "bronze" / "border_bands", work / "tiles", work / "bronze" / "tile_embeddings")
    print(f"embeddings: {n} tiles")


def cmd_ingest_met(args):
    from saree_design.ingest.met import download_images, fetch_objects

    work = Path(args.work)
    out = work / "public" / "met.jsonl"
    added = fetch_objects(args.query, out, limit=args.limit)
    print(f"met: {added} new public-domain records in {out}")
    if args.download:
        print(f"met: {download_images(out, work / 'public' / 'met_images')} images downloaded")


def cmd_catalog(args):
    from saree_design.ingest.indofashion import load_sarees
    from saree_design.spark.catalog import (build_catalog, catalog_summary, indofashion_to_catalog,
                                            met_to_catalog, personal_to_catalog)

    work = Path(args.work)
    spark = _spark()
    parts = [personal_to_catalog(spark.read.parquet(str(work / "silver" / "manifest")))]
    met = work / "public" / "met.jsonl"
    if met.exists():
        parts.append(met_to_catalog(spark.read.json(str(met))))
    if args.indofashion:
        parts.append(indofashion_to_catalog(load_sarees(spark, args.indofashion)))
    catalog = build_catalog(spark, parts)
    catalog.write.mode("overwrite").partitionBy("source").parquet(str(work / "silver" / "catalog"))
    catalog_summary(spark.read.parquet(str(work / "silver" / "catalog"))).show(50, truncate=False)


def cmd_mine(args):
    from saree_design.spark.mining import border_families, cluster_embeddings, design_items, mine_combinations

    work = Path(args.work)
    spark = _spark()
    bands = spark.read.parquet(str(work / "bronze" / "border_bands"))
    body_path = work / "bronze" / "body_repeats"
    body = spark.read.parquet(str(body_path)) if _exists(body_path) else None
    gold = work / "gold"

    baskets = design_items(bands, body)
    itemsets, rules = mine_combinations(baskets, args.min_support, args.min_confidence)
    itemsets.write.mode("overwrite").parquet(str(gold / "design_itemsets"))
    rules.write.mode("overwrite").parquet(str(gold / "design_rules"))
    print("== frequent design combinations ==")
    spark.read.parquet(str(gold / "design_itemsets")).filter("size >= 2").show(15, truncate=False)
    print("== association rules ==")
    spark.read.parquet(str(gold / "design_rules")).show(15, truncate=False)

    strips, families, silhouette = border_families(bands, k=args.k)
    strips.write.mode("overwrite").parquet(str(gold / "border_strips"))
    families.write.mode("overwrite").parquet(str(gold / "border_families"))
    print(f"== border families (silhouette {silhouette if silhouette is None else round(silhouette, 3)}) ==")
    spark.read.parquet(str(gold / "border_families")).show(20, truncate=False)

    emb_path = work / "bronze" / "tile_embeddings"
    if _exists(emb_path):
        motifs, sil = cluster_embeddings(spark.read.parquet(str(emb_path)), k=args.motif_k)
        motifs.drop("embedding").write.mode("overwrite").parquet(str(gold / "motif_clusters"))
        print(f"motif clusters written (silhouette {sil})")


def cmd_specs(args):
    from saree_design.render import load_specs, save_swatch
    from saree_design.spark.specs import build_specs

    work = Path(args.work)
    spark = _spark()
    bands = spark.read.parquet(str(work / "bronze" / "border_bands"))
    body_path, fam_path, cat_path = work / "bronze" / "body_repeats", work / "gold" / "border_strips", work / "silver" / "catalog"
    specs = build_specs(
        bands,
        spark.read.parquet(str(body_path)) if _exists(body_path) else None,
        spark.read.parquet(str(fam_path)) if fam_path.exists() else None,
        spark.read.parquet(str(cat_path)) if cat_path.exists() else None,
    )
    specs.write.mode("overwrite").parquet(str(work / "gold" / "design_specs"))
    all_specs = load_specs(work / "gold" / "design_specs")
    out = work / "swatches"
    for spec in all_specs[: args.max_swatches]:
        save_swatch(spec, out / f"{spec['design']}.png", tiles_dir=work / "tiles")
        (out / f"{spec['design']}.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(f"specs: {len(all_specs)} designs, swatches in {out}")


def cmd_evaluate(args):
    import pandas as pd

    from saree_design.evaluate import evaluate

    report = evaluate(args.work, args.truth)
    details = report.pop("details")
    for key, value in report.items():
        print(f"{key}: {value}")
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(details[["path", "true", "found"]].to_string(index=False))
    return report


def cmd_demo(args):
    """Synthetic end-to-end run: sample images -> features -> sort -> borders -> mine -> specs -> a recombined design."""
    from saree_design.render import combine, load_specs, recolour, save_swatch
    from saree_design.synthetic import write_sample_folder

    work = Path(args.work)
    raw = work / "raw"
    write_sample_folder(raw, n=args.n)
    common = dict(work=str(work), input=str(raw))
    cmd_features(argparse.Namespace(**common, source="synthetic", licence="CC0", chunk_size=500))
    cmd_sort(argparse.Namespace(**common, reviews=None, max_distance=6, min_side=400, blur_threshold=60.0,
                                no_sheets=False))
    cmd_borders(argparse.Namespace(**common, chunk_size=100))
    cmd_mine(argparse.Namespace(work=str(work), min_support=0.2, min_confidence=0.6, k=3, motif_k=10))
    cmd_specs(argparse.Namespace(work=str(work), max_swatches=50))
    print("== accuracy against the synthetic ground truth ==")
    cmd_evaluate(argparse.Namespace(work=str(work), truth=str(work / "raw_truth.json")))
    specs = load_specs(work / "gold" / "design_specs")
    if len(specs) >= 2:
        new = recolour(combine(specs[0], specs[1], name="demo_new_design"), {"gold": "silver"})
        save_swatch(new, work / "swatches" / "demo_new_design.png", tiles_dir=work / "tiles")
        (work / "swatches" / "demo_new_design.json").write_text(json.dumps(new, indent=2), encoding="utf-8")
        print(f"new design: {work / 'swatches' / 'demo_new_design.png'}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="saree_design", description="Saree design extraction pipeline")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, func, help_text, needs_input=False):
        s = sub.add_parser(name, help=help_text)
        s.add_argument("--work", required=True, help="work directory for all outputs")
        if needs_input:
            s.add_argument("--input", required=True, help="folder of original photos (never modified)")
        s.set_defaults(func=func)
        return s

    s = add("features", cmd_features, "hashes, size, EXIF date, blur per image", needs_input=True)
    s.add_argument("--source", default="personal")
    s.add_argument("--licence", default="private")
    s.add_argument("--chunk-size", type=int, default=500)

    s = add("tag", cmd_tag, "CLIP view and attribute tags (needs requirements-models.txt)", needs_input=True)
    s.add_argument("--batch-size", type=int, default=32)

    s = add("sort", cmd_sort, "Spark: dedupe, quality flags, views, contact sheets")
    s.add_argument("--input", help="photo folder, for contact sheets")
    s.add_argument("--reviews", help="CSV of manual corrections (path,view); default WORK/reviews.csv")
    s.add_argument("--max-distance", type=int, default=6, help="max perceptual-hash bits for near duplicates")
    s.add_argument("--min-side", type=int, default=400)
    s.add_argument("--blur-threshold", type=float, default=60.0)
    s.add_argument("--no-sheets", action="store_true")

    s = add("borders", cmd_borders, "border bands, repeat tiles and body layout per photo", needs_input=True)
    s.add_argument("--chunk-size", type=int, default=100)

    add("embed", cmd_embed, "DINOv2 embeddings of repeat tiles (needs requirements-models.txt)")

    s = add("ingest-met", cmd_ingest_met, "public-domain saris and textiles from the Met Open Access API")
    s.add_argument("--query", nargs="+", default=["sari", "saree"])
    s.add_argument("--limit", type=int)
    s.add_argument("--download", action="store_true", help="also download the images")

    s = add("catalog", cmd_catalog, "Spark: one catalog across personal and public sources")
    s.add_argument("--indofashion", help="IndoFashion metadata JSON Lines (path or glob)")

    s = add("mine", cmd_mine, "Spark MLlib: FP-Growth combinations, border families, motif clusters")
    s.add_argument("--min-support", type=float, default=0.05)
    s.add_argument("--min-confidence", type=float, default=0.6)
    s.add_argument("--k", type=int, default=8, help="number of border families")
    s.add_argument("--motif-k", type=int, default=30, help="number of motif clusters")

    s = add("specs", cmd_specs, "Spark: layered design specs, plus rendered swatches")
    s.add_argument("--max-swatches", type=int, default=200)

    s = add("evaluate", cmd_evaluate, "accuracy of border and body analysis against a truth JSON")
    s.add_argument("--truth", required=True)

    s = add("demo", cmd_demo, "run the whole pipeline on synthetic images")
    s.add_argument("--n", type=int, default=12)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
