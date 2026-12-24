from saree_design.spark.dedupe import candidate_pairs, dedupe
from saree_design.spark.manifest import build_manifest

SCHEMA = ("image_id string, path string, source string, licence string, file_size long, sha256 string, "
          "phash long, width long, height long, taken_at string, blur_score double, brightness double, error string")


def row(image_id, path, sha, phash, w=4000, h=3000, size=3_000_000, blur=500.0, error=None):
    return (image_id, path, "personal", "private", size, sha, phash, w, h, None, blur, 120.0, error)


def images(spark):
    return spark.createDataFrame([
        row("a", "IMG_1.jpg", "s1", 0b0),
        row("e", "IMG_1 (1).jpg", "s1", 0b0),                      # exact copy of a
        row("b", "WhatsApp b.jpg", "s2", 0b111, 1000, 750, 90_000),  # 3 bits from a
        row("c", "c.jpg", "s3", 0b111111, 1000, 750, 80_000),        # 3 bits from b, 6 from a
        row("d", "d.jpg", "s4", -1),                                 # all 64 bits differ
        row("x", "small.jpg", "s5", 0x0F0F0F0F, 300, 200),
        row("y", "blurry.jpg", "s6", 0x00FF00FF00, blur=5.0),
        row("z", "broken.jpg", None, None, None, None, None, None, "OSError: truncated"),
    ], SCHEMA)


def test_candidate_pairs_within_distance(spark):
    pairs = {(r.id_a, r.id_b): r.distance for r in candidate_pairs(images(spark), max_distance=3).collect()}
    assert pairs == {("a", "b"): 3, ("a", "e"): 0, ("b", "c"): 3, ("b", "e"): 3}


def test_dedupe_groups_chains_and_picks_original(spark):
    result = {r.image_id: r for r in dedupe(images(spark), max_distance=3).collect()}
    group = {i for i, r in result.items() if r.dup_group == result["a"].dup_group}
    assert group == {"a", "b", "c", "e"}
    assert result["a"].is_canonical and not result["e"].is_canonical  # same size: original name wins
    assert result["a"].is_exact_dup and result["e"].is_exact_dup and not result["b"].is_exact_dup
    assert result["d"].group_size == 1 and result["d"].is_canonical
    assert result["z"].is_canonical  # unreadable files stay, flagged by the manifest


def test_manifest_flags_and_reviews(spark):
    reviews = spark.createDataFrame([("d.jpg", "draped"), ("IMG_1.jpg", "close_up")], "path string, review_view string")
    m = {r.image_id: r for r in build_manifest(images(spark), reviews=reviews, max_distance=3).collect()}
    assert m["x"].quality_flag == "too_small"
    assert m["y"].quality_flag == "blurry"
    assert m["z"].quality_flag == "error"
    assert m["a"].view == "close_up" and m["a"].reviewed and m["a"].use_for_borders
    assert m["d"].view == "draped" and not m["d"].use_for_borders
    assert m["c"].view == "unknown" and not m["c"].use_for_borders  # duplicate
