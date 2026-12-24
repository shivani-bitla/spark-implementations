import json

from saree_design.render import combine, recolour, render_design
from saree_design.spark.mining import border_families, design_items, mine_combinations
from saree_design.spark.specs import build_specs

BAND_SCHEMA = ("image_id string, strip_index long, band_index long, kind string, width_ratio double, "
               "period_ratio double, periodicity double, texture double, strip_height_px long, tile string, "
               "colour1_name string, colour1_hex string, colour1_share double, "
               "colour2_name string, colour2_hex string, colour2_share double")
BODY_SCHEMA = ("image_id string, panel_index long, repeat_type string, period_x double, period_y double, "
               "strength double, colour1_name string, colour1_hex string, colour1_share double, "
               "colour2_name string, colour2_hex string, colour2_share double")


def temple_border(image_id, ground):
    return [
        (image_id, 0, 0, "line", 0.08, None, 0.1, 1.0, 100, None, "gold", None, 1.0, None, None, None),
        (image_id, 0, 1, "motif", 0.84, 0.4, 0.99, 15.0, 100, None, ground, None, 0.6, "gold", None, 0.4),
        (image_id, 0, 2, "line", 0.08, None, 0.1, 1.0, 100, None, "gold", None, 1.0, None, None, None),
    ]


def wide_border(image_id):
    return [(image_id, 0, i, kind, w, p, 0.9, 10.0, 200, None, "navy", None, 0.7, "silver", None, 0.3)
            for i, (kind, w, p) in enumerate([("line", 0.05, None), ("motif", 0.3, 0.1), ("plain", 0.1, None),
                                              ("motif", 0.3, 0.12), ("texture", 0.2, None), ("line", 0.05, None)])]


def tables(spark):
    rows = []
    for i in range(4):
        rows += temple_border(f"t{i}", "bottle green")
    for i in range(3):
        rows += wide_border(f"w{i}")
    bands = spark.createDataFrame(rows, BAND_SCHEMA)
    body = spark.createDataFrame(
        [(f"t{i}", 0, "half_drop", 0.2, 0.1, 0.99, "maroon", None, 0.9, "gold", None, 0.1) for i in range(4)]
        + [(f"w{i}", 0, "grid", 0.1, 0.1, 0.95, "rani pink", None, 0.9, "silver", None, 0.1) for i in range(3)],
        BODY_SCHEMA)
    return bands, body


def test_fpgrowth_finds_the_temple_combination(spark):
    bands, body = tables(spark)
    baskets = design_items(bands, body)
    t0 = set(baskets.filter("image_id = 't0'").first()["items"])
    assert {"border:gold", "border:bottle green", "body:maroon", "body_layout:half_drop",
            "border_structure:line-motif-line", "border_bands:3"} <= t0
    itemsets, rules = mine_combinations(baskets, min_support=0.5, min_confidence=0.9)
    sets = {frozenset(r["items"]) for r in itemsets.collect()}
    assert frozenset({"body:maroon", "border:bottle green", "border:gold"}) in sets
    rule = rules.filter("array_contains(antecedent, 'body:maroon') and size(antecedent) = 1 "
                        "and array_contains(consequent, 'border:bottle green')").first()
    assert rule is not None and rule["confidence"] == 1.0


def test_border_families_separate_two_styles(spark):
    bands, _ = tables(spark)
    strips, summary, silhouette = border_families(bands, k=2)
    family = {r.image_id: r.family for r in strips.collect()}
    assert len({family[f"t{i}"] for i in range(4)}) == 1
    assert len({family[f"w{i}"] for i in range(3)}) == 1
    assert family["t0"] != family["w0"]
    assert silhouette is not None and silhouette > 0.5
    typical = {r.typical_structure for r in summary.collect()}
    assert typical == {"line-motif-line", "line-motif-plain-motif-texture-line"}


def test_specs_render_recolour_combine(spark):
    bands, body = tables(spark)
    specs = {r.image_id: json.loads(r.spec) for r in build_specs(bands, body).collect()}
    t0 = specs["t0"]
    assert t0["palette"]["ground"] == "maroon"
    assert t0["palette"]["zari"] == "gold"
    assert t0["palette"]["border"][0] == "bottle green"
    assert t0["contrast"] == "contrasting"
    assert [b["kind"] for b in t0["layers"]["border"]["bands"]] == ["line", "motif", "line"]
    assert t0["layers"]["body"]["repeat_type"] == "half_drop"

    new = recolour(combine(t0, specs["w0"], name="new"), {"gold": "silver"})
    assert new["design"] == "new_recoloured"
    assert new["layers"]["body"]["repeat_type"] == "grid"
    assert new["palette"]["zari"] == "silver"
    assert t0["palette"]["zari"] == "gold"  # the source spec is unchanged
    image = render_design(new)
    assert image.shape == (400, 800, 3)
