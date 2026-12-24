import pytest

from saree_design.body_repeat import detect_repeat
from saree_design.synthetic import body_tile


@pytest.mark.parametrize("layout", ["grid", "half_drop", "half_brick", "diagonal", "scattered"])
@pytest.mark.parametrize("spacing", [40, 60])
def test_layouts(layout, spacing):
    assert detect_repeat(body_tile(layout, spacing=spacing))["repeat_type"] == layout


def test_grid_periods():
    result = detect_repeat(body_tile("grid", spacing=50))
    assert result["period_x_px"] == pytest.approx(50, abs=1)
    assert result["period_y_px"] == pytest.approx(50, abs=1)


def test_motif_with_same_lightness_as_ground():
    # gold on mustard: nearly the same lightness, different hue
    result = detect_repeat(body_tile("half_drop", ground="mustard", motif="gold", spacing=50))
    assert result["repeat_type"] == "half_drop"
