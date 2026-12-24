import numpy as np
import pytest

from saree_design import bands as B
from saree_design.synthetic import DEFAULT_BORDER, border_strip, folded_photo


def test_split_bands_recovers_structure():
    strip = border_strip()
    found = B.split_bands(strip)
    assert [b.kind for b in found] == [b["kind"] for b in DEFAULT_BORDER]
    heights = [b["height"] for b in DEFAULT_BORDER]
    for band, h in zip(found, heights):
        assert abs((band.bottom - band.top) - h) <= 2
    periods = [b.period_px for b in found if b.kind == "motif"]
    assert periods == pytest.approx([40, 24], abs=0.5)
    assert abs(sum(b.width_ratio for b in found) - 1) < 0.01


def test_repeat_period_on_plain_band_is_none():
    plain = np.full((20, 300, 3), 128, np.uint8)
    assert B.repeat_period(plain) == (None, 0.0)


@pytest.mark.parametrize("angle", [-6, 3])
def test_straighten_removes_rotation(angle):
    image, _ = folded_photo(angle=angle)
    straight, applied = B.straighten(image)
    assert applied == pytest.approx(-angle, abs=0.5)
    assert B.straighten(straight)[1] == pytest.approx(0, abs=0.5)


def test_find_border_strip_in_folded_photo():
    image, (top, bottom) = folded_photo()
    strips = B.find_border_strips(image)
    assert len(strips) == 1
    assert abs(strips[0][0] - top) <= 3 and abs(strips[0][1] - bottom) <= 3


def test_analyse_photo_returns_bands_and_body_regions():
    image, _ = folded_photo(angle=4)
    result = B.analyse_photo(image)
    assert len(result["strips"]) == 1
    strip = result["strips"][0]
    assert [b.kind for b in strip["bands"]] == [b["kind"] for b in DEFAULT_BORDER]
    bodies = B.body_regions(result["image"], [(strip["top"], strip["bottom"])])
    assert len(bodies) == 2
