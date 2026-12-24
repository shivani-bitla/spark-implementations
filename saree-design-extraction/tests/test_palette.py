import numpy as np

from saree_design.palette import dominant_colours, name_colour


def test_name_colour():
    assert name_colour((128, 0, 0)) == "maroon"
    assert name_colour((212, 175, 55)) == "gold"
    assert name_colour((0, 90, 60)) == "bottle green"


def test_dominant_colours_shares():
    image = np.zeros((10, 10, 3), np.uint8)
    image[:, :7] = (128, 0, 0)
    image[:, 7:] = (212, 175, 55)
    colours = dominant_colours(image, k=2)
    assert [c["name"] for c in colours] == ["maroon", "gold"]
    assert abs(colours[0]["share"] - 0.7) < 0.01
