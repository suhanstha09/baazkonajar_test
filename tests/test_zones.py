"""Stage 2 zone tests: polygon validation, anchors, label filters, gating."""

from __future__ import annotations

import pytest

from vms_vision.config import DEFAULT_CONFIG, ZoneConfig, ZonesConfig, parse_config
from vms_vision.zones import (
    Zone,
    ZoneError,
    ZoneMatcher,
    box_anchor,
    point_in_polygon,
    point_on_segment,
    validate_polygon,
)

SQUARE = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
ROAD = ((0.05, 0.55), (0.95, 0.55), (1.0, 1.0), (0.0, 1.0))
BOWTIE = ((0.0, 0.0), (1.0, 1.0), (1.0, 0.4), (0.0, 1.0))


def test_point_in_polygon_inside_and_outside():
    assert point_in_polygon(0.5, 0.5, SQUARE)
    assert not point_in_polygon(1.5, 0.5, SQUARE)
    assert not point_in_polygon(-0.01, 0.5, SQUARE)


def test_point_in_polygon_boundary_is_inclusive():
    assert point_in_polygon(0.0, 0.0, SQUARE)  # vertex
    assert point_in_polygon(1.0, 0.5, SQUARE)  # right edge
    assert point_in_polygon(0.5, 1.0, SQUARE)  # bottom edge
    assert point_in_polygon(0.5, 0.55, ROAD)  # top edge of road polygon
    assert point_in_polygon(0.1, 0.6, ROAD)


def test_point_on_segment():
    assert point_on_segment(0.5, 0.5, 0.0, 0.0, 1.0, 1.0)
    assert point_on_segment(0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    assert not point_on_segment(0.5, 0.6, 0.0, 0.0, 1.0, 1.0)


def test_box_anchor_modes_and_clamping():
    assert box_anchor(0.2, 0.3, 0.2, 0.4) == pytest.approx((0.3, 0.7))
    assert box_anchor(0.2, 0.3, 0.2, 0.4, "center") == pytest.approx((0.3, 0.5))
    assert box_anchor(0.9, 0.9, 0.2, 0.2) == pytest.approx((1.0, 1.0))
    with pytest.raises(ZoneError, match="anchor"):
        box_anchor(0.1, 0.1, 0.1, 0.1, "top_left")


def test_validate_polygon_rejects_bad_shapes():
    with pytest.raises(ZoneError, match="at least 3"):
        validate_polygon([[0.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ZoneError, match="within"):
        validate_polygon([[0.0, 0.0], [1.2, 0.0], [1.0, 1.0]])
    with pytest.raises(ZoneError, match="zero area"):
        validate_polygon([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]])
    with pytest.raises(ZoneError, match="self-intersect"):
        validate_polygon(BOWTIE)
    with pytest.raises(ZoneError, match="zero-length"):
        validate_polygon([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])


def test_validate_polygon_accepts_simple_shapes():
    points = validate_polygon([[0, 0], [1, 0], [1, 1], [0, 1]])
    assert points == ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))


def test_zone_label_filter_and_bottom_anchor():
    zone = Zone(name="road", points=ROAD, labels=frozenset({"car", "truck"}))
    assert zone.label_allowed("car")
    assert not zone.label_allowed("person")
    # A tall box whose bottom-center lands on the road passes even though the
    # box center is above the road polygon.
    assert zone.matches("car", 0.40, 0.20, 0.20, 0.50)  # bottom-center=(0.5, 0.7)
    assert not zone.matches("car", 0.40, 0.00, 0.20, 0.30)  # bottom=(0.5, 0.3)
    assert not zone.matches("person", 0.40, 0.20, 0.20, 0.50)


def test_zone_with_empty_labels_matches_every_label():
    zone = Zone(name="all", points=SQUARE)
    assert zone.matches("person", 0.1, 0.1, 0.1, 0.1)
    assert zone.matches("license_plate", 0.1, 0.1, 0.1, 0.1)


def test_zone_rejects_bad_definitions():
    with pytest.raises(ZoneError, match="name"):
        Zone(name="", points=SQUARE)
    with pytest.raises(ZoneError, match="self-intersect"):
        Zone(name="bad", points=BOWTIE)
    with pytest.raises(ZoneError, match="labels"):
        Zone(name="bad", points=SQUARE, labels="car")  # type: ignore[arg-type]


def test_matcher_without_zones_passes_everything():
    matcher = ZoneMatcher([], anchor="bottom_center", require_match=True)
    allowed, hits = matcher.allows("person", 0.1, 0.1, 0.1, 0.1)
    assert allowed is True
    assert hits == ()
    assert matcher.require_match is False


def test_matcher_requires_zone_match_when_configured():
    zones = [
        Zone(name="road", points=ROAD, labels=frozenset({"car"})),
        Zone(name="sidewalk", points=((0.0, 0.80), (1.0, 0.80), (1.0, 1.0), (0.0, 1.0)), labels=frozenset({"person"})),
    ]
    matcher = ZoneMatcher(zones, anchor="bottom_center", require_match=True)
    assert matcher.require_match is True
    allowed, hits = matcher.allows("car", 0.4, 0.3, 0.2, 0.4)  # bottom (0.5, 0.7) on road
    assert allowed and hits == ("road",)
    allowed, hits = matcher.allows("car", 0.4, 0.0, 0.2, 0.2)  # in the sky
    assert not allowed and hits == ()
    allowed, hits = matcher.allows("person", 0.4, 0.5, 0.2, 0.45)  # bottom (0.5, 0.95) sidewalk
    assert allowed and hits == ("sidewalk",)
    allowed, hits = matcher.allows("person", 0.4, 0.2, 0.2, 0.5)  # bottom (0.5, 0.7) not sidewalk
    assert not allowed and hits == ()


def test_matcher_label_filter_can_exclude_label_entirely():
    matcher = ZoneMatcher([Zone(name="road", points=SQUARE, labels=frozenset({"car"}))])
    allowed, hits = matcher.allows("person", 0.1, 0.1, 0.1, 0.1)
    assert allowed is False and hits == ()


def test_matcher_center_anchor():
    zones = [Zone(name="upper", points=((0.0, 0.0), (1.0, 0.0), (1.0, 0.5), (0.0, 0.5)))]
    matcher = ZoneMatcher(zones, anchor="center")
    # Box center (0.5, 0.3) inside; bottom (0.5, 0.5) is on the boundary anyway.
    assert matcher.allows("car", 0.4, 0.2, 0.2, 0.2)[0]
    # Box center (0.5, 0.6) outside; bottom would also be outside.
    assert not matcher.allows("car", 0.4, 0.5, 0.2, 0.2)[0]


def test_camera_zones_required_forces_match_even_when_global_false():
    corner = ((0.5, 0.5), (1.0, 0.5), (1.0, 1.0), (0.5, 1.0))
    matcher = ZoneMatcher(
        [Zone(name="gate", points=corner)],
        require_match=False,
        camera_zones_required=True,
        camera_id="cam1",
    )
    assert matcher.require_match is True
    assert not matcher.allows("person", 0.0, 0.0, 0.1, 0.1)[0]
    allowed, hits = matcher.allows("person", 0.6, 0.6, 0.1, 0.1)
    assert allowed and hits == ("gate",)
    # Without the camera flag, require_match=False passes unmatched detections.
    relaxed = ZoneMatcher([Zone(name="gate", points=corner)], require_match=False)
    assert relaxed.require_match is False
    assert relaxed.allows("person", 0.0, 0.0, 0.1, 0.1) == (True, ())


def test_camera_zones_required_without_zones_is_rejected():
    with pytest.raises(ZoneError, match="zones_required"):
        ZoneMatcher([], camera_zones_required=True, camera_id="cam1")


def test_duplicate_zone_names_rejected():
    with pytest.raises(ZoneError, match="duplicate"):
        ZoneMatcher([Zone(name="a", points=SQUARE), Zone(name="a", points=ROAD)])


def test_matcher_from_config_and_zone_validation_on_build():
    data = {
        **DEFAULT_CONFIG,
        "zones": {
            "require_match": True,
            "anchor": "bottom_center",
            "cameras": {
                "cam1": [
                    {
                        "name": "main_road",
                        "points": [[0.05, 0.55], [0.95, 0.55], [1.0, 1.0], [0.0, 1.0]],
                        "labels": ["car", "truck"],
                    }
                ]
            },
        },
    }
    config = parse_config(data)
    matcher = ZoneMatcher.from_config(config.zones, "cam1")
    assert matcher.require_match
    allowed, hits = matcher.allows("car", 0.4, 0.3, 0.2, 0.4)
    assert allowed and hits == ("main_road",)
    assert not matcher.allows("car", 0.4, 0.0, 0.2, 0.2)[0]
    # Camera without zones passes everything.
    other = ZoneMatcher.from_config(config.zones, "cam2")
    assert not other.require_match
    assert other.allows("person", 0.0, 0.0, 0.1, 0.1)[0]
    described = matcher.describe()
    assert described["anchor"] == "bottom_center"
    assert described["zones"][0]["name"] == "main_road"


def test_matcher_rejects_invalid_direct_config():
    bad = ZonesConfig(
        require_match=True,
        anchor="bottom_center",
        cameras={"cam1": (ZoneConfig(name="bowtie", points=BOWTIE, labels=()),)},
    )
    with pytest.raises(ZoneError, match="self-intersect"):
        ZoneMatcher.from_config(bad, "cam1")
    with pytest.raises(ZoneError, match="anchor"):
        ZoneMatcher([], anchor="nope")
    with pytest.raises(ZoneError, match="Zone"):
        ZoneMatcher(["not-a-zone"])  # type: ignore[list-item]
