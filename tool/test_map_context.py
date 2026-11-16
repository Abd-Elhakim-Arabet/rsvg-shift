"""Coordinate/provenance regressions for the read-only context map."""
import math
import unittest
from urllib.parse import parse_qs, urlsplit

from map_context import context_of


class ContextTests(unittest.TestCase):
    def test_marker_and_context_order(self):
        result = context_of(dict(lat=48.85, lon=2.35))
        query = parse_qs(urlsplit(result["embed_url"]).query)
        self.assertEqual(query["marker"], ["48.8500000,2.3500000"])
        west, south, east, north = map(float, query["bbox"][0].split(","))
        self.assertLess(west, 2.35)
        self.assertLess(south, 48.85)
        self.assertGreater(east, 2.35)
        self.assertGreater(north, 48.85)
        width = math.radians(east - west) * 6378137 * math.cos(math.radians(48.85))
        self.assertAlmostEqual(width, 1000, delta=1)

    def test_zero_coordinates_are_valid(self):
        self.assertIsNotNone(context_of(dict(lat=0, lon=0)))

    def test_invalid_coordinates_do_not_become_locations(self):
        for value in [None, "", "unknown", float("nan"), float("inf"), True, [], {}]:
            with self.subTest(value=value):
                self.assertIsNone(context_of(dict(lat=value, lon=2)))
                self.assertIsNone(context_of(dict(lat=2, lon=value)))
        for lat, lon in [(90, 0), (-90, 0), (0, 181), (0, -181)]:
            self.assertIsNone(context_of(dict(lat=lat, lon=lon)))
        self.assertIsNone(context_of({}))

    def test_selection_bounds_are_not_image_georeferencing(self):
        record = dict(lat=51, lon=5, bbox=[-120, -40, 120, 40])
        self.assertEqual(context_of(record), context_of(dict(lat=51, lon=5)))
        self.assertIsNone(context_of(dict(bbox=[4, 50, 6, 52])))

    def test_boundaries_stay_in_map_range(self):
        for lon in [-180, 180]:
            result = context_of(dict(lat=85.0511, lon=lon))
            bounds = list(map(float, parse_qs(urlsplit(result["embed_url"]).query)["bbox"][0].split(",")))
            self.assertGreaterEqual(bounds[0], -180)
            self.assertLessEqual(bounds[2], 180)
            self.assertLessEqual(bounds[3], 85.0511)


if __name__ == "__main__":
    unittest.main()
