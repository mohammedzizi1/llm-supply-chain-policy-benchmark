"""Round-trip the published figure data and exercise the optional renderer."""

import csv
import importlib.util
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from analysis import figure_data

TABLES = {"choices": 192, "orders": 24, "regret": 3, "production": 400, "estimates": 5}
STEMS = ("label-effects", "orders-and-regret", "production-transfer")


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class FigureDataTests(unittest.TestCase):
    def test_recompute_source_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)
            figure_data.export(destination)
            for table, n in TABLES.items():
                with self.subTest(table=table):
                    reference = records(figure_data.FIGURES / "data" / f"{table}.csv")
                    actual = records(destination / f"{table}.csv")
                    self.assertEqual(len(reference), n)
                    self.assertEqual(len(actual), n)
                    for target, row in zip(reference, actual, strict=True):
                        self.assertEqual(target.keys(), row.keys())
                        for field, value in target.items():
                            if value != row[field]:
                                self.assertAlmostEqual(float(value), float(row[field]), places=9)

    def test_reject_duplicate_rotation(self):
        rows = list(figure_data.operations.pairs())
        rows[0] = rows[1]
        with self.assertRaisesRegex(ValueError, "matched rotations"):
            figure_data.choice_records(rows)

    def test_pointwise_intervals_cover_pooled_curve(self):
        pooled = [
            r for r in records(figure_data.FIGURES / "data/orders.csv") if r["model"] == "Pooled"
        ]
        self.assertEqual([int(r["period"]) for r in pooled], list(range(1, 7)))
        self.assertEqual([bool(r["lo"]) and bool(r["hi"]) for r in pooled], [True] * 6)
        for row in pooled:
            self.assertLessEqual(float(row["lo"]), float(row["pct"]))
            self.assertLessEqual(float(row["pct"]), float(row["hi"]))
        self.assertAlmostEqual(float(pooled[0]["pct"]), 100 * 76 / 192)
        self.assertAlmostEqual(float(pooled[-1]["pct"]), 100 * 84909 / (192 * 729))


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Install figures/requirements.txt")
class RenderingTests(unittest.TestCase):
    def test_redraw_from_csv(self):
        from PIL import Image

        from analysis import figures

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            figures.render(dest, from_csv=True)
            self.assertEqual(len(list(dest.iterdir())), 9)
            for stem in STEMS:
                with self.subTest(figure=stem):
                    self.assertTrue((dest / f"{stem}.pdf").read_bytes().startswith(b"%PDF-"))
                    svg = ET.parse(dest / f"{stem}.svg")
                    self.assertTrue(svg.findall(".//{http://www.w3.org/2000/svg}text"))
                    with Image.open(dest / f"{stem}.png") as image:
                        self.assertAlmostEqual(image.info["dpi"][0], 600, places=1)
                        self.assertGreater(image.width, 3800)
                        image.verify()


if __name__ == "__main__":
    unittest.main()
