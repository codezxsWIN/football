import csv
import tempfile
import unittest
from pathlib import Path

from validate_alfheim_zxy import validate


def write_rows(path: Path, rows: list[list[str]]) -> None:
    with path.open("w", encoding="ascii", newline="") as output:
        csv.writer(output).writerows(rows)


class AlfheimZxyValidationTests(unittest.TestCase):
    def test_streams_anonymous_positions_and_keeps_out_of_pitch_records_flagged(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "raw.csv"
            write_rows(source, [
                ["2013-11-07 21:05:13.000000", "101", "10", "20", "0", "0", "1", "0", "0"],
                ["2013-11-07 21:05:13.010000", "202", "11", "21", "0", "0", "1", "0", "0"],
                ["2013-11-07 21:05:13.050000", "101", "106", "20", "0", "0", "1", "0", "0"],
            ])
            report = validate(source)

        self.assertEqual(report["validation"]["recordCount"], 3)
        self.assertEqual(report["validation"]["anonymizedSensorCount"], 2)
        self.assertEqual(report["validation"]["timestampRegressionsWithinSensor"], 0)
        self.assertEqual(report["validation"]["outOfPitchPositionRecordCount"], 1)
        self.assertEqual(report["source"]["coordinateOrigin"], "bottom-left")
        self.assertEqual(report["source"]["licenseAndRestrictions"].split(";")[0], "Alfheim dataset: non-commercial research only")

    def test_rejects_bad_width_and_non_finite_measurements(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "raw.csv"
            write_rows(source, [["2013-11-07 21:05:13.000000", "101"]])
            with self.assertRaisesRegex(ValueError, "expected 9 fields"):
                validate(source)
            write_rows(source, [["2013-11-07 21:05:13.000000", "101", "NaN", "20", "0", "0", "1", "0", "0"]])
            with self.assertRaisesRegex(ValueError, "non-finite"):
                validate(source)

    def test_reports_sensor_clock_regression(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "raw.csv"
            write_rows(source, [
                ["2013-11-07 21:05:13.100000", "101", "10", "20", "0", "0", "1", "0", "0"],
                ["2013-11-07 21:05:13.050000", "101", "11", "21", "0", "0", "1", "0", "0"],
            ])
            report = validate(source)
        self.assertEqual(report["validation"]["timestampRegressionsWithinSensor"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
