import unittest

from index_alfheim_segments import build_index


class AlfheimSegmentIndexTests(unittest.TestCase):
    def test_parses_and_orders_url_encoded_segment_names(self):
        html = b'''<html><a href="./0143_2013-11-07%2021:05:19.395147000.h264">x</a>
        <a href="./0142_2013-11-07%2021:05:16.394941000.h264">y</a></html>'''
        result = build_index(html)
        self.assertEqual(result["summary"]["segmentCount"], 2)
        self.assertEqual(result["summary"]["firstSequence"], 142)
        self.assertEqual(result["summary"]["sequenceOrClockGapCount"], 0)
        self.assertIn("do not establish frame-level", result["scope"])

    def test_reports_missing_sequence_and_clock_discontinuity(self):
        html = b'''<a href="0142_2013-11-07%2021:05:16.394941000.h264">a</a>
        <a href="0144_2013-11-07%2021:05:26.394941000.h264">b</a>'''
        result = build_index(html)
        gap = result["summary"]["sequenceOrClockGaps"][0]
        self.assertFalse(gap["sequenceContinuous"])
        self.assertEqual(gap["startDeltaSeconds"], 10.0)

    def test_rejects_html_without_segments(self):
        with self.assertRaisesRegex(ValueError, "No timestamped"):
            build_index(b"<html>quota exceeded</html>")

    def test_rejects_duplicate_segment_numbers(self):
        html = b'''<a href="0142_2013-11-07%2021:05:16.h264">a</a>
        <a href="0142_2013-11-07%2021:05:19.h264">b</a>'''
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_index(html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
