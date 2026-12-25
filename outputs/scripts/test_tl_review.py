import json
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from touchline.review import ReviewStore
from touchline.schema import make_event

SCRIPTS = Path(__file__).parent


class ReviewTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=SCRIPTS, prefix="_tl_review_")
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.log = self.out / "reviews.jsonl"
        self.events = [
            make_event("pass", 10, 0.4, team="team-a", player_id="7", confidence=0.6, sources=["ball"],
                       evidence={"m": 4}, t_match="00:00"),
            make_event("shot", 50, 2.0, team="team-b", confidence=0.3),
            make_event("foul", 90, 3.6, confidence=0.2),
        ]
        self.pass_id, self.shot_id, self.foul_id = (e["id"] for e in self.events)

    def test_decisions_persist_and_latest_wins(self):
        ReviewStore(self.log).decide(self.pass_id, "confirm", reviewer="amy")
        ReviewStore(self.log).decide(self.pass_id, "dismiss", reviewer="bo", note="deflection")
        store = ReviewStore(self.log)
        self.assertEqual([r["action"] for r in store.history(self.pass_id)], ["confirm", "dismiss"])
        applied = store.apply(self.events)
        self.assertEqual([e["status"] for e in applied], ["dismissed", "candidate", "candidate"])
        self.assertEqual((applied[0]["review"]["reviewer"], applied[0]["review"]["note"]), ("bo", "deflection"))
        self.assertEqual(self.events[0]["status"], "candidate")
        self.assertNotIn("review", applied[1])

    def test_edits_keep_originals_and_survive_confirm_and_reapply(self):
        store = ReviewStore(self.log)
        store.decide(self.pass_id, "edit", {"team": "team-b", "t_video": 0.52}, "amy")
        store.decide(self.pass_id, "edit", {"type": "cross"}, "amy")
        store.decide(self.pass_id, "confirm", reviewer="bo")
        applied = store.apply(store.apply(self.events))[0]
        self.assertEqual((applied["status"], applied["type"], applied["team"], applied["t_video"]),
                         ("confirmed", "cross", "team-b", 0.52))
        self.assertIsNone(applied["t_match"])
        original = applied["review"]["original"]
        self.assertEqual((original["type"], original["team"], original["t_video"], original["t_match"],
                          original["status"]), ("pass", "team-a", 0.4, "00:00", "candidate"))

    def test_invalid_decisions_are_not_written(self):
        store = ReviewStore(self.log)
        bad = [("x", "approve", None, "amy"), ("x", "confirm", None, " "), ("x", "edit", {}, "amy"),
               ("x", "edit", {"confidence": 1}, "amy"), ("x", "edit", {"team": "red"}, "amy"),
               ("x", "edit", {"frame": -1}, "amy"), ("x", "edit", {"t_video": float("nan")}, "amy"),
               ("x", "dismiss", {"type": "pass"}, "amy")]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(ValueError):
                store.decide(*args)
        self.assertFalse(self.log.exists())

    def test_partial_last_line_is_ignored_and_not_extended(self):
        store = ReviewStore(self.log)
        store.decide(self.pass_id, "confirm", reviewer="amy")
        with self.log.open("ab") as handle:
            handle.write(b'{"event_id": "' + self.shot_id.encode() + b'", "action": "dism')
        before = self.log.read_bytes()
        self.assertEqual(store.history(self.shot_id), [])
        store.decide(self.foul_id, "dismiss", reviewer="amy")
        self.assertTrue(self.log.read_bytes().startswith(before))  # history is never rewritten
        self.assertEqual([e["status"] for e in ReviewStore(self.log).apply(self.events)],
                         ["confirmed", "candidate", "dismissed"])

    def test_concurrent_appends_from_threads_and_processes(self):
        store = ReviewStore(self.log)
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda i: store.decide("t", "confirm", reviewer=f"r{i}"), range(80)))
        code = ("import sys; from touchline.review import ReviewStore\n"
                "for i in range(40): ReviewStore(sys.argv[1]).decide('p', 'confirm', reviewer='w')")
        workers = [subprocess.Popen([sys.executable, "-c", code, str(self.log)], cwd=SCRIPTS) for _ in range(4)]
        self.assertEqual([w.wait(timeout=120) for w in workers], [0] * 4)
        self.assertEqual((len(store.history("t")), len(store.history("p"))), (80, 160))
        self.assertEqual(len(self.log.read_bytes().splitlines()), 240)

    def test_dataset_export(self):
        store = ReviewStore(self.log)
        store.decide(self.pass_id, "edit", {"player_id": "9"}, "amy")
        store.decide(self.shot_id, "dismiss", reviewer="bo")
        target = self.out / "labels.jsonl"
        # Passing already-reviewed events must still export the detector's original values.
        summary = store.export_dataset(store.apply(self.events), target)
        rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["label"] for r in rows], ["confirmed", "dismissed"])
        self.assertEqual(summary["unreviewed_skipped"], 1)
        first = rows[0]
        self.assertEqual(first["detector"], {
            "type": "pass", "team": "team-a", "player_id": "7", "frame": 10, "t_video": 0.4,
            "confidence": 0.6, "sources": ["ball"], "evidence": {"m": 4}})
        self.assertEqual((first["corrected"], first["final"]["player_id"], first["reviewer"]),
                         ({"player_id": "9"}, "9", "amy"))
        self.assertTrue(first["reviewed_at"] and first["detected_at"])
        self.assertIsNone(rows[1]["final"])

        store.export_dataset(self.events, target, include_unreviewed=True)
        rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["label"] for r in rows], ["confirmed", "dismissed", "unreviewed"])


if __name__ == "__main__":
    unittest.main()
