"""Fusion rules and the optional action spotter's quiet failure."""
import importlib.util
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from touchline.events.fusion import fuse
from touchline.events.spotting import ActionSpotter
from touchline.schema import make_event


def ev(kind, t, confidence, *sources, team=None, player=None, **evidence):
    return make_event(kind, int(t * 25), t, team=team, player_id=player, confidence=confidence,
                      evidence=evidence, sources=sources)


class Fusion(unittest.TestCase):
    def test_independent_sources_raise_confidence(self):
        [merged] = fuse([ev("whistle", 10.5, 0.6, "audio_whistle", frequencyHz=3000),
                         ev("foul_suggestion", 10.0, 0.5, "foul_heuristics", signals=["contact"])], 3)
        self.assertEqual((merged["type"], merged["t_video"], merged["status"]), ("foul_suggestion", 10.0, "candidate"))
        self.assertAlmostEqual(merged["confidence"], 0.8)
        self.assertEqual(set(merged["sources"]), {"audio_whistle", "foul_heuristics"})
        self.assertEqual(merged["evidence"]["frequencyHz"], 3000)
        self.assertEqual(merged["evidence"]["signals"], ["contact"])
        self.assertEqual(len(merged["evidence"]["fusedFrom"]), 2)

    def test_shared_source_does_not_stack(self):
        [merged] = fuse([ev("whistle", 10.5, 0.9, "audio_whistle"),
                         ev("foul_suggestion", 10.0, 0.6, "foul_heuristics", "audio_whistle")], 3)
        self.assertEqual(merged["confidence"], 0.9)
        [twice] = fuse([ev("var_check", 1, 0.6, "broadcast_graphics"), ev("var_check", 2, 0.7, "broadcast_graphics")])
        self.assertEqual(twice["confidence"], 0.7)

    def test_cap_and_window(self):
        [merged] = fuse([ev("goal", 1, 0.98, "action_model"), ev("goal", 2, 0.98, "broadcast_graphics")])
        self.assertEqual(merged["confidence"], 0.99)
        self.assertEqual(len(fuse([ev("whistle", 1, 0.5, "audio_whistle"), ev("foul_suggestion", 20, 0.5, "x")], 5)), 2)

    def test_different_teams_players_and_colours_are_not_merged(self):
        cases = [
            [ev("goal", 1, 0.8, "a", team="team-a"), ev("goal", 2, 0.8, "b", team="team-b")],
            [ev("possible_offside", 1, 0.8, "a", team="team-a", player="7"),
             ev("possible_offside", 1, 0.8, "a", team="team-a", player="9")],
            [ev("card", 1, 0.8, "a", colour="yellow"), ev("card", 2, 0.3, "b", colour="red")],
            [ev("goal", 1, 0.8, "a"), ev("corner", 1, 0.8, "b")],
        ]
        for events in cases:
            self.assertEqual(len(fuse(events)), 2)
        # a team-less event cannot bridge two teams
        merged = fuse([ev("goal", 1, 0.8, "a", team="team-a"), ev("goal", 2, 0.5, "c"),
                       ev("goal", 3, 0.8, "b", team="team-b")])
        self.assertEqual(sorted(e["team"] for e in merged), ["team-a", "team-b"])

    def test_late_scoreboard_matches_model_spotting(self):
        board = {"direction": "increase", "lookbackS": 60.0}
        merged = fuse([ev("goal", 100, 0.6, "action_model"),
                       ev("score_change", 130, 0.9, "broadcast_graphics", team="team-a", **board),
                       ev("goal", 130, 0.85, "broadcast_graphics", team="team-a", **board)])
        [goal] = merged
        self.assertEqual((goal["type"], goal["t_video"], goal["team"]), ("goal", 100, "team-a"))
        self.assertAlmostEqual(goal["confidence"], 1 - 0.1 * 0.4)
        # two goals reported by graphics 40 s apart stay two goals
        self.assertEqual(len(fuse([ev("goal", 100, 0.8, "broadcast_graphics", **board),
                                   ev("goal", 140, 0.8, "broadcast_graphics", **board)])), 2)

    def test_card_banner_and_raised_card(self):
        [card] = fuse([ev("card", 25, 0.7, "broadcast_graphics", team="team-a", colour="yellow", jerseyNumber=5,
                          lookbackS=30.0),
                       ev("card", 10, 0.3, "raised_card_vision", colour="yellow")])
        self.assertAlmostEqual(card["confidence"], 0.79)
        self.assertEqual((card["team"], card["evidence"]["jerseyNumber"], card["t_video"]), ("team-a", 5, 10))

    def test_reviewed_events_pass_through(self):
        confirmed = ev("goal", 1, 0.8, "a")
        confirmed["status"] = "confirmed"
        result = fuse([confirmed, ev("goal", 1, 0.8, "b")])
        self.assertEqual(sorted(e["status"] for e in result), ["candidate", "confirmed"])


class FakeSession:
    def __init__(self, output, shape=("frames", 3, 8, 8)):
        self.output, self.shape, self.clips = output, shape, []

    def get_inputs(self):
        return [types.SimpleNamespace(name="clip", shape=list(self.shape))]

    def get_modelmeta(self):
        return types.SimpleNamespace(custom_metadata_map={"labels": "background,Goal,Corner kick"})

    def run(self, names, feeds):
        self.clips.append(feeds["clip"].shape)
        return [np.array([self.output], dtype=np.float32)]


class Spotting(unittest.TestCase):
    def test_quiet_failure_without_a_usable_model(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix="_tl_events_tmp_") as folder:
            broken = Path(folder) / "broken.onnx"
            broken.write_bytes(b"not an onnx model")
            for path in (None, Path(folder) / "missing.onnx", broken):
                spotter = ActionSpotter(path)
                self.assertFalse(spotter.available)
                self.assertTrue(spotter.reason)
                self.assertEqual(spotter.spot("missing.mp4"), [])
                self.assertEqual(spotter.spot_frames([(0.0, np.zeros((8, 8, 3), np.uint8))], 25), [])

    def test_decoding_with_a_stand_in_session(self):
        session = FakeSession([0.05, 0.9, 0.2])
        spotter = ActionSpotter(None, session=session, config={"clip_fps": 2, "frames": 4})
        self.assertTrue(spotter.available, spotter.reason)
        frames = [(i / 2, np.zeros((20, 30, 3), np.uint8)) for i in range(11)]
        events = spotter.spot_frames(frames, fps=25)
        self.assertEqual(session.clips[0], (4, 3, 8, 8))
        self.assertEqual({e["type"] for e in events}, {"goal"})
        self.assertEqual(events[0]["sources"], ["action_model"])
        self.assertEqual(events[0]["confidence"], 0.9)
        self.assertEqual(events[0]["frame"], round(events[0]["t_video"] * 25))

    def test_wrong_model_shapes_are_reported_not_raised(self):
        self.assertFalse(ActionSpotter(None, session=FakeSession([1], shape=(1, 8))).available)
        spotter = ActionSpotter(None, session=FakeSession([0.5]), config={"frames": 2})
        self.assertEqual(spotter.spot_frames([(0.0, np.zeros((8, 8, 3), np.uint8))], 25), [])
        self.assertIn("inference failed", spotter.reason)
        working = ActionSpotter(None, session=FakeSession([0, 0.9, 0]))
        self.assertEqual(working.spot("does-not-exist.mp4"), [])

    @unittest.skipUnless(importlib.util.find_spec("onnx"), "onnx package not installed")
    def test_real_onnx_model(self):
        import onnx
        from onnx import TensorProto, helper

        # scores = mean over frames of each colour channel
        nodes = [helper.make_node("ReduceMean", ["clip"], ["scores"], axes=[0, 2, 3], keepdims=0)]
        graph = helper.make_graph(nodes, "tiny",
                                  [helper.make_tensor_value_info("clip", TensorProto.FLOAT, ["n", 3, 8, 8])],
                                  [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [3])])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 8
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix="_tl_events_tmp_") as folder:
            path = Path(folder) / "tiny.onnx"
            onnx.save(model, str(path))
            spotter = ActionSpotter(path, labels=["goal", "shot", "corner"],
                                    config={"mean": [0, 0, 0], "std": [1, 1, 1], "frames": 2})
            self.assertTrue(spotter.available, spotter.reason)
            red = np.full((8, 8, 3), (0, 0, 255), np.uint8)
            self.assertEqual([e["type"] for e in spotter.spot_frames([(0.0, red), (0.5, red)], 25)], ["goal"])


if __name__ == "__main__":
    unittest.main()
