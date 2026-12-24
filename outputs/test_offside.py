#!/usr/bin/env python3
"""Test offside module."""
import sys
sys.path.insert(0, '.')

import numpy as np
from events.offside import detect_offside, _in_opponents_half

# Test 1: Basic offside detection
print("=== Test 1: Basic offside detection ===")
positions_by_frame = {}
test_frame = 10
positions_by_frame[test_frame] = {}
positions_by_frame[test_frame]['GK'] = (5.0, 34.0)
positions_by_frame[test_frame]['D1'] = (15.0, 30.0)
positions_by_frame[test_frame]['D2'] = (40.0, 25.0)
positions_by_frame[test_frame]['A0'] = (55.0, 20.0)  # offside: x=55 > 40 (D2), in opponents' half (55 > 52.5)
positions_by_frame[test_frame]['A1'] = (35.0, 22.0)   # onside: x=35 < 52.5 (not in opponents' half)
positions_by_frame[test_frame]['A2'] = (60.0, 18.0)   # offside: x=60 > 40 (D2), in opponents' half (60 > 52.5)

ball_position = (50.0, 34.0)
attacker_tids = ['A0', 'A1', 'A2']
defender_tids = ['GK', 'D1', 'D2']

candidates = detect_offside(
    pass_frame=test_frame,
    ball_position_frame=ball_position,
    attacker_track_ids=attacker_tids,
    defender_track_ids=defender_tids,
    positions_by_frame=positions_by_frame,
    frame=test_frame,
    fps=25.0,
)

print(f"Frame {test_frame}: detected {len(candidates)} possible offside candidates")
for c in candidates:
    in_half = _in_opponents_half(c.attacker_position[0])
    print(f"  Candidate: attacker={c.attacker_track_id}, level={c.level}, conf={c.confidence:.3f}, attacker_x={c.attacker_position[0]:.2f}, in_opponents_half={in_half}")

# Expect A0 and A2 as offside candidates
a0_candidates = [c for c in candidates if c.attacker_track_id == 'A0']
a2_candidates = [c for c in candidates if c.attacker_track_id == 'A2']
print(f"A0 offside candidates: {len(a0_candidates)} (expected 1)")
print(f"A2 offside candidates: {len(a2_candidates)} (expected 1)")

test1_pass = len(a0_candidates) >= 1 and len(a2_candidates) >= 1
print(f"Test 1: {'PASS' if test1_pass else 'FAIL'}")

# Test 2: Own-half exception
print("=== Test 2: Own-half exception ===")
positions_by_frame2 = {}
positions_by_frame2[test_frame] = {}
positions_by_frame2[test_frame]['GK'] = (5.0, 34.0)
positions_by_frame2[test_frame]['D1'] = (15.0, 30.0)
positions_by_frame2[test_frame]['D2'] = (40.0, 25.0)
positions_by_frame2[test_frame]['A0'] = (35.0, 20.0)  # own half: x=35 < 52.5
positions_by_frame2[test_frame]['A1'] = (38.0, 22.0)   # own half: x=38 < 52.5

candidates2 = detect_offside(
    pass_frame=test_frame,
    ball_position_frame=ball_position,
    attacker_track_ids=['A0', 'A1'],
    defender_track_ids=['GK', 'D1', 'D2'],
    positions_by_frame=positions_by_frame2,
    frame=test_frame,
    fps=25.0,
)

in_own_half_a0 = not _in_opponents_half(35.0)
in_own_half_a1 = not _in_opponents_half(38.0)
print(f"A0 in opponents' half: {not in_own_half_a0} (should be False)")
print(f"A1 in opponents' half: {not in_own_half_a1} (should be False)")
print(f"Frame {test_frame}: detected {len(candidates2)} possible offside candidates")

test2_pass = len(candidates2) == 0  # No candidates when attackers in own half
print(f"Test 2: {'PASS' if test2_pass else 'FAIL'}")

# Overall
overall_pass = test1_pass and test2_pass
print(f"\nOverall: {'ALL PASSED' if overall_pass else 'SOME FAILED'}")
sys.exit(0 if overall_pass else 1)