# 0002. Map HaGRID gestures to numbers by hand shape only

**Status:** accepted · **By:** pollux · **Date:** 2026-11-28

## Context
HaGRIDv2 has 33 gesture classes named for their *meaning* (call, mute, peace...). The classifier sees
21 landmarks of one hand and nothing else: not the face, not the other hand, not the motion.

## Decision
A HaGRID class becomes a number when its hand shape *is* that number's hand shape:

| Number | HaGRID classes |
|---|---|
| 1 | one, mute |
| 2 | peace, peace_inverted, two_up, two_up_inverted |
| 3 | three (Chinese 3), three2 (German 3, a common variant) |
| 4 | four |
| 5 | palm, stop, stop_inverted |
| 6 | call |
| 8 | thumb_index, each hand of thumb_index2 |
| 10 | fist |
| not a number | like, dislike, ok, three3, rock, little_finger, middle_finger, three_gun, grip, grabbing, no_gesture |
| left out | point, hand_heart, hand_heart2, holy, timeout, take_picture, xsign |

## Why
- `mute` (finger on the lips) and `one` are the same hand: labelling one of them "not a number"
  would teach the model a contradiction it cannot resolve from landmarks.
- `three3` is the OK sign under another name. `point` aims the index at the camera: a foreshortened 1
  that would be mislabelled half of the time.
- Two-hand gestures have hands whose shape alone is ambiguous (a "holy" hand is a flat palm).

## Consequences
Clean labels for 8 of the 10 numbers. 7 and 9 have no HaGRID class at all (decision 0004).
The "not a number" class lets the demo say "no number" instead of forcing an answer.
