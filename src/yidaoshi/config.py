"""Single source of truth: classes, label mapping, paths, constants."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw" / "hagrid" / "ann" / "annotations"
PROCESSED = DATA / "processed"
RUNS = ROOT / "experiments" / "runs"
RESULTS = ROOT / "docs" / "results"
WEB = ROOT / "web"

# Output classes. 0 = "not a number": any other hand shape, so the demo can say "no number"
# instead of forcing one of ten answers on a relaxed or unrelated hand.
CLASSES = ["none", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
N_CLASSES = len(CLASSES)

# HaGRIDv2 one-hand gesture -> Chinese number (0 = not a number). Decided from the hand shape
# only, because the classifier sees nothing but the 21 landmarks (decision 0002):
#   "mute" is an index finger raised in front of the lips: the hand shape of 1.
#   "three" is index + middle + ring (the Chinese 3); "three2" is thumb + index + middle (the
#   German 3, a common variant). "three3" is the OK sign with a different name: not a number.
#   "thumb_index2" is two L-shaped hands: each hand is an 8.
HAGRID_TO_NUMBER = {
    "one": 1, "mute": 1,
    "peace": 2, "peace_inverted": 2, "two_up": 2, "two_up_inverted": 2,
    "three": 3, "three2": 3,
    "four": 4,
    "palm": 5, "stop": 5, "stop_inverted": 5,
    "call": 6,
    "thumb_index": 8, "thumb_index2": 8,
    "fist": 10,
    "like": 0, "dislike": 0, "ok": 0, "three3": 0, "rock": 0, "little_finger": 0,
    "middle_finger": 0, "three_gun": 0, "grip": 0, "grabbing": 0, "no_gesture": 0,
}  # fmt: skip

# Left out on purpose: "point" (index aimed at the camera, which can be a foreshortened 1), and
# the two-hand interaction gestures whose single-hand shape is ill-defined.
EXCLUDED = {"point", "hand_heart", "hand_heart2", "holy", "timeout", "take_picture", "xsign"}

# The two numbers HaGRID does not contain; they are synthesised (see synth.py, decision 0004).
SYNTHETIC_NUMBERS = (7, 9)

# MediaPipe hand landmark indices
WRIST = 0
THUMB = (1, 2, 3, 4)
INDEX = (5, 6, 7, 8)
MIDDLE = (9, 10, 11, 12)
RING = (13, 14, 15, 16)
PINKY = (17, 18, 19, 20)
FINGERS = {"thumb": THUMB, "index": INDEX, "middle": MIDDLE, "ring": RING, "pinky": PINKY}

SEED = 0
