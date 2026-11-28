<div align="center">

# 一到十 · yidaoshi

**Count from one to ten on one hand, the Chinese way, and let a webcam read it. On anyone's hand.**

[![Live demo](https://img.shields.io/badge/live_demo-try_it_in_your_browser-d94f2b)](https://polluxgnr.github.io/yidaoshi/)
[![ci](https://github.com/Polluxgnr/yidaoshi/actions/workflows/ci.yml/badge.svg)](https://github.com/Polluxgnr/yidaoshi/actions/workflows/ci.yml)
![model](https://img.shields.io/badge/model-9%2C323_weights-2a78d6)
![licence](https://img.shields.io/badge/licence-MIT-lightgrey)

![The ten hand shapes, drawn from real hands of the dataset](docs/figures/gestures.png)

**98.0% on 4,099 people the model never saw** · trained on 51,156 people (HaGRIDv2) ·
0.07 ms per hand in the browser · no image leaves your device

![Hands of ten test people counting from 1 to 10](docs/media/demo.gif)

*Replay of hands of ten different test-set people, interpolated between numbers, through the shipped
model and the on-screen stabiliser. Not a webcam recording: for that, open the [live demo](https://polluxgnr.github.io/yidaoshi/).*

</div>

---

## 1. The problem

In China one hand counts to ten: 6 to 10 each have their own hand shape. The French "2" (thumb and
index) is the Chinese 8, so a model cannot just count raised fingers. It has to learn a convention.

A recent open-source project, [yishou](https://github.com/sparkup/yishou), does this with a webcam
and a small classifier on MediaPipe hand landmarks. Its author is upfront about its limit: it was
trained on **one person's hand**, so its 97.5% validation score is an upper bound for anyone else.

**This project asks the next question: can it work on *your* hand?** Everything here is trained on
tens of thousands of people and scored only on people the model has never seen.

| Approach | Accuracy on unseen people |
|---|---|
| Count the raised fingers (a Western hand) | 29% |
| yidaoshi, shipped model | **98.0%** [97.8, 98.2] |

## 2. The data

[HaGRIDv2](https://github.com/hukenovs/hagrid) (CC BY-SA 4.0 variant): about a million images of
hand gestures from **65,977 people**, each hand annotated with the 21 MediaPipe landmarks this
project needs. The 1.5 TB of images are never downloaded, only the 720 MB of landmark annotations.

HaGRID labels gestures by *meaning* (call, mute, peace...). They map to numbers by *hand shape*
([decision 0002](docs/decisions/0002-labels-from-hand-shape-only.md)): `mute` is a raised index, so
it is a 1; `call` is a 6; `fist` is a 10. Eleven other gestures (thumbs up, OK, rock, relaxed
hands...) become **"not a number"**, so the demo can say "no number" instead of forcing an answer.

| Split | Hands | People | Use |
|---|---|---|---|
| train | 767,844 | 51,156 | fitting (a class-balanced sample of 244k hands) |
| val | 95,938 | 4,142 | choosing the model and calibrating it |
| test | 157,146 | 4,099 | opened once, for the numbers in section 5 |

**Two numbers are missing: HaGRID has no 7 and no 9**, and no freely licensed multi-person dataset of
them exists. They are synthesised (section 4).

## 3. How it is scored

- **Only on people never seen in training** ([decision 0001](docs/decisions/0001-score-on-people-never-seen.md)).
  HaGRID's split is by person, and the overlap is checked (0). The synthetic 7s and 9s of each split
  are edited from that split's own people.
- **Intervals resample people, not hands.** A person contributes about 38 hands that share a hand
  and a camera; resampling hands would make the intervals far too narrow.
- **The test set is opened once**, on the model chosen on validation people
  ([decision 0005](docs/decisions/0005-choose-on-validation-test-once.md)).
- Scores are given on all classes and on **real hands only**, because the synthetic 7s and 9s are only
  as good as the generator that made them.

## 4. What I built

```
webcam ─► MediaPipe hand landmarker ─► 21 points ─► canonical frame ─► MLP ─────────► stabiliser ─► number
          (in the browser, WASM)                    (position, size,    9,323 weights   150 ms smoothing,
                                                     rotation and side   2 GELU layers   0.4 s hold
                                                     removed)
```

**A canonical hand.** A number is a *shape*, so position, size, rotation and side are removed before
anything else ([decision 0003](docs/decisions/0003-canonical-hand-frame.md)). One mirror flip folds
left and right hands *and* palm and back views together: in 2D, a left palm is the mirror image of a
right hand's back. Checked on the data: HaGRID coordinates are isotropic (the palm width/length ratio
stays at 0.89-0.91 whatever the hand's direction), so no aspect-ratio correction is needed.

**Synthesising 7 and 9 by editing real hands** ([decision 0004](docs/decisions/0004-synthesise-7-and-9-by-editing-real-hands.md)).
Take a real fist or a real raised index, whose palm, folded fingers and camera angle are already
realistic, and re-pose only the fingers that define the number with 3D finger kinematics: phalanx
lengths borrowed from a random real open hand, joint flexion in anatomical ranges (9: middle joint bent
70-110°; 7: three fingertips pulled together), then a random viewpoint and MediaPipe-sized jitter.

![Real and synthesised hands](docs/figures/synth_examples.png)

**Does editing transfer?** The same recipes rebuild 1, 2, 6 and 8 from fists. Trained *without* the
real hands of that number, on edited ones instead, how many real ones does the model recognise?

![Transfer from edited to real hands](docs/figures/synth_validation.png)

Edited hands teach distinctive shapes well (6: 94%, 8: 89%) and shapes with close neighbours poorly
(1 is read as 8, 2 as 3). That is the realistic expectation for 7 and 9: useful, not as good as real
data.

**Five models, chosen on validation people** ([decision 0005](docs/decisions/0005-choose-on-validation-test-once.md)):

![Model comparison](docs/figures/models.png)

| Model | Validation accuracy | Size |
|---|---|---|
| finger-count rule | 29.2% | no parameters |
| logistic regression | 96.7% [96.2, 97.2] | 770 weights |
| boosted trees | 98.0% [97.6, 98.4] | 400 rounds × 11 trees |
| **MLP on the 42 coordinates (shipped)** | **98.0%** [97.7, 98.3] | **9,323 weights** |
| MLP + 27 hand-made shape features | 98.0% [97.7, 98.3] | 11,915 weights |

Three models tie within noise, so the smallest ships: a 30-line forward pass in plain JavaScript, with
no ML library to download. The hand-made features (finger straightness, joint angles, fingertip
distances) do not help the network at all: it learns them from the coordinates.

**Calibrated, then stabilised** ([decision 0006](docs/decisions/0006-from-frames-to-a-stable-answer.md)).
Temperature scaling on validation people (T = 0.65: label smoothing had made the model
*under*-confident) brings the expected calibration error from 0.060 to 0.003, so "60% sure" means
60%. The page then smooths the probabilities with a 150 ms time constant and shows a number only once
it has led for 400 ms, so in-between shapes never flash on screen.

**In the browser.** [`web/`](web/) is a static page: MediaPipe's hand landmarker (WASM, from a CDN),
the canonical frame and the MLP in plain JavaScript, and a "count to ten" game. Two tests run the
JavaScript in Node and check it gives the same features, probabilities and stabiliser decisions as
the Python code, to within 1e-4.

![The demo page](docs/media/web_page.jpg)

## 5. Results (test people, opened once)

| | All classes | Real hands only |
|---|---|---|
| Accuracy | **98.0%** [97.8, 98.2] | **97.8%** [97.6, 98.0] |
| Macro-F1 | 98.0% [97.8, 98.1] | 97.8% [97.6, 98.0] |
| Hands | 177,976 | 157,146 |

![Confusion matrix](docs/figures/confusion.png)

**Does it work equally for everyone?** HaGRID's automatic annotations of gender, ethnicity and age
allow a first check. They are model-made, so treat them as approximate.

![Accuracy by group, direction and distance](docs/figures/slices.png)

- Same accuracy for women and men (97.8%) and across the four ethnicity groups (97.6-98.0%).
- Lower for people over 55 (95.9% [94.3, 97.5], 237 people).
- The real weak spots are **geometric**: hands pointing sideways or down (93.8-96.4%, against 98.9%
  upright) and small hands in the image, that is, far from the camera (95.7%).

**The real 7 and 9.** The only freely licensed photos of real 7s and 9s found are Wikipedia images,
one hand per number (by Ningling, Yejianfei and Giovanni Giuseppe Nicosia; CC BY-SA). They were used
while building the generator, so they are a development set, and the result is reported rather than
hidden:

| Mainland-convention photo | 1 | 2 | 3 | 4 | 5 | 6 | **7** | 8 | **9** | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| read correctly | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | **✗** | ✓ | **✗** | ✓ |

Their 7 and 9 are read as "no number". The photos are 150-pixel thumbnails on which MediaPipe itself
errs (on the 9 it labels the hooked index as the little finger), but the result is consistent with
the transfer experiment: **7 and 9 are this model's weakest numbers**, and real examples of them from
many people are the main thing missing.

## 6. What I learned

| Finding | Evidence |
|---|---|
| The task is a convention, not counting | finger-count rule: 29%; it cannot express 6 to 9 |
| Data from many people is what generalises | 98.0% on 4,099 unseen people |
| Hand-made features add nothing to a small network | MLP 98.00% vs 98.02% with features, within noise |
| Once the representation is right, the model barely matters | boosted trees, MLP and MLP + features all at 98.0% |
| Synthetic data transfers unevenly | edited-only recall: 6 94%, 8 89%, 2 64%, 1 62% (real: 98-99%) |
| "Realistic" and "useful" are different questions | a linear classifier tells edited from real hands apart at AUC ≥ 0.995, yet edited hands still teach 62-94% recall |
| Calibration was off in the unusual direction | under-confident (T = 0.65) because of label smoothing; ECE 0.060 → 0.003 |
| Geometry hurts more than demographics | 93.8% for downward hands vs 97.6-98.0% across ethnicity groups |

**Choices and when to revisit them.** The canonical frame with mirroring (revisit only if a number
depended on the hand's side: none does). A balanced 244k-hand training sample. Viewpoint augmentation
of ±85° yaw and ±45° pitch on every class (revisit with real 7 and 9 data). The 0.6 / 400 ms
stabiliser: design choices, not fitted, as there is no labelled video to fit them on.

**Tried and left out.** Removing HaGRID's relaxed `no_gesture` hands from "not a number" to make room
for 7: it did not help the real 7 and raised the relaxed hands read as numbers from 11.5% to 27%.
Narrower viewpoint augmentation (±25-30°): fine on HaGRID, but people show 7 and 9 side-on.

**Where I was wrong.** My first synthetic 7s and 9s were front views; the first real photos were
profiles. My first real-vs-synthetic test compared augmented synthetic hands with raw real ones,
which made the gap look larger than it is; the fair version augments both the same way.

## 7. What is left

| Item | Why |
|---|---|
| Real 7s and 9s from many people | the weakest numbers. An opt-in "donate this hand shape" button in the demo, storing landmarks only, would collect them |
| Regional variants (South China 7 and 8, the crossed-fingers 10) | currently read as other numbers or "no number" |
| Hands pointing down, or far from the camera | the measured weak spots: targeted augmentation, a closer crop |
| A real-webcam benchmark | the stabiliser constants are reasoned, not fitted |

## 8. Run it

```bash
git clone https://github.com/Polluxgnr/yidaoshi && cd yidaoshi
pip install -e ".[dev,live]"
pytest                                    # canonical frame, stabiliser, Python/JS parity
python -m yidaoshi live                   # webcam demo in a desktop window (uses web/model.json)
python -m yidaoshi predict photo.jpg      # read the number in one photo
```

The demo is a static page: `python -m http.server -d web`, then open http://localhost:8000.

Rebuild everything from the data (CPU only, about 30 minutes on a laptop):

```bash
# download HaGRIDv2's annotations_with_landmarks/annotations.zip (720 MB, linked in the HaGRID README)
# and unzip it into data/raw/hagrid/ann/
python -m yidaoshi build-data             # 1.02 M hands -> data/processed/*.parquet
python scripts/run_models.py              # five models on validation people
python scripts/run_synth_validation.py    # does editing transfer to real hands?
python scripts/run_discriminability.py    # can edited hands be told apart from real ones?
python scripts/fetch_wiki_photos.py       # the Wikipedia photos, with their licences
python scripts/evaluate_test.py experiments/runs/models/MLP_coordinates_only.pkl
python scripts/make_figures.py && python scripts/render_demo_gif.py
```

```
src/yidaoshi/   config, data, features (canonical frame), synth (editing 7 and 9), datasets,
                models, metrics (bootstrap by person), stabilizer, export, landmarker, CLI
scripts/        one script per study above
web/            the browser demo; features.js and model.js mirror the Python
docs/           decisions/ (why each choice was made), results/ (every number, as JSON), figures/, media/
tests/          invariances of the canonical frame, stabiliser behaviour, Python/JS parity
```

## Credits and licences

Code: MIT. Landmark annotations: [HaGRIDv2](https://github.com/hukenovs/hagrid) by Kapitanov,
Kvanchiani, Nagaev et al. (a variant of CC BY-SA 4.0), not redistributed. Hand landmarks:
[MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) (Apache 2.0).
Wikipedia photos: CC BY-SA 2.5, 3.0 and 4.0 by their authors (listed by `scripts/fetch_wiki_photos.py`),
not redistributed. Inspired by [yishou](https://github.com/sparkup/yishou) (MIT); no code reused.
