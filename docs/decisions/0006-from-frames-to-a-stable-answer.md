# 0006. From per-frame probabilities to a stable answer

**Status:** accepted · **By:** pollux · **Date:** 2026-11-28

## Context
A webcam gives 30 frames per second. Between two numbers the hand passes through shapes that belong
to neither, and single frames flicker. Showing the per-frame argmax would make the number jump.

## Decision
`web/stabilizer.js`:
1. an exponential moving average of the class probabilities with a *time* constant of 150 ms, so it
   behaves the same at 15 and at 60 fps;
2. a number is shown only once it has led with a probability of at least 0.6 for 400 ms without
   interruption; otherwise "no number".

The probabilities are temperature-scaled on validation people first, so that 0.6 means about 60%.

## Why
- A time constant rather than a frame count: frame rates vary threefold between a laptop and a phone.
- 400 ms is long enough to skip transitions and short enough to feel immediate.
- A threshold on probabilities only means something if they are calibrated: the expected calibration
  error is measured before and after temperature scaling.

## Consequences
The demo is calm, at the cost of a 0.4 s delay. These constants are design choices, not fitted: there
is no labelled video to fit them on.
