# 0004. Synthesise 7 and 9 by editing real hands, and measure whether that transfers

**Status:** accepted, with a known weakness · **By:** pollux · **Date:** 2026-11-28

## Context
HaGRID has no class for 7 (thumb, index and middle fingertips pinched) or 9 (index hooked). No
public, freely licensed dataset of these two shapes from many people was found. Recording them
ourselves would give one or two people: the very problem this project sets out to fix.

## Decision
Edit real HaGRID hands (`synth.py`): keep a real fist or a real "one" hand, which already has a
realistic palm, folded fingers and camera angle, and re-pose only the defining fingers with simple
3D finger kinematics: phalanx lengths borrowed from a random real open hand, joint flexion sampled in
anatomical ranges, then a random viewpoint and MediaPipe-sized jitter.

To know whether this can be trusted, the same recipes rebuild 1, 2, 6 and 8 from real fists. A model
trained *without* those numbers' real hands, on edited ones instead, is scored on the real ones of
unseen people (`scripts/run_synth_validation.py`).

The viewpoint range is wide (yaw ±85°, pitch ±45°) and the *same* augmentation is applied to the real
hands of every class, so that "seen side-on" can never become a shortcut for "is a 7 or a 9".

## Why
- Editing keeps real everything that is hard to simulate (palm proportions, how MediaPipe sees a
  fist) and simulates only the one thing missing.
- The leave-one-number-out test turns "the synthetic hands look right" into a measured transfer rate.

## Consequences, and what went wrong
The 13 freely licensed Wikipedia photos (one hand per number) were used during development: they
showed that people show 7 and 9 side-on, which led to the wide viewpoint range. They are therefore a
development set, not a test. Even after that change, their 7 and 9 are read as "not a number". The
photos are 150-pixel thumbnails on which MediaPipe itself errs (on the 9 it labels the hooked index as
the little finger), and the real 7 lies closest to HaGRID's relaxed `no_gesture` hands. Removing
`no_gesture` from "not a number" did not fix it and doubled the relaxed hands read as numbers
(11.5% to 27%), so it was not done. Real 7s and 9s from many people remain the main missing piece.
