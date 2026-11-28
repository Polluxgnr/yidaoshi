# 0003. Read the hand in a canonical frame, mirrored to one side

**Status:** accepted · **By:** pollux · **Date:** 2026-11-28

## Context
A number is a hand *shape*. Where the hand is in the frame, how big it is, how it is rotated and
whether it is a left or a right hand carry no information about the number.

## Decision
Before anything else (`features.canonicalize`, mirrored in `web/features.js`): wrist to the origin,
divide by the palm size (mean wrist-to-knuckle distance), rotate the palm axis to +y, and mirror so
the index knuckle is to the right of the little-finger knuckle. Then add 27 interpretable shape
measurements (straightness, joint angles, a few fingertip distances) to the 42 coordinates.

## Why
- In a 2D image, a left palm and the back of a right hand are mirror images. One flip folds
  left/right *and* palm/back into one case: the model learns one hand instead of four.
- The mean of four knuckle distances is steadier than one bone when the hand is tilted. Checked on
  HaGRID: the palm width/length ratio stays at 0.89 to 0.91 whatever the hand's orientation, while
  any portrait or landscape rescaling makes it depend on the angle. The coordinates are isotropic
  and need no aspect-ratio correction.
- The engineered measurements cost nothing and help the small models; their effect is measured
  (`MLP, coordinates only` against `+ shape features` in the model table).

## Consequences
A unit test checks invariance to translation, scale, rotation and mirroring; a parity test checks
that the JavaScript copy gives the same numbers as Python.
