# 0001. Score only on people the model has never seen

**Status:** accepted · **By:** pollux · **Date:** 2026-11-28

## Context
The question this project answers is "does it work on *your* hand?". The project that inspired it
(yishou) was trained and validated on one person, and its author says so: validation splits his own
recordings, so its 97.5% is an upper bound for anyone else. Consecutive frames of one person are near
copies of each other, so any split that shares people between training and testing scores memory.

## Decision
Use HaGRIDv2's own split, made by `user_id`: 51,156 people for training, 4,142 for validation (model
choice), 4,099 for the final test (opened once, decision 0005). No person appears in two splits
(checked: overlap 0). Synthetic 7s and 9s are edited from hands of the *same split's* people, so they
inherit the separation. Every interval is a bootstrap over **people**, not hands.

## Why
- About 38 hands per person in the test set: hands of one person share a hand, a camera and a habit
  of posing, so resampling hands would make intervals several times too narrow.
- The val/test people come from the same collection campaign as training, so this measures
  generalisation to new people, not to new cameras or cultures (see the limits in the README).

## Consequences
Lower numbers than a random split would give, but the ones a stranger opening the demo should expect.
