# 0005. Choose the model on validation people; open the test set once

**Status:** accepted · **By:** pollux · **Date:** 2026-11-28

## Context
Five candidates (a finger-counting rule, logistic regression, boosted trees, two MLPs) and several
settings. Every look at the test set while choosing makes its score more optimistic.

## Decision
All choices are made on the validation people (`scripts/run_models.py`). The model chosen there is
evaluated once on the test people (`scripts/evaluate_test.py`) and that number is reported as is.
For the browser, among the models within the validation noise of the best, take the smallest.

## Why
A model that runs 30 times per second in a web page, possibly on a phone, must be small. A two-layer
MLP of a few thousand weights is a 30-line forward pass in plain JavaScript, with no ML library to
download.

## Consequences
The README reports validation numbers for the comparison and a single test number for the shipped model.
