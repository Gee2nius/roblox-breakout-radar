# Breakout Radar

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout". The program reads one snapshot of game records from
`/input/<id>.in` and writes a ranked list of at most 10 eligible game ids
(under 25,000 total visits) to `/output/<id>.out`: the games it expects to
pass 100,000 visits within the 30 days after the snapshot, likeliest first.

## How it works

The kit's 12 practice snapshots carry every game's visits after the 30 days,
so the forecaster is trained and validated on them directly.

- **Features** per game from the 14 daily counts: log-linear growth slopes
  over several windows, trend fit quality, recent level, spike share,
  favorites-per-visit and session length (the staying-power signals), age,
  distance to the 100,000 target, exponential-growth projections of the
  30-day sum under several growth durations, within-snapshot percentiles,
  and the snapshot's platform drift (median growth of established games).
- **Model**: an ensemble of a ridge regression and gradient-boosted trees,
  both predicting log 30-day visit gain. A game's breakout probability is
  the normal CDF of its predicted gain against the gain it needs to reach
  100,000, with the residual scale measured out-of-fold.
- **Validation**: leave-one-snapshot-out. The shipped configuration scores
  61 of 69 practice points under the hidden-test bar structure
  (0.2/0.4/0.6 bars, 5 points for an empty list on a nothing-broke-out
  week), against 36 for a top-10-by-probability list with the same model.
- **List length** is chosen by exact expected-points maximisation: for each
  candidate length, the breakout distribution of the picks and of the rest
  of the field (Poisson-binomial) gives the expected score under every bar.
  A drift gate returns an empty list on weeks whose platform drift matches
  the nothing-broke-out weeks (practice drifts 0.84–0.87 vs 0.92+ for
  breakout weeks).

The program is deterministic (no randomness at inference), uses only the
Python standard library, and runs in well under the 2-second case cap.

## Layout

- `main.py` — the entrypoint; model weights are embedded as JSON.
- `LICENSE` — MIT.
