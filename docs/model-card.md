# Dashboard model card

The Season26 dashboard estimates the probability that the designated home team
wins, conditional on a decisive result. It supports comparing matchups and
reviewing archived picks. Its probabilities are experimental and should be
interpreted with their input assumptions and historical reliability.

The current dashboard recipe is logistic regression with a fitted standard
scaler. Inputs are home-site status, spread, recent giveaway and takeaway
differentials, prior-quarterback efficiency, quarterback versus team
baseline, and starter changes. The checked-in artifact metadata lists 838
training games from the 2023–2025 seasons. The dashboard also serves earlier
spread-only picks in their original CSVs.

Predictions may use projected spreads and assumed starters for weeks far in
advance. Final historical lines and starter IDs lack point-in-time evidence
at the weekly forecast cutoff. The recipe replay therefore represents a
historical model comparison under more complete inputs. The separate archive
monitor grades the actual stored prediction rows and reports timestamp
coverage. See the [evaluation report](model-evaluation.md) for discrimination,
probability scoring and season variation.

Known coverage limits include ties, late injury and starter news, revision
history in upstream snapshots, lack of timestamped closes, and the short
archive of prospective results. The model is unsuitable for wagering advice or
confidence guarantees. Keep the operating recipe until a candidate demonstrates
an improvement at a matching forecast time and over a reserved evaluation window.

## Shadow candidate

Spread-logistic-v1 uses a single posted spread and a frozen uncalibrated
logistic regression fitted to 3,550 decisive games from 2013–2025. The model
forecasts the designated home team's win probability conditional on a decisive
game. Snapshot market lines form the retrospective development evidence.
Live shadow forecasts use the spread recorded with the official pick, and
their availability is validated separately. A missing or projected spread
reduces forecast coverage. See the [shadow protocol](champion-challenger.md)
and [promotion criteria](model-promotion.md).
