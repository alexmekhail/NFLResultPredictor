# 2027 model promotion and rollback

The 2026 production recipe remains the champion. A maintainer must explicitly
approve any change of official model. The shadow workflow publishes experimental
records and has no promotion step.

## Evidence required

Use one frozen candidate version and a predeclared shared cutoff. Classify any
configuration selected after results were examined as exploratory and start a
fresh confirmatory window.

- Require at least 50 matched decisive games across four or more NFL weeks and
  at least 90% matched coverage of decisive, posted-spread games in weeks where
  the official revision was observable within the declared window. Include
  eligible missed captures in the denominator. Review coverage by forecast
  horizon and week before drawing conclusions.
- Use paired log loss as the primary endpoint. Require a mean improvement of
  at least 0.005 over the champion and a week-clustered 95% interval whose upper
  bound for challenger minus champion is below zero. Small numbers of weekly
  clusters make that interval unstable. Require replication in additional weeks
  when the interval is sensitive to leaving out any single week.
- Require Brier score to improve or stay within 0.002 of the champion. Inspect
  calibration curves and bin counts, weekly and seasonal stability, and
  performance against the spread favorite on the same sample. Use paired
  moneyline comparisons where two-sided odds are timestamped at the same cutoff.
  Retrospective odds inform development only.
- Demonstrate reliable input availability, repeatable model loading, passing
  archive-isolation and rollback tests, and operational recovery before approval.

If the available 2026 sample cannot satisfy the evidence gate, retain the champion
and continue recording a frozen challenger prospectively. A completed 2027 or
later season can support a reserved chronological assessment if it was withheld
from selection. If timing or market comparability cannot be established, report
the missing evidence and defer a decision that depends on it.

## Release and rollback

1. Submit a separate release PR containing the approval, evidence report,
   frozen artifact checksum, feature definition, dependency versions, and
   documented operating procedure. Identify the rollback commit and previous
   artifact before release.
2. Run the weekly updater and the candidate against disposable input and output
   paths. Compare schemas, probabilities, cutoff behavior, fallback on failure,
   and 2026 archive contents. Confirm that explicit historical season requests
   still read their original files.
3. After approval, update the 2027 publisher in a separately authorized release.
   Verify the hosting deployment, API, Model Lab labels and the first successful
   pregame write. Preserve published forecasts and their model versions.
4. To roll back, restore the previous approved code and artifact for future
   eligible weeks. Leave earlier published predictions in place. Verify
   checksums and dashboard grading for both seasons and record the rollback
   time and reason.
