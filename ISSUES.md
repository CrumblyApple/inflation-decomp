# Issues log

Findings from a review of the pipeline on 2027-01-01, and what was done about each.
"Fixed" means fixed and tested on simulated data. Nothing here has been checked on
real ABS data yet (see issue 7). The method has been run on real US data (see issue 9).

| # | Issue | Status |
| --- | --- | --- |
| 1 | Build step loads the metadata file instead of the data | Fixed |
| 2 | Series matching can pick the wrong series | Fixed, confirm on real metadata |
| 3 | Surprises are measured on two different scales | Fixed |
| 4 | COVID quarters still affect later fits as lags | Fixed |
| 5 | README says the repo reproduces the RBA estimate | README corrected |
| 6 | README overstates "real-time" | README corrected |
| 7 | Pipeline never run on real ABS data | Open, ABS site unavailable |
| 8 | Smaller gaps | Open |
| 9 | Method only loosely matches the published US split | Open, validation run added |

## Fixed

### 1. Build step loads the metadata file

**Problem.** `fetch.latest("hfce")` searched for `hfce_*.parquet`, which also matches
`hfce_meta_<date>.parquet`. The metadata file sorts last, so `infl build` always crashed
after a fetch. No test covered this step.

**Fix.** The search now requires a digit after the name (`src/infl/fetch.py`).

**Test.** `tests/test_pipeline.py` runs build, decompose, benchmark and chart from raw
files named the way `infl fetch` names them, with two vintages present.

### 2. Series matching can pick the wrong series

**Problem.** The pattern also accepted "Chain volume measures - Percentage changes", and
when two series matched, the first was used silently. "Net expenditure overseas" was treated
as a category, although it can be negative and so has no log change.

**Fix.** Only level series match, net expenditure overseas is skipped, and the build stops
with an error if nothing matches or a category has two candidates (`src/infl/build.py`).

**Consequence.** Total inflation here covers the listed categories only, so it can differ
slightly from the published household consumption deflator.

### 3. Surprises are measured on two different scales

**Problem.** Ordinary quarters were part of the fit that judged them, which shrinks their
residuals. Excluded COVID quarters were not, so they received firm labels too easily.

**Fix.** Each quarter is now forecast from a model fitted on the 48 quarters before it. The
surprise is the forecast error divided by its standard error (`src/infl/var.py`).

**Result.** Simulated noise with identical shocks in every quarter (150 series). The spread
should be close to 1, and the ambiguous share close to 43.9%.

| | Spread before | Spread after | Ambiguous before | Ambiguous after |
| --- | --- | --- | --- | --- |
| Ordinary quarters | 0.90 | 1.03 | 47.2% | 43.3% |
| COVID quarters | 1.19 | 1.05 | 37.7% | 40.8% |

**Consequence.** Results start one quarter later. The `sd_p` and `sd_q` output columns now
hold forecast standard errors.

### 4. COVID quarters still affect later fits

**Problem.** Excluded quarters were dropped as outcomes but stayed in the fit as lags of the
following four quarters.

**Fix.** A quarter is left out of the fit if it, or any of its lags, is excluded.

**Consequence.** Windows that span COVID fit on 37 quarters instead of 41. Forecasts for 2022
still use COVID quarters as inputs, which their standard errors allow for.

### 5 and 6. README claims

**Problem.** The README said the repo reproduces the RBA's June 2023 estimate and uses
real-time information. The RBA used CPI prices, log levels with time trends, and lags chosen
by Hannan-Quinn. The data here are today's revised figures, not first releases.

**Fix.** The README now says the work draws on the RBA estimate, lists the differences, and
describes the forecast-based method. The model itself was not changed to match the RBA's.

## Open

### 7. Run on real ABS data

The ABS website and data API were offline on 2027-01-01, so `infl fetch` could not complete.
The ABS notice calls it a precautionary shutdown and expects service back from 9am AEDT on
4 January 2027. The RBA cash rate download works. Once ABS is back:

1. Run `uv run infl fetch`, then `uv run infl inspect`.
2. Check the categories against the ABS table. About 17 are expected. If matching stops with
   an error, adjust `MEASURE_PATTERN`.
3. Run `uv run infl all --skip-fetch`, then `uv run infl sensitivity`.
4. Compare the year to March 2023 with the RBA's approximate split: 3½ points supply, 2½ demand,
   1 ambiguous. Expect a broadly similar picture, not a match.

### 8. Smaller gaps

- The shock-recovery test is easy (one dominant shock a quarter, little noise) and does not
  use the baseline COVID exclusion.
- No robustness config varies the COVID exclusion or the lag count, and nothing compares variants.
- An RBA-style variant (CPI prices, log levels, selected lags) would allow a direct comparison.
- The cash rate is downloaded but not used.
- The headline chart, README findings and report text are still to be produced.

### 9. Method only loosely matches the published US split

`infl validate-us` runs the method on 15 US consumption categories and compares it with the
SF Fed's split. Results on 2027-01-02, over 1999Q1 to 2026Q3:

- **The cutoff explains the large ambiguous share.** Ambiguous averages 0.98 points at the
  baseline 0.32, against 0.44 at the SF Fed. At 0.1 it averages 0.37, and average demand
  (0.75 against 0.75) and supply (1.08 against 1.03) are close too.
- **The cutoff does not fix the balance between demand and supply.** Demand minus supply has a
  correlation of only 0.41 to 0.48 with the SF Fed's at any cutoff.
- **The 2022 peak points the other way.** For the year to 2022Q2 the SF Fed has supply ahead
  of demand. This method has demand ahead at every cutoff:

| Year to 2022Q2, points | Demand | Supply | Ambiguous |
| --- | --- | --- | --- |
| SF Fed | 2.7 | 3.2 | 0.9 |
| Cutoff 0 | 3.7 | 2.9 | 0.0 |
| Cutoff 0.1 | 3.0 | 2.4 | 1.2 |
| Cutoff 0.32 (baseline) | 2.3 | 1.4 | 2.9 |

The baseline cutoff is unchanged: it follows the RBA, and moving it to match US results is a
modelling decision.

**What causes the gap.** Tested on 2027-01-02 with one-off scripts that are not in the repo. The
score is the correlation of demand minus supply with the SF Fed's, 1999Q1 to 2026Q3.

Nine settings (2, 3 or 4 lags; windows of 40, 48 or 60 quarters) at each category count:

| Cutoff | Categories | Median score (range) | Median score from 2020 (range) | Supply ahead in 2022Q2 |
| --- | --- | --- | --- | --- |
| 0.1 | 15 | 0.59 (0.46 to 0.65) | 0.34 (0.02 to 0.50) | 7 of 9 |
| 0.1 | 50 | 0.59 (0.54 to 0.66) | 0.48 (0.35 to 0.72) | 7 of 9 |
| 0.1 | 130 | 0.62 (0.54 to 0.72) | 0.52 (0.33 to 0.68) | 9 of 9 |
| 0.32 | 15 | 0.58 (0.41 to 0.69) | 0.36 (0.04 to 0.49) | 3 of 9 |
| 0.32 | 50 | 0.62 (0.54 to 0.65) | 0.54 (0.30 to 0.75) | 8 of 9 |
| 0.32 | 130 | 0.65 (0.57 to 0.68) | 0.57 (0.35 to 0.62) | 9 of 9 |

- **Results from 15 categories depend heavily on the settings.** The baseline (4 lags, 48 quarters)
  scores lowest of the nine at both cutoffs, and the 2022 reversal is not stable across them.
- **More categories help mainly from 2020 on** and make the 2022 direction stable. Over the whole
  period the gain is small.
- **Monthly data with 130 categories scores best**, at 0.79 to 0.80 (12 lags, 144-month window;
  one setting tested).
- **Keeping COVID quarters in the fit does not help** at 15 categories: 0.41 at both cutoffs.

For Australia, with about 17 quarterly categories, one baseline run is not enough to say whether
demand or supply leads. `infl sensitivity` reruns it at all 18 settings and reports the range.

**How far to trust agreement between settings.** `infl sensitivity --us` on 2027-01-02, compared
with which side the SF Fed has ahead, 99 quarters to 2026Q3:

| Runs on the leading side | Matches the SF Fed |
| --- | --- |
| All 18 | 41 of 50 (82%) |
| 13 to 17 | 20 of 32 (62%) |
| 12 or fewer | 7 of 17 (41%) |

- Overall the match is 69%, the same as always answering "supply", which leads in 69% of quarters.
- The SF Fed's demand minus supply falls inside the range of the 18 runs in only 53% of quarters.
- In 2026Q2 and 2026Q3 all 18 runs have US supply ahead by 0.9 to 1.9 points, while the SF Fed
  has demand slightly ahead (by 0.1 and 0.2).

Unanimous runs are better evidence than split ones, but can still be wrong.
