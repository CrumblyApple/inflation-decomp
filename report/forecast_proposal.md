# Proposal: forecasting central bank rate moves

*2 January 2027. Stages 1 to 4 are complete, and the
[live record](#live-record) has begun. The demand/supply split did not
reliably improve the forecasts; see [Progress](#progress). The recommendation below was written before the
full build.*

## Recommendation

Build a **random forest** that forecasts the change in the US federal funds rate over the next
3 months, and gives probabilities of a cut, a hold or a hike. Judge it against two simple
benchmarks: no change, and the one-year Treasury yield.

Three findings from a small pilot shape this proposal:

1. **Machine learning works, but does not clearly beat the bond market.** At 3 months the forest's
   typical error was 17 to 30% smaller than assuming no change. A one-variable rule using the
   one-year Treasury yield did about as well.
2. **The demand/supply split has not yet earned its place.** It helped the forest in some tests and
   not in others. Whether it helps is the main question for the full build.
3. **Twelve months is much harder.** No machine learning model reliably beat the Treasury yield rule.

We therefore propose a staged build that stops if the model cannot beat the benchmarks.

## What we would forecast

| | Proposal |
| --- | --- |
| **Main target** | Change in the federal funds rate over the next 3 months |
| **Second target** | Cut, hold or hike over the same period, as probabilities |
| **Secondary horizon** | 12 months, reported but not relied on |
| **Question for this project** | Does splitting inflation into demand and supply improve the forecast, compared with using total inflation alone? |

The split could matter because a central bank may respond more firmly to demand-driven inflation
than to a supply shock it expects to pass.

## Data

| Input | Source | Status |
| --- | --- | --- |
| Demand, supply and total inflation | This project, from BEA data | Available from 1977, quarterly |
| Federal funds rate, unemployment | FRED | Free, monthly |
| One-year Treasury yield | FRED | Free; stands in for market expectations |
| Core inflation, wages, financial conditions | FRED | To add in the full build |

**The main constraint is sample size.** Quarterly data gives 199 observations since 1977, and few
distinct rate cycles. That rules out methods that need a lot of data.

## Methods compared

| Method | Strengths | Weaknesses | Role |
| --- | --- | --- | --- |
| **No change** | Hard to beat over short periods | Never predicts a move | Benchmark |
| **Treasury yield rule** | Captures what investors expect; one variable | Says nothing about why; includes a risk premium | Main benchmark |
| **Policy rule (Taylor-type)** | Easy to explain; grounded in economics | Fixed, straight-line response | Interpretation |
| **Ridge or elastic net** | Simple machine learning; copes with related inputs | Very sensitive to the 1977–82 period in the pilot | Comparison |
| **Random forest** | Most stable in the pilot; handles thresholds and interactions | Cannot predict moves larger than it has seen; needs extra tools to explain | **Recommended** |
| **Gradient boosting** | Often strong on tabular data | Weaker than the forest in the pilot; more settings to tune | Challenger |
| **Neural networks (LSTM, transformer)** | Flexible on long, rich series | Far too many parameters for about 200 observations | Not recommended |

## Pilot evidence

Each model was refitted every quarter using only outcomes already known at that date, then asked to
forecast ahead. Scores are the typical error (root mean squared error) relative to assuming no
change: **below 1 is better than no change**. Test period: 2000 to 2026.

| Model and inputs | 3 months, trained from 1977 | 3 months, trained from 1984 | 12 months, trained from 1977 | 12 months, trained from 1984 |
| --- | --- | --- | --- | --- |
| Treasury yield rule | **0.70** | 0.76 | 0.84 | **0.82** |
| Ridge: economy + yield | 1.19 | **0.73** | 1.08 | 0.98 |
| Forest: economy only | 0.83 | 0.80 | 0.90 | 0.99 |
| Forest: economy + split | 0.79 | 0.81 | 0.88 | 1.04 |
| Forest: economy + yield | 0.75 | **0.73** | **0.82** | 0.91 |
| Forest: economy + yield + split | **0.70** | 0.75 | **0.82** | 0.98 |

"Economy" means the current rate and its recent changes, unemployment and total inflation.

- **Forest against ridge:** the forest beat no change at 3 months in every version. Ridge did so only
  when the high-rate years before 1984 were left out.
- **Forest against the yield rule:** roughly level at 3 months, and the ranking depends on the training
  period.
- **Adding the split:** it lowered the forest's 3-month error when trained from 1977 (0.75 to 0.70), but
  raised it when trained from 1984 (0.73 to 0.75).
- **Boosting:** in a separate 1990 to 2026 test with the economy and yield inputs, it scored 0.97 at
  3 months against 0.78 for the forest.

**Limits of the pilot.** It used today's revised data, which forecasters did not have at the time.
It used monthly average rates, so a move partway through a month can leak into the forecast. Several
models were compared, so small differences may be chance.

## Proposed build

| Stage | Work | Continue if |
| --- | --- | --- |
| **1. Sound test bed** | Use the target rate on exact dates. Use data as first published where archives exist. Fix the benchmarks and scoring before modelling | Benchmarks are reproducible |
| **2. Monthly data** | Move to monthly inputs and the more detailed split, which tracked the SF Fed best in earlier tests. This gives about three times as many observations, though neighbouring months overlap | The split is stable across settings |
| **3. Models** | Forest, with ridge and boosting as challengers. Produce cut, hold and hike probabilities | The forest beats no change, and at least matches the yield rule |
| **4. Test the split** | Compare identical models with and without it, across training periods and random seeds | Reported either way |
| **5. Live record** | Save each forecast before the decision is announced | Ongoing |

**Scoring.** Error relative to both benchmarks for the size of moves; log score and calibration for
the probabilities. Results would be shown separately for 2008–15 and 2020–21, when rates sat near zero.

**Why a live record matters.** The pilot has already looked at 2000 to 2026, so that period can no longer
give a fully independent test. Forecasts logged in advance can.

## Progress

Decisions taken: the aim is to learn **whether the split helps**, and every model is run with and
without the Treasury yield.

**Stage 1, sound test bed: passed.** The benchmarks give identical scores when rerun. Forecasts are
monthly, scored from January 2000 (321 dates at 3 months, 312 at 12 months). Error is relative to no
change:

| Benchmark | 3 months: error | 3 months: right call | 12 months: error | 12 months: right call |
| --- | --- | --- | --- | --- |
| No change | 1.00 | 54% | 1.00 | 52% |
| Treasury yield rule | **0.72** | **73%** | **0.76** | **72%** |

"Right call" is how often the most likely of cut, hold and hike was correct. The yield rule is the
score to beat. It gives too little weight to holds at 3 months: 36% on average, when 57% happened.

What changed from the pilot:

- Rates are the target on the exact forecast date, not monthly averages.
- Unemployment and CPI are the figures published at the time. The split still uses today's revised
  spending data, because we do not have past versions of the detailed figures. This favours the split, so a
  result that it does not help would be convincing, and a small gain would not.
- No forecast may go below the lowest rate the Fed has set. This was fixed before any machine learning
  model was run on the new data.
- Training uses forecast dates from February 1985. The Fed's target rate series starts in 1982, and the
  first usable year of published CPI figures is 1984.

**Stage 2, monthly data: passed.** The pass mark, set beforehand, was that demand minus supply at every
one of 18 settings should have a correlation of at least 0.8 with the median. The lowest was 0.93 over the
whole period and 0.87 since 2000. With 131 categories, the median setting's correlation with the SF Fed is
0.83 since 2000. One warning remains: from April to November 2026 this split has supply ahead by about 0.5
to 0.9 points, while the SF Fed has the two level or demand slightly ahead.

**Stage 3, models: did not pass.** The pass mark, set before the run, had two parts for the forest with the
economy and yield inputs at 3 months, trained on all history. It had to beat no change with at least a 90%
chance, which it did. Its error also had to be no higher than the yield rule's, which it narrowly missed:
0.343 points against 0.341.

Results at 3 months, economy and yield inputs, trained on all history (lower is better for error and log score):

| Model | Error relative to no change | Chance of beating the yield rule on error | Log score | Right call |
| --- | --- | --- | --- | --- |
| Treasury yield rule | 0.72 | | 0.73 | 73% |
| Random forest | 0.73 | 44% | **0.57** | **74%** |
| Ridge | **0.68** | 88% | 0.61 | 70% |
| Boosting | 0.72 | 52% | 0.60 | 73% |

- **Size of the move:** no model clearly beat the yield rule. Without the yield as an input, every model did
  worse than the rule (0.80 to 0.90). With only the last 15 years of training, all three models were also
  behind it (0.74 to 0.78).
- **Probabilities:** the forest's were better than the rule's. This was not the pass mark, and the rule's
  probabilities are crude: it gives too little weight to holds. It is a lead to follow, not a result.
- **12 months:** every model was clearly worse than the yield rule.

**Stage 4, the split: no clear evidence that it helps.** The rule, also set before the run, was that the split
helps only if it lowers the forest's 3-month error with at least a 90% chance in all four comparisons.
One of the four reached that:

| Forest at 3 months | Change in error from adding the split | Chance it helps | Seeds where it helped |
| --- | --- | --- | --- |
| Economy, all history | -1.7% | 92% | 5 of 5 |
| Economy, last 15 years | +0.5% | 41% | 1 of 5 |
| Economy + yield, all history | -0.6% | 74% | 3 of 5 |
| Economy + yield, last 15 years | +1.8% | 17% | 0 of 5 |

Across all three models and both horizons, adding the split raised the error in 19 of 24 comparisons and
worsened the log score in 22 of 24. These comparisons share the same data, so they are not independent.
The split also had the advantage of revised data. This does not show that the split is wrong as a description of
inflation, only that it added no dependable forecasting value here beyond total inflation.

**Known gap.** Spending data is assumed known 35 days after each month ends. Releases delayed by the
late-2025 US government shutdown came later than that, so a few forecasts there see data early.

## Risks

| Risk | Response |
| --- | --- |
| The model only repeats what the bond market already knows | Report results with and without the yield |
| Few rate cycles, so the model learns history by heart | Keep it small; limit inputs; test different training periods |
| The demand/supply split is itself uncertain | Carry the range across its 18 settings into the forecast |
| Central banks change how they respond | Compare a rolling training window with the full history |
| The forecast is mistaken for advice | Always publish the error range and benchmark results |

## Extending to Australia

The ABS expects its site back on 4 January 2027. The same design could then be applied to the RBA cash
rate, with two changes:

- **Less data.** The Australian split is quarterly, with about 17 broad categories and a shorter history.
  A model trained only on Australian data is unlikely to be reliable.
- **Borrow from the US.** Train on both countries together, or start from the US model, and test whether
  that beats an Australian-only model. An Australian market rate would be needed as the benchmark; we
  have not yet confirmed a free source.

## Live record

Stage 5 began on 2 January 2027. `infl forecast-record` downloads the latest data and adds one set of 3-month
forecasts to [`record/forecast_us_live.csv`](../record/forecast_us_live.csv). These rules were fixed before
the first forecast was saved:

- **Models:** the forest with the economy and yield inputs trained on all history, the yield rule, and no
  change. The split is not used as a separate input.
- **Timing:** one set per month of spending data, dated to the last day with rate data. Saving is refused if
  that data is more than 4 days old. Months that are missed cannot be filled in later.
- **No edits:** rows are only added, and a change of settings needs a new file. The file must be committed to
  git after each run, because git history is the evidence of when a forecast was made.
- **Verdict:** given once, on the first 36 forecasts with known outcomes. The forest is better if its log
  score beats the yield rule's with at least a 90% chance, worse at 10% or below, and otherwise not clear.

With a forecast every month, the verdict would come in about March 2030. Forecasts overlap and the period may
hold few changes of direction, so even then the evidence will be modest.
