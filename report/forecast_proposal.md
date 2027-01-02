# Proposal: forecasting central bank rate moves

*Draft, 2 January 2027*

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

## Decisions needed

1. **Is the aim the best forecast, or learning whether the split helps?** We recommend the second: it is
   original to this project and useful even if the answer is no.
2. **Should market yields be an input?** We recommend running both versions. With yields is the stronger
   forecast; without them shows what the economic data adds.
3. **Approve stages 1 and 2?** They are needed whichever model is chosen.
