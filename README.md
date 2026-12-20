# DB Delay Risk

**How likely is a Deutsche Bahn train to depart late from a given station, and does machine learning add anything over a simple lookup of past late rates?**

An end-to-end data analysis project in Python. It estimates the probability that a scheduled stop departs at least 6 minutes late, tests that estimate on a month no method has seen, and lets the evidence decide whether machine learning is worth its extra complexity.

**Status:** all 6 milestones done. The September test is scored and machine learning was not adopted. See [Project status](#project-status).

## The question

A traveller with a 7-minute connection does not need the average delay of German trains. What matters is how risky *this* train is, at *this* station, at *this* time.

> Given a scheduled stop (a train service, a station, a scheduled time), what is the probability that the train departs at least 6 minutes late?

Cancellations are a different risk from lateness, so they get their own number: the probability that a scheduled departure is cancelled. The late probability is then for trains that do run.

## Headline result

Scored on September 2026, a month no method had seen (12,896,686 stops of trains that ran):

| Method | Brier score (lower is better) | vs naive guess |
|---|---|---|
| Naive guess (one overall rate) | 0.13612 | – |
| Train type | 0.12952 | 4.8% better |
| Train type × station | 0.12270 | 9.9% better |
| **Lookup table with fallback** | **0.11510** | **15.4% better** |
| Machine learning (gradient boosting) | 0.11399 | 16.3% better |

![Bar chart of improvement over one overall late rate: train type 4.8%, train type and station 9.9%, service and station 15.0%, lookup with fallback 15.4%, machine learning 16.3%, short of the line at 5% better than the lookup](reports/figures/final_method_ladder_2026-09.png)

**A simple lookup of past late rates does most of the work. Machine learning is better, but only by 1.0%**, well short of the 5% bar fixed in advance. It did win on 27 of 30 days and was better calibrated. **Decision: keep the lookup**, because the extra complexity buys too little. August, the month used to choose the methods, showed the same picture (1.2%).

Cancellations are harder to predict: the cancellation lookup beats the naive guess by only about 2% in September, and in August it was slightly worse than the naive guess.

### Evidence

**Day by day.** Machine learning beat the lookup on 27 of 30 days, usually by a small margin. Its biggest gains were on weekends.

![Bar chart of machine learning's daily gain over the lookup in September 2026: ahead on 27 of 30 days, with the largest gains on weekends](reports/figures/final_daily_gap_2026-09.png)

**Calibration.** When a method says 30%, about 30% of those stops should be late. Both methods come close, but both predict too high for the riskiest stops, the lookup more so.

<img src="reports/figures/final_calibration_2026-09.png" width="560" alt="Calibration chart: predicted probability against actual share late for the lookup and machine learning, both near the diagonal and below it at high probabilities">

## Approach

Starting with the simplest method that could work, and moving to a more complex one only when the evidence shows the simple one is not good enough.

| Step | Method | Plain-words meaning |
|---|---|---|
| 1 | Overall late rate | One number for every train (the naive guess) |
| 2 | Group rates | Late rate per train type, station or hour |
| 3 | Lookup table with fallback | The history of this exact service at this station, falling back to a broader group when there are too few past stops |
| 4 | Machine learning model | Used only if it clearly beats step 3 and stays honest |

**Success metric.** The Brier score: the average of (predicted probability minus what actually happened) squared, where late is 1 and on time is 0. Lower is better, and confident wrong predictions are punished hard. Log loss is reported alongside it. A method has to beat the naive guess, and its probabilities have to be calibrated (when it says 30%, about 30% of those trains are late), checked with a 10-bin calibration table.

**When machine learning wins.** Fixed before any September score exists. Machine learning replaces the lookup only if, on September, all three hold:

1. Its Brier score is at least 5% lower than the lookup chosen on August (ML Brier ≤ 0.95 × lookup Brier).
2. It wins on enough September days in a daily sign test (5% significance level).
3. Its calibration gap is no larger than the lookup's.

**Honest testing.** Earlier months are for learning, August is for choosing between methods, and September is scored at the end, with every setting fixed beforehand in [docs/rules_note.md](docs/rules_note.md). The split is by time, never random, because a random split leaks the future into the past. Methods are compared day by day, because stops on the same day or the same journey are late together and are not independent evidence. The September code was committed and pushed before it ran, and the notebook records that commit. The test was run more than once with that same code; two full runs gave identical scores, and no setting was changed after seeing September.

## What the data checks show (July)

| Check | Finding |
|---|---|
| What the delay column measures | Where a train departs, it is the departure delay in every row checked (13,149,769 of 13,149,769). Where there is no planned departure, it holds the arrival delay instead. |
| Missing delays | All of them sit on stops with no planned departure. |
| Duplicates | 1,255 extra copies of the same stop (about 1 in 10,000). |
| Planned times | 97.4% of stops belong to a service × station pair with a single planned hour across July. |

**Cleaning rules** (applied; every removed row counted and printed):

- Stops with no planned departure are left out, since nobody boards there.
- Buses (train type `Bus`) are left out; `SBH` is kept.
- Extra copies of the same scheduled stop are dropped, keeping the first.
- Extreme delays are kept: about 1 in 10,000 rows, too few to change the results.
- A stop counts as cancelled when its departure is cancelled. Cancellations get their own rate and are left out of the late rate.

## First findings (July, after cleaning)

| Finding | Number |
|---|---|
| Stops analysed | 12,874,634, of which 4.4% cancelled |
| Trains that ran and left 6+ minutes late | 16.3% |
| ICE | Late 52.1% of the time |
| S-Bahn | Late 12.0% of the time, but the most late stops (673,576) because it runs so often |
| Stations | The train types stopping at a station account for about 28% of the differences between stations (5,217 stations with 200+ stops) |

July only. Later months were used to test the methods (see [Headline result](#headline-result)), not to repeat these July rankings.

## Questions the analysis answers

| Question | Why it matters for the decision |
|---|---|
| What is in the data? | Is there enough to work with? |
| Do some trains, stations or hours run later than others? | If everything is equally late, nothing can be predicted beyond the average |
| Are there enough examples per case? | A rate from 3 examples is unreliable; one from 100 starts to be |
| Does the past repeat? | If one month's patterns do not hold in the next, history cannot predict the future |
| Do factors combine in ways a lookup misses? | This is where machine learning could earn its place |

## Data

- Source: [piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data) on Hugging Face, built from Deutsche Bahn's public timetable data.
- Licence: CC BY 4.0. See the dataset page for the exact attribution terms.
- Files used: six monthly files, `data-2026-04.parquet` to `data-2026-09.parquet`, from `monthly_processed_data/`. Each holds 14.5 to 15.1 million stops.
- The data is not stored in this repository. See [Run it yourself](#run-it-yourself).

## How the work is run

- **Version control:** small commits, each with one purpose and a clear prefix (`feat:`, `fix:`, `refactor:`, `docs:`, `chore:`).
- **Code principles:** KISS, YAGNI, DRY and single-purpose functions, following [webpro/programming-principles](https://github.com/webpro/programming-principles).
- **Reproducibility:** pinned dependencies and no hard-coded paths. Shared settings (folders, months, the 6-minute rule) are defined once in `src/dbdelay/config.py`; each notebook keeps only its own display settings at the top.
- **Notebooks vs code:** the notebooks tell the story; shared logic lives in `src/dbdelay/`.
- **No silent cleaning:** every row that is left out is counted and printed.

## Project status

| Milestone | Deliverable | Status |
|---|---|---|
| 1. Setup | Repository, environment, README, data loading | Done |
| 2. Data checks | What the columns mean, duplicates, cancellations, cleaning rules | Done |
| 3. Late rate by train type and station | Which train types and stations are late most often | Done (July) |
| 4. Baselines | Naive guess, group rates, lookup table, scored on September | Done |
| 5. Machine learning decision | Is machine learning needed? Decided by the rule fixed in advance | Done: not adopted (1.0% better, bar 5%) |
| 6. Final write-up | Headline result, charts, limitations | Done |

## Repository structure

```
db-delay-risk/
  README.md
  pyproject.toml     makes src/dbdelay installable
  requirements.txt
  .gitignore
  data/              raw data files, not committed
  docs/rules_note.md the rules fixed before scoring
  notebooks/         01 analysis, 02 data checks, 03 baselines, 04 stability,
                     05 August scoring, 06 ML on August, 07 September test,
                     08 final figures
  src/dbdelay/       settings, loading, cleaning, lookup, model and scoring code
  tests/             small tests on made-up data
  reports/figures/   saved charts
  reports/tables/    saved tables
```

## Run it yourself

```
git clone https://github.com/<your-username>/db-delay-risk.git
cd db-delay-risk
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                 # makes src/dbdelay importable from the notebooks
```

Download the six data files listed above into `data/`, open a notebook in `notebooks/` in VS Code and select the `.venv` kernel.

## Limitations

- The data comes from periodic snapshots of DB's timetable data, so it may not record every train. Coverage has not been measured yet.
- Six months (April to September) cannot show winter effects such as snow and ice.
- The patterns found describe when delays happen, not why they happen.
- Predictions use only schedule information known in advance, not the delay already seen earlier on the same journey.
- Only one machine learning model was tested, with settings fixed in advance. Other models, or new information such as live delays or weather, might do better.
- The lookup is overconfident at the top: stops it gave about 94% were late 86% of the time.
- The cancellation lookup is overconfident in the middle: stops given 13–44% were cancelled 8–29% of the time. It also changed from worse than the naive guess (August) to slightly better (September), so its value is not stable.
- There is no October file, so September stops that were filed in October are missing (likely around 0.01% of stops; not measured).

## Next steps

**Phase 2: data engineering and MLOps (planned).** Turn the analysis into a small,
repeatable service that deploys the method that won, the lookup:

1. CI: run the tests automatically on every push (GitHub Actions).
2. Download script: fetch the monthly files and check their columns and row counts.
3. Pipeline as code: one command per month runs cleaning → counts → lookup.
4. Data quality gates: the pipeline stops when a check fails.
5. Serve the lookup: a small API (service, station, time → P(late), P(cancelled)), packaged with Docker.
6. Monthly refresh and monitoring: score each new month and flag when accuracy drops.
7. Experiment tracking, only if a model is ever adopted.

**Analysis extensions:**
- A live version that uses the delay already seen earlier on the same journey (a different question from this project's planning-time prediction).
- How sensitive the results are to the lateness threshold (3 and 15 minutes).
- Weather data.

## Credits

Data: Deutsche Bahn, via piebro/deutsche-bahn-data (CC BY 4.0). Code licence: to be added.
