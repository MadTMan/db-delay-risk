# Rules note

Until this note is pushed, the September file is read only for key and planned-time
columns (the month-boundary check, task 13), never for delay or cancellation columns.
The git timestamp of this file is the proof.

Two numbers are predicted: P(late), the chance a running train departs at least 6 minutes
late, and P(cancelled). P(cancelled) uses the lookup ladder only; machine learning is
tried for P(late) alone.

Status: FINAL. Every choice below is fixed before any September delay or cancellation is
looked at. Nothing in this note is changed after seeing September.

## 1. Month roles

| Months | Role | What happens there |
|---|---|---|
| April to July | Learn | Late rates and lookup tables are built from these months |
| August | Choose | Every open choice below is settled by scoring on August. August then becomes history for September (section 6) |
| September | Test | Scored once, at the end, with the rules fixed here. No choice is changed after seeing September |

August may only choose from the menus written down in this note. Each menu has a default:
history window (A) one month, cancel minimum 30 stops. The other option replaces the default
only if it passes the daily sign test against it on August (section 3); otherwise the
default is used. P(late) and P(cancelled) each choose their own window, each on its own
Brier score.

A stop belongs to the month of its planned day, not to the file it sits in (section 10).

## 2. Lookup with fallback

A prediction comes from the most specific group that has enough history. If a group has
too few history stops, the next, broader group is used. The order is fixed; August does
not choose between orders.

1. service × station × daytype (weekday or weekend)
2. service × station
3. train type × station
4. train type
5. overall rate

Service = train type + train number. Station = eva. Hour is not in the top group: in July,
97.4% of stops belong to a service × station pair with a single planned hour.

Minimum history stops per group:

- P(late): **30** stops.
- P(cancelled): chosen on August from the menu **30 or 100** stops. Cancellations are rare
  (about 4.3% of stops with a planned departure in July), so a rate from 30 stops has a
  standard error of about 3.7 points, against about 2.0 points from 100 stops.

## 3. Scoring

- Metric: Brier score, plus log loss and a 10-bin calibration table.
- Methods are compared day by day on the same stops (paired). A day is "won" by the method
  with the lower daily Brier score. Tied days are dropped.
- Sign test at ALPHA = 0.05: the number of wins needed follows from the number of decided days.

## 4. When machine learning wins (decision f)

Machine learning replaces the lookup only if all three hold on September:

1. its Brier score is at least 5% lower than the lookup chosen on August, exactly:
   ML Brier ≤ 0.95 × lookup Brier,
2. it passes the daily sign test above, and
3. it is calibrated at least as well as the lookup, on the same September stops.
   Calibration gap: 10 equal-width bins (0-10%, ..., 90-100%); in each bin, the absolute
   difference between the mean predicted probability and the share actually late; averaged
   over bins, weighted by stops per bin.

## 5. Machine learning inputs and their timing

Inputs known before the train runs: train type, train number, line number, final
destination, station (eva), scheduled hour, weekday, stop number in the ride, and past
late rates.

Month is not an input: the model is trained on one month (below), so it would only ever
see one month value and could learn nothing from it.

Past late rates are computed only from the months right BEFORE the row's month, using the
same history window as the lookup (section 7), so the comparison is fair.

Training rows: always the one month just before the month being scored, whichever history
window wins. This keeps every training row's rate features built the same way.

| Stage | Rows | Rate features come from (window A / window B) |
|---|---|---|
| Training | July | June / April to June |
| Choosing | August | July / April to July |
| Retraining for the test | August | July / April to July |
| Testing | September | August / April to August |

## 6. Refit before September

The history window chosen on August slides forward one month for September, for the lookup
and the model alike. Example: if "July only" wins on August, September uses "August only".

## 7. History window

Chosen on August from this menu:

- (A) the one month before (July for August, August for September)
- (B) all earlier months (April to July for August, April to August for September)

## 8. Stability check

The table "does one month predict the next" uses April to August only. September is never in it.

## 9. Which stops count

- Removed: train type Bus (SBH stays), and extra copies of the same stop (same station,
  train number and planned departure; the first is kept).
- Stops with no planned departure are removed from both metrics: the base is stops with a
  planned departure ("will my train leave from here").
- Cancelled = the departure flag (`departure_is_canceled`) is True (section 10).
  Cancelled stops leave the late metric (it asks about trains that run) and are the
  events counted by P(cancelled).
- Extreme delays are kept (1,372 of about 14.3 million July rows with a delay): too few
  to matter.
- Missing delays are counted and removed from the late metric.
- Every removal is counted and printed.
- Every planned day with stops counts in the daily test; no day is dropped.
- Additional stops and replacement trains are kept as rows; their flags are not model inputs.

## 10. Results of the checks (notebook 02)

- **Cancelled = departure flag only.** Task 12, July, 13,149,769 stops with a planned
  departure. The 23,068 stops with only the arrival cancelled all carry a delay value
  (median 1 minute, 23% late), so the train did leave from there. They count as running.
  Stops with the departure flag set: 569,280 (about 4.3%).
- **Month = planned day.** Task 13, all six files, key and planned-time columns only.
  No stop with a planned departure appears in two adjacent files. Each file holds 631 to
  1,162 rows planned in an earlier month and 0 to 6 rows planned in a later month. Each
  month is defined by planned day, so these few rows move to their own month.
- **Note for the limitations:** rows with no planned time at all range from 5
  (September) to 491,821 (July) per file. They have no planned departure, so they are
  removed anyway (section 9), but files may not be equally complete.

## 11. Clarification (2026-12-12, before any August scoring)

Added after the note was finalised, before any lookup is scored on August. Nothing above
changes. Sections 1 and 2 give P(cancelled) two menus but do not say how they are tested
together. They are tested one at a time, each against its own default while the other stays
at its default:

- History window: B against A, both at minimum 30 stops.
- Minimum stops: 100 against 30, both under window A.

Each alternative replaces its default only if it passes the daily sign test on August
(section 3). The final P(cancelled) setting combines the two results.

## 12. Machine learning settings (2026-12-13, before any model is trained)

Fixed now; nothing here is tuned on August. Section 5's "Choosing" stage only reports for
machine learning: no machine learning setting is chosen on August.

- Model: gradient boosting (scikit-learn HistGradientBoostingClassifier), log loss,
  learning rate 0.1, up to 1,000 rounds, early stopping after 20 rounds without
  improvement, random_state 0, other settings default.
- Validation for early stopping: the last 7 planned days of the training month; the model
  fitted on the earlier days is final (no refit on the full month).
- Inputs: train type; planned hour; weekday; stop number in the ride; and for each of
  service × station × daytype, service × station, type × station, type, and
  type × line × station: the history late rate and history stops per month, from the
  months before the row's month (window B, chosen on August).
- Not inputs: raw train number, station, line or destination (they enter through the
  rates); anything from the row's own month.
