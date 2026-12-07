# robocheck

Automated quality checks for robot episode data in LeRobot format, and an evaluation of those
checks: precision, recall and F1 against injected faults and against independent labels,
with bootstrap intervals that resample whole episodes.

Every number below is written by `robocheck readme` from the report folders that
`python scripts/reproduce.py` produces. Nothing in this file is typed by hand except the prose.

## What it checks

Each check gives every episode a continuous score (higher is more suspicious), plus per-frame
flags where that makes sense. All settings live in [`checks.yaml`](checks.yaml).

| Check | Catches | Signal |
|---|---|---|
| `blank` | black or blank frames | per-frame mean and spread of every decoded frame |
| `frozen` | camera image stops while the robot moves | per-frame difference to the previous frame, every frame, against joint speed |
| `blur` | out of focus or smeared frames | per-frame variance of the Laplacian against a per-camera baseline |
| `motion_mismatch` | actions and images disagree about motion | commanded motion vs image motion in short windows |
| `timing` | dropped frames, gaps, fps drift, cameras out of sync | data timestamps, video presentation times, lag between image motion and joint speed |
| `camera_drift` | a camera bumped, moved or swapped | distance of ResNet-18 embeddings from the camera's median view |
| `idle` | too short, no motion, or no visible progress | duration, joint path length and before/after scene change against the task's typical values |
| `sensor` | broken state or effort readings | non-finite values, spikes, flatlines and clipping per channel |

Each video is decoded once. The statistics for the blank, frozen and blur checks are computed on
every frame (at {{cfg:cache.stats_width}} px wide), so a burst of a few black or frozen frames is
not averaged away. Low resolution frames at {{cfg:cache.target_fps}} per second feed only the
camera drift embeddings, the idle check's scene comparison and the failure strips.

## Evaluation design

- **Two datasets, reported separately.** Set A ({{A:dataset}}) is the controlled benchmark:
  {{A:n_episodes}} episodes, {{A:hours_total|.2f}} h of robot time, with injected faults. Set B
  ({{B:dataset}}) answers what the checks find on messy in-the-wild data: {{B:n_episodes}}
  episodes, {{B:hours_total|.2f}} h. The camera drift check is off on set B, because every DROID
  episode is recorded in a different scene and a camera has no usual view to drift from.
- **Split.** Episodes are split {{cfg:eval.tune_fraction|pct}} tune and the rest held out,
  stratified by task. Baselines and thresholds come from the tune split; every reported metric
  comes from the held-out split.
- **Thresholds.** Each check gets the smallest threshold that flags at most
  {{cfg:eval.target_fpr|pct}} of the real tune episodes. That is a budget on how much good data
  each check may throw away, which is what a delivery pipeline has to control.
- **Injected faults.** Fourteen fault types at three strengths, each injected into
  {{cfg:faults.episodes_per_config}} held-out episodes sampled per fault and strength, with
  seeded locations logged to `injections.jsonl`. Positives are the injected copies, negatives the
  same episodes before injection, so precision here is at an even mix by construction. Recall
  per strength is the number to read.
- **Intervals.** {{cfg:eval.ci_level|pct}} percentile bootstrap intervals over
  {{cfg:eval.bootstrap_resamples}} resamples of whole episodes (an injected copy is resampled
  together with its original), never of frames.
- **Hand labels.** A score-weighted sample of {{cfg:labeling.n_episodes}} episodes is drawn
  for blind labeling, with {{cfg:labeling.n_overlap}} labeled by a second person for Cohen's
  kappa. Because flagged episodes are oversampled, precision and recall on the labels are
  reported with inverse-probability weights next to the raw values.

Fault strengths, from `checks.yaml`:

{{faults_table}}

## Results, set A: {{A:dataset}}

{{A:description}}

### Thresholds

{{table:A:thresholds}}

### Injected faults, held-out split

{{table:A:synthetic}}

{{figure:A:pr_curves.png}}

By fault. Each cell is the target check's recall, then the share caught by any check.

{{table:A:by_fault}}

What this shows:

- Faults that break a signal outright are caught at every strength: black frames, timestamp
  gaps, swapped cameras and NaNs. Every severe fault is caught by some check at least
  {{A:detected_by_any.sensor_clip.severe.any_check.value|pct}} of the time (the lowest is
  clipped sensor readings).
- The differences between checks are in the mild column. Mild blur
  ({{A:synthetic.blur.pooled.mild.recall.value|.2f}}), mild truncation
  ({{A:synthetic.idle.pooled.mild.recall.value|.2f}}), mild sensor faults
  ({{A:synthetic.sensor.pooled.mild.recall.value|.2f}}) and mildly shuffled actions
  ({{A:synthetic.motion_mismatch.by_fault.actions_shuffled.mild.recall.value|.2f}}) mostly
  pass. At the {{cfg:eval.target_fpr|pct}} budget these faults are as small as the variation
  between clean episodes.
- Camera desync is caught by its target check only
  {{A:synthetic.timing.by_fault.camera_desync.severe.recall.value|.2f}} of the time at severe
  strength. Some check catches it {{A:detected_by_any.camera_desync.severe.any_check.value|pct}}
  of the time, but almost always the frozen check, because the injection holds the camera's
  first frame for the length of the offset. That frozen stretch is an artifact of how the
  fault is simulated, so for desync the target column is the honest number. For the other
  faults, the "any" value is what matters for a filter and the target value says whether the
  reason given is right.
- Precision on injected faults is high for every check, but that is at an even mix of faulty
  and clean episodes by construction. Real faults are rarer, so real precision will be lower.
  Only the hand labels can measure it.

### What averages hide

Slices where a check that looks fine overall does much worse (recall at least
{{cfg:eval.callout_gap}} below its overall value with the interval clear of it, or a false
positive rate well above it). The full breakdown by camera, task and episode length is in
`reports/{{A:dataset}}/slices.csv`.

{{table:A:callouts}}

The timing check misses every severe desync on `cam_low` and `cam_right_wrist`. Its sync test
estimates the lag between image motion and joint speed, and its tolerance is fitted per camera
on clean episodes. On those two cameras the clean lag estimates are noisy, likely because
`cam_low` sees little of the arm and the right wrist image moves as a whole with the arm. The
fitted tolerance (in `fitted_state.json`) reaches the full search range, so the sync test is
effectively off for them. Medium blur on the right wrist
camera and camera shifts on the wrist cameras are the other weak spots: wrist views already
change a lot from frame to frame, so an injected change stands out less. None of this is
visible in the overall recall.

### Real episodes

{{table:A:real}}

### Ship / no-ship

{{table:A:ship}}

Every check flags at most {{cfg:eval.target_fpr|pct}} of clean tuning episodes, yet together
they reject {{A:ship.reject_rate_all.value|pct}} of set A ({{A:ship.rejected_episodes}}
episodes, {{A:ship.hours_rejected|.2f}} of {{A:ship.hours_total|.2f}} hours). The checks mostly
flag different episodes, so per-check budgets add up. A pipeline that has to keep a fixed
share of the data needs one budget for the union, not one per check.

Verdict: **no-ship as an automatic filter, ship as a review queue.** Recall on injected faults
is good enough to be useful, but nobody has yet checked whether the real episodes it rejects
are actually bad. Until the hand labels give a real-data precision, every flagged episode
should go to a person with its failure strip, and nothing should be deleted on a flag alone.

### Hand-labeled set

{{table:A:labeled}}

To label: `python -m robocheck label --dataset aloha_static` opens a Streamlit tool that shows
each sampled episode without its scores, flags or stratum. A second labeler uses the same tool
on the overlap episodes.

## Results, set B: {{B:dataset}}

{{B:description}}

### Thresholds and real episodes

{{table:B:thresholds}}

{{table:B:real}}

With the same {{cfg:eval.target_fpr|pct}} budget per check, fitted on {{B:n_tune}} tuning
episodes, the checks flag {{B:ship.reject_rate_heldout.value|pct}} of the {{B:n_heldout}}
held-out episodes. Every DROID episode is a different scene, so half the scenes say little
about the other half. What the flags are:

- **Timing:** every flag comes from the camera sync test, mostly on the exterior cameras. No
  data is missing or out of order. The estimated lags are over a second and some sit at the
  edge of the {{cfg:checks.timing.max_lag_s}} s search range, which looks like noisy estimates
  on the exterior views rather than real desync. The flag on the wrist camera (the timing strip
  below) is the more plausible real desync. None of these is verified.
- **Idle:** the flagged held-out episodes include confirmed failures (very short episodes in
  which the arm barely moves). The reference table below scores this check.
- **Blur, motion mismatch, sensor:** unverified. Most blur flags are on the second exterior
  camera, and the sensor flags are a few spike samples on a joint.

### Do the checks find failed attempts?

The community audit lists {{vcount:B:reward_flag=0}} episodes whose `next.reward` never
reaches one (DROID sets it to one on the final step of a successful demo). That is a claim,
not ground truth, so each one was checked:

- **Reward.** Read from the data parquet (`python -m robocheck.verify.droid sheets`).
- **Blind visual check.** The {{vcount:B:reward_flag=0}} candidates were mixed with
   {{vcount:B:reward_flag=1}} randomly chosen reward-one episodes as controls, shuffled, and
   rendered as contact sheets showing only a code, the task text and frames from two cameras.
   Each sheet was judged success, failure or unclear, and the calls were committed to
   [`visual_judgments.csv`](labels/droid_100/visual_judgments.csv) before the key was opened.
- **Unblinding.** An episode counts as a failure only when the reward and the blind call
   agree.

Of the {{vcount:B:reward_flag=0}} candidates, **{{vcount:B:reward_flag=0,confirmed=failure confirmed}}
are confirmed failures**, {{vcount:B:reward_flag=0,confirmed=disputed}} look like successes
(disputed), and {{vcount:B:reward_flag=0,confirmed=unclear}} are unclear from the frames.
None of the controls was judged a failure ({{vcount:B:reward_flag=1,visual=failure}} of
{{vcount:B:reward_flag=1}}). The confirmed ones are the rows marked `failure confirmed`:

{{verification:B}}

Idle check against the verified outcomes (positives are confirmed failures, negatives are
episodes whose reward reaches one, minus any the blind check disputed):

{{table:B:reference}}

### Ship / no-ship

{{table:B:ship}}

## Changes after the first run

The first full run (commit `b6a4b87`, results kept in [`docs/first_run`](docs/first_run))
exposed problems that the unit tests had not:

- **Sensor check flagged clean data.** Spikes were measured against the typical one-step
  change, which is a single encoder tick on slow joints, and the fixed offset between leader
  and follower arms looked like clipping. Two of the six ALOHA repos also name channels
  `motor_0` to `motor_13`, so they got separate baselines and their grippers were not
  skipped. Now every threshold is fitted per channel on clean tuning episodes and the names
  are mapped. After a second run, the score was changed from flagged seconds to the worst
  anomaly type relative to clean data, because a burst of NaNs or spikes is short and was
  drowned out by clean flatlines. Any NaN now fails an episode.
- **Timing check missed almost everything.** Lag estimates on the `cam_low` view are noisy,
  so some clean episodes got large sync scores and the tuned threshold rose to
  {{A0:thresholds.timing.tuned|.2f}} s, which hid gaps and desyncs. The sync tolerance is now
  fitted per camera, so a noisy view no longer sets the threshold for the others.
- **Shuffled actions went unnoticed.** Overall motion energy does not change when actions are
  shuffled in time. For position commands the check now also measures how far commands sit
  from the joints.
- **DROID split.** Almost every DROID episode has its own task text, so stratifying by task
  put {{B0:n_tune}} episodes in tuning and {{B0:n_heldout}} in held-out. Small tasks are now
  pooled. A rounding error in the threshold rule also made every DROID threshold stricter than
  the budget.

Severe recall on injected faults, first run and now:

| Check | First run | Now |
|---|---|---|
| motion_mismatch | {{A0:synthetic.motion_mismatch.pooled.severe.recall.value|.2f}} | {{A:synthetic.motion_mismatch.pooled.severe.recall.value|.2f}} |
| timing | {{A0:synthetic.timing.pooled.severe.recall.value|.2f}} | {{A:synthetic.timing.pooled.severe.recall.value|.2f}} |
| sensor | {{A0:synthetic.sensor.pooled.severe.recall.value|.2f}} | {{A:synthetic.sensor.pooled.severe.recall.value|.2f}} |

The code of the other checks did not change. Their numbers moved slightly because tasks
with an odd number of episodes now split at random.

## Failure strips

Real episodes that a check flagged, one per check where available. Red frames and shaded
spans are where the check fired. Whether each one is a real problem is not verified until the
hand labels are in.

{{strips:A}}

{{strips:B}}

## Runtime

Measured on a Windows laptop (AMD Ryzen, {{bench:A:decode.machine.cpu_count}} logical cores),
one run each, with the machine in normal use. Download time is not included.

| Stage | Set A | Set B |
|---|---|---|
| Decode every frame once, per-frame stats, low resolution cache | {{cache:A:decode_s|min}} | {{cache:B:decode_s|min}} |
| Fit, check every real and injected episode, evaluate, report | {{A:timings.total_s|min}} | {{B:timings.total_s|min}} |

Set A has {{cache:A:camera_frames}} camera frames. Before the first full run, `robocheck bench`
decoded a sample and estimated {{bench:A:decode.decode.0.est_full_decode_min|.1f}} min to
decode set A with stats at native resolution and
{{bench:A:decode.decode.1.est_full_decode_min|.1f}} min at {{cfg:cache.stats_width}} px wide.
The stats are computed at {{cfg:cache.stats_width}} px to keep the whole pipeline inside the
half-hour budget. The checks themselves use
{{A:timings.checks_busy_s|min}} of CPU time across workers for
{{A:timings.n_checked_injected|.0f}} injected and {{A:timings.n_checked_real|.0f}} real episodes.

## Limitations

- **The held-out split is not untouched.** The checks were revised twice after looking at
  held-out results (see "Changes after the first run"). Every fix was calibrated on tuning
  data only, but the decision to make it came from held-out numbers. A clean test needs data
  the checks have never been run on.
- **No hand labels yet.** The {{cfg:labeling.n_episodes}} episodes to label are drawn
  (`labels/aloha_static/sample.csv`) and the labeling tool works, but the label files are
  empty. Precision on real data, inverse-probability-weighted metrics and Cohen's kappa
  appear only after someone labels them. No labels were made up to fill the table.
- **Synthetic faults are my definitions.** Real failures will not look exactly like them, and
  injected precision is measured at an even mix of faulty and clean episodes.
- **Intervals are probably too narrow.** The bootstrap resamples episodes as if they were
  independent. Episodes recorded in the same session by the same operator are not.
- **DROID ground truth is thin.** Only {{vcount:B:confirmed=failure confirmed}} episodes are
  confirmed failures, so the idle check's precision and recall on set B have intervals that
  cover almost everything. The visual calls come from a single blind judge.
- **Thresholds do not transfer.** Set A is one lab and one robot. On set B, thresholds fitted
  on half the scenes flag {{B:ship.reject_rate_heldout.value|pct}} of the other half against a
  budget of {{cfg:eval.target_fpr|pct}} per check. New sites need their own tuning episodes.
- **Camera drift is off on set B**, and the timing check cannot measure camera sync on views
  where little of the robot moves.

## Reproduce

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[dev,label]"   # .venv\Scripts\python on Windows
python scripts/reproduce.py                          # tests, download, bench, run, sample, readme
python -m robocheck label --dataset aloha_static     # labeling tool; labels/aloha_static/*.csv
python -m robocheck.verify.droid sheets              # rebuild the blind DROID contact sheets
```

## Layout

```
checks.yaml              every setting and threshold
src/robocheck/data/      LeRobot v2/v3 loader, single-pass decode cache, benchmark
src/robocheck/checks/    the eight checks
src/robocheck/faults/    seeded fault injection
src/robocheck/eval/      metrics, bootstrap, IPW, kappa, slices, ship/no-ship
src/robocheck/labeling/  label sampling and the Streamlit labeling tool
src/robocheck/verify/    blind verification of DROID failure candidates
src/robocheck/report/    report folders, figures, README rendering
scripts/reproduce.py     every step behind this README
labels/                  hand labels (empty until labeled) and the DROID verification
```
