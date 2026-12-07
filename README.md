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
every frame (at 320 px wide), so a burst of a few black or frozen frames is
not averaged away. Low resolution frames at 10 per second feed only the
camera drift embeddings, the idle check's scene comparison and the failure strips.

## Evaluation design

- **Two datasets, reported separately.** Set A (aloha_static) is the controlled benchmark:
  350 episodes, 0.97 h of robot time, with injected faults. Set B
  (droid_100) answers what the checks find on messy in-the-wild data: 100
  episodes, 0.60 h. The camera drift check is off on set B, because every DROID
  episode is recorded in a different scene and a camera has no usual view to drift from.
- **Split.** Episodes are split 50% tune and the rest held out,
  stratified by task. Baselines and thresholds come from the tune split; every reported metric
  comes from the held-out split.
- **Thresholds.** Each check gets the smallest threshold that flags at most
  2% of the real tune episodes. That is a budget on how much good data
  each check may throw away, which is what a delivery pipeline has to control.
- **Injected faults.** Fourteen fault types at three strengths, each injected into
  60 held-out episodes sampled per fault and strength, with
  seeded locations logged to `injections.jsonl`. Positives are the injected copies, negatives the
  same episodes before injection, so precision here is at an even mix by construction. Recall
  per strength is the number to read.
- **Intervals.** 95% percentile bootstrap intervals over
  2000 resamples of whole episodes (an injected copy is resampled
  together with its original), never of frames.
- **Hand labels.** A score-weighted sample of 100 episodes is drawn
  for blind labeling, with 30 labeled by a second person for Cohen's
  kappa. Because flagged episodes are oversampled, precision and recall on the labels are
  reported with inverse-probability weights next to the raw values.

Fault strengths, from `checks.yaml`:

| Fault | Target check | mild | medium | severe |
|---|---|---|---|---|
| black | blank | duration_s 0.06 | duration_s 0.5 | duration_s 3.0 |
| frozen | frozen | duration_s 0.3 | duration_s 1.0 | duration_s 3.0 |
| blur | blur | sigma_native_px 1.5, fraction 0.5 | sigma_native_px 3.0, fraction 0.5 | sigma_native_px 6.0, fraction 0.5 |
| actions_zeroed | motion_mismatch | fraction 0.1 | fraction 0.4 | fraction 1.0 |
| actions_shuffled | motion_mismatch | fraction 0.1 | fraction 0.4 | fraction 1.0 |
| timestamp_gap | timing | dropped_frames 1 | dropped_frames 5 | dropped_frames 25 |
| camera_desync | timing | offset_s 0.3 | offset_s 0.8 | offset_s 1.5 |
| camera_shift | camera_drift | translate 0.03, rotate_deg 1.0 | translate 0.08, rotate_deg 3.0 | translate 0.15, rotate_deg 8.0, zoom 1.1 |
| camera_swap | camera_drift | pair wrist_wrist | pair static_static | pair static_wrist |
| truncation | idle | keep_fraction 0.8 | keep_fraction 0.5 | keep_fraction 0.2 |
| sensor_nan | sensor | samples 1 | samples 5 | samples 25 |
| sensor_spike | sensor | count 1, amplitude_iqr 1.0 | count 3, amplitude_iqr 3.0 | count 10, amplitude_iqr 10.0 |
| sensor_flatline | sensor | duration_s 0.5 | duration_s 1.5 | duration_s 4.0 |
| sensor_clip | sensor | range_fraction 0.03 | range_fraction 0.1 | range_fraction 0.25 |

## Results, set A: aloha_static

ALOHA static bimanual teleoperation, 6 tasks. Controlled benchmark (set A): synthetic faults are injected here.

### Thresholds

| Check | Default | Tuned | Rule | Tune-split flag rate |
|---|---|---|---|---|
| blank | 0 | 0 | clean_fpr | 0.000 |
| frozen | 0.3 | 0.02 | clean_fpr | 0.017 |
| blur | 0.1 | 0.11 | clean_fpr | 0.017 |
| motion_mismatch | 0.1 | 0.1 | clean_fpr | 0.011 |
| timing | 0.05 | 1.335e-05 | clean_fpr | 0.011 |
| camera_drift | 4 | 5.569 | clean_fpr | 0.017 |
| idle | 0.6 | 0.3334 | clean_fpr | 0.017 |
| sensor | 1 | 1.333 | clean_fpr | 0.017 |


### Injected faults, held-out split

| Check | Faults | mild recall | medium recall | severe recall | Precision (all) | F1 (all) | Clean FPR |
|---|---|---|---|---|---|---|---|
| blank | black | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| frozen | frozen | 0.78 [0.68, 0.88] | 0.77 [0.65, 0.87] | 1.00 [1.00, 1.00] | 0.99 [0.98, 1.00] | 0.92 [0.88, 0.95] | 0.01 [0.00, 0.02] |
| blur | blur | 0.42 [0.30, 0.55] | 0.82 [0.72, 0.92] | 1.00 [1.00, 1.00] | 0.99 [0.96, 1.00] | 0.85 [0.81, 0.88] | 0.02 [0.00, 0.04] |
| motion_mismatch | actions_zeroed, actions_shuffled | 0.26 [0.18, 0.34] | 0.75 [0.68, 0.82] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.80 [0.77, 0.83] | 0.00 [0.00, 0.00] |
| timing | timestamp_gap, camera_desync | 0.54 [0.47, 0.62] | 0.65 [0.57, 0.73] | 0.77 [0.69, 0.83] | 0.99 [0.97, 1.00] | 0.79 [0.75, 0.82] | 0.02 [0.00, 0.04] |
| camera_drift | camera_shift, camera_swap | 0.68 [0.60, 0.76] | 0.82 [0.76, 0.89] | 0.91 [0.86, 0.96] | 0.99 [0.97, 1.00] | 0.89 [0.86, 0.91] | 0.03 [0.01, 0.05] |
| idle | truncation | 0.23 [0.13, 0.33] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.98 [0.95, 1.00] | 0.85 [0.81, 0.88] | 0.02 [0.00, 0.05] |
| sensor | sensor_nan, sensor_spike, sensor_flatline, sensor_clip | 0.29 [0.24, 0.34] | 0.58 [0.52, 0.64] | 0.86 [0.82, 0.91] | 1.00 [0.99, 1.00] | 0.73 [0.70, 0.76] | 0.01 [0.00, 0.02] |


![pr_curves.png](docs/figures/A/pr_curves.png)

By fault. Each cell is the target check's recall, then the share caught by any check.

| Fault | Target check | mild | medium | severe |
|---|---|---|---|---|
| black | blank | 1.00 [1.00, 1.00] / any: 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] / any: 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] / any: 1.00 [1.00, 1.00] |
| frozen | frozen | 0.78 [0.68, 0.88] / any: 0.82 [0.72, 0.90] | 0.77 [0.65, 0.87] / any: 0.78 [0.67, 0.88] | 1.00 [1.00, 1.00] / any: 1.00 [1.00, 1.00] |
| blur | blur | 0.42 [0.30, 0.55] / any: 0.45 [0.33, 0.58] | 0.82 [0.72, 0.92] / any: 0.82 [0.72, 0.92] | 1.00 [1.00, 1.00] / any: 1.00 [1.00, 1.00] |
| actions_zeroed | motion_mismatch | 0.50 [0.38, 0.62] / any: 0.92 [0.85, 0.98] | 1.00 [1.00, 1.00] / any: 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] / any: 1.00 [1.00, 1.00] |
| actions_shuffled | motion_mismatch | 0.02 [0.00, 0.05] / any: 0.33 [0.22, 0.45] | 0.50 [0.38, 0.62] / any: 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] / any: 1.00 [1.00, 1.00] |
| timestamp_gap | timing | 1.00 [1.00, 1.00] / any: 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] / any: 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] / any: 1.00 [1.00, 1.00] |
| camera_desync | timing | 0.08 [0.02, 0.15] / any: 0.98 [0.95, 1.00] | 0.30 [0.18, 0.42] / any: 1.00 [1.00, 1.00] | 0.53 [0.40, 0.65] / any: 1.00 [1.00, 1.00] |
| camera_shift | camera_drift | 0.37 [0.25, 0.48] / any: 0.45 [0.33, 0.57] | 0.65 [0.52, 0.77] / any: 0.67 [0.53, 0.78] | 0.82 [0.72, 0.92] / any: 0.88 [0.80, 0.97] |
| camera_swap | camera_drift | 1.00 [1.00, 1.00] / any: 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] / any: 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] / any: 1.00 [1.00, 1.00] |
| truncation | idle | 0.23 [0.13, 0.33] / any: 0.52 [0.38, 0.65] | 1.00 [1.00, 1.00] / any: 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] / any: 1.00 [1.00, 1.00] |
| sensor_nan | sensor | 1.00 [1.00, 1.00] / any: 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] / any: 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] / any: 1.00 [1.00, 1.00] |
| sensor_spike | sensor | 0.02 [0.00, 0.05] / any: 0.10 [0.03, 0.18] | 0.30 [0.18, 0.42] / any: 0.53 [0.42, 0.65] | 0.83 [0.73, 0.92] / any: 0.85 [0.75, 0.93] |
| sensor_flatline | sensor | 0.02 [0.00, 0.05] / any: 0.12 [0.03, 0.20] | 0.58 [0.45, 0.70] / any: 0.60 [0.47, 0.72] | 0.87 [0.77, 0.95] / any: 0.90 [0.82, 0.97] |
| sensor_clip | sensor | 0.12 [0.05, 0.20] / any: 0.22 [0.12, 0.32] | 0.43 [0.32, 0.55] / any: 0.50 [0.38, 0.63] | 0.75 [0.63, 0.85] / any: 0.78 [0.67, 0.88] |


What this shows:

- Faults that break a signal outright are caught at every strength: black frames, timestamp
  gaps, swapped cameras and NaNs. Every severe fault is caught by some check at least
  78% of the time (the lowest is
  clipped sensor readings).
- The differences between checks are in the mild column. Mild blur
  (0.42), mild truncation
  (0.23), mild sensor faults
  (0.29) and mildly shuffled actions
  (0.02) mostly
  pass. At the 2% budget these faults are as small as the variation
  between clean episodes.
- Camera desync is caught by its target check only
  0.53 of the time at severe
  strength. Some check catches it 100%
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
0.25 below its overall value with the interval clear of it, or a false
positive rate well above it). The full breakdown by camera, task and episode length is in
`reports/aloha_static/slices.csv`.

| Check | Strength | Metric | Slice | n | Slice value [95% CI] | All episodes |
|---|---|---|---|---|---|---|
| timing | severe | recall | fault_camera = cam_low | 15 | 0.00 [0.00, 0.00] | 0.77 |
| timing | severe | recall | fault_camera = cam_right_wrist | 13 | 0.00 [0.00, 0.00] | 0.77 |
| blur | medium | recall | fault_camera = cam_right_wrist | 13 | 0.15 [0.00, 0.38] | 0.82 |
| camera_drift | severe | recall | fault_camera = cam_left_wrist | 13 | 0.46 [0.23, 0.69] | 0.91 |
| camera_drift | medium | recall | task = Pick up a piece of paper towel and place it on the spilled liquid. | 18 | 0.56 [0.33, 0.78] | 0.82 |
| camera_drift | medium | recall | fault_camera = cam_low | 16 | 0.56 [0.31, 0.81] | 0.82 |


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

| Check | Episodes checked | Flag rate, all | Flag rate, held-out |
|---|---|---|---|
| blank | 350 | 0% [0, 0] | 0% [0, 0] |
| frozen | 350 | 1% [0, 3] | 1% [0, 3] |
| blur | 350 | 1% [0, 3] | 1% [0, 3] |
| motion_mismatch | 350 | 1% [0, 1] | 0% [0, 0] |
| timing | 350 | 1% [0, 3] | 2% [0, 4] |
| camera_drift | 350 | 2% [1, 4] | 2% [1, 5] |
| idle | 350 | 2% [1, 4] | 3% [1, 6] |
| sensor | 350 | 1% [0, 2] | 1% [0, 2] |


### Ship / no-ship

- Episodes: 350 (0.97 h of robot time)
- Combined reject rate, all checks (an episode counts once): 10% [7, 13], 34 episodes, 0.09 h (9.2% of hours)
- Same, held-out split only: 10% [6, 14]
- Per-check flag rates added up: 10.3% (the gap to the combined rate is episodes flagged by more than one check)

| Check | Episodes flagged | Only reason | Hours flagged |
|---|---|---|---|
| idle | 8 | 8 | 0.027 |
| camera_drift | 7 | 7 | 0.018 |
| blur | 5 | 3 | 0.011 |
| frozen | 5 | 4 | 0.012 |
| timing | 5 | 4 | 0.012 |
| sensor | 4 | 4 | 0.011 |
| motion_mismatch | 2 | 2 | 0.004 |
| blank | 0 | 0 | 0.000 |


Every check flags at most 2% of clean tuning episodes, yet together
they reject 10% of set A (34
episodes, 0.09 of 0.97 hours). The checks mostly
flag different episodes, so per-check budgets add up. A pipeline that has to keep a fixed
share of the data needs one budget for the union, not one per check.

Verdict: **no-ship as an automatic filter, ship as a review queue.** Recall on injected faults
is good enough to be useful, but nobody has yet checked whether the real episodes it rejects
are actually bad. Until the hand labels give a real-data precision, every flagged episode
should go to a person with its failure strip, and nothing should be deleted on a flag alone.

### Hand-labeled set

_No hand labels yet (100 episodes sampled). Run the labeling tool, then `robocheck run` again._


To label: `python -m robocheck label --dataset aloha_static` opens a Streamlit tool that shows
each sampled episode without its scores, flags or stratum. A second labeler uses the same tool
on the overlap episodes.

## Results, set B: droid_100

DROID 100 episode sample, in-the-wild scenes. Real-data test set (set B).

### Thresholds and real episodes

| Check | Default | Tuned | Rule | Tune-split flag rate |
|---|---|---|---|---|
| blank | 0 | 0 | clean_fpr | 0.020 |
| frozen | 0.3 | 0.06667 | clean_fpr | 0.000 |
| blur | 0.1 | 0.1317 | clean_fpr | 0.020 |
| motion_mismatch | 0.1 | 0.07895 | clean_fpr | 0.020 |
| timing | 0.05 | 0.06401 | clean_fpr | 0.020 |
| idle | 0.6 | 0.6633 | clean_fpr | 0.020 |
| sensor | 1 | 0 | clean_fpr | 0.000 |


| Check | Episodes checked | Flag rate, all | Flag rate, held-out |
|---|---|---|---|
| blank | 100 | 1% [0, 3] | 0% [0, 0] |
| frozen | 100 | 0% [0, 0] | 0% [0, 0] |
| blur | 100 | 5% [1, 10] | 8% [2, 16] |
| motion_mismatch | 100 | 4% [1, 8] | 6% [0, 14] |
| timing | 100 | 7% [2, 13] | 12% [4, 22] |
| idle | 100 | 4% [1, 8] | 6% [0, 14] |
| sensor | 100 | 2% [0, 5] | 4% [0, 10] |


With the same 2% budget per check, fitted on 50 tuning
episodes, the checks flag 26% of the 50
held-out episodes. Every DROID episode is a different scene, so half the scenes say little
about the other half. What the flags are:

- **Timing:** every flag comes from the camera sync test, mostly on the exterior cameras. No
  data is missing or out of order. The estimated lags are over a second and some sit at the
  edge of the 2.0 s search range, which looks like noisy estimates
  on the exterior views rather than real desync. The flag on the wrist camera (the timing strip
  below) is the more plausible real desync. None of these is verified.
- **Idle:** the flagged held-out episodes include confirmed failures (very short episodes in
  which the arm barely moves). The reference table below scores this check.
- **Blur, motion mismatch, sensor:** unverified. Most blur flags are on the second exterior
  camera, and the sensor flags are a few spike samples on a joint.

### Do the checks find failed attempts?

The community audit lists 19 episodes whose `next.reward` never
reaches one (DROID sets it to one on the final step of a successful demo). That is a claim,
not ground truth, so each one was checked:

- **Reward.** Read from the data parquet (`python -m robocheck.verify.droid sheets`).
- **Blind visual check.** The 19 candidates were mixed with
   19 randomly chosen reward-one episodes as controls, shuffled, and
   rendered as contact sheets showing only a code, the task text and frames from two cameras.
   Each sheet was judged success, failure or unclear, and the calls were committed to
   [`visual_judgments.csv`](labels/droid_100/visual_judgments.csv) before the key was opened.
- **Unblinding.** An episode counts as a failure only when the reward and the blind call
   agree.

Of the 19 candidates, **4
are confirmed failures**, 4 look like successes
(disputed), and 11 are unclear from the frames.
None of the controls was judged a failure (0 of
19). The confirmed ones are the rows marked `failure confirmed`:

| episode_index | raw_outcome | reward_flag | visual | confirmed | note |
|---|---|---|---|---|---|
| 0 | reward 1 (demo) | 1 | success | success confirmed | marker ends up in the pot |
| 3 | reward 1 (demo) | 1 | success | success confirmed | the bag of chips ends up in the sink |
| 5 | reward never 1 | 0 | failure | failure confirmed | no task text; gripper reaches the green cube but the cube stays on the table and the arm moves on to the bowl |
| 9 | reward never 1 | 0 | success | disputed | no task text; yellow block lifted and placed into a white box |
| 11 | reward 1 (demo) | 1 | success | success confirmed | glass placed in the dishwasher rack |
| 12 | reward 1 (demo) | 1 | success | success confirmed | lid ends up on the pot |
| 17 | reward 1 (demo) | 1 | success | success confirmed | no task text; cloth picked up from the bed and placed on the table |
| 18 | reward never 1 | 0 | unclear | unclear | no task text; towel lifted off a chair and end state not visible |
| 23 | reward 1 (demo) | 1 | unclear | unclear | switch position at the end is not readable at this resolution |
| 24 | reward 1 (demo) | 1 | unclear | unclear | tissue carried to the bins but some tissue is still on the counter at the end |
| 41 | reward never 1 | 0 | failure | failure confirmed | no task text; gripper nudges a marker but never picks it up |
| 42 | reward 1 (demo) | 1 | unclear | unclear | no task text; remote moved on a cushion and goal unknown |
| 44 | reward 1 (demo) | 1 | unclear | unclear | no task text; colored blocks rearranged in a tray |
| 47 | reward never 1 | 0 | unclear | unclear | no task text; cup with a marker lifted and still held over the book at the end |
| 48 | reward never 1 | 0 | unclear | unclear | no task text; spoon moved on a tray and goal unknown |
| 49 | reward never 1 | 0 | unclear | unclear | no task text; cups and cans rearranged and one can ends on its side |
| 51 | reward 1 (demo) | 1 | unclear | unclear | no task text; metal object grasped near the sink and end state unclear |
| 55 | reward never 1 | 0 | unclear | unclear | no task text; striped cloth lifted and still held at the end |
| 59 | reward never 1 | 0 | unclear | unclear | no task text; knob of a small red drawer grasped and end state unclear |
| 61 | reward never 1 | 0 | failure | failure confirmed | no task text; 3.3 s long and the arm barely moves |
| 62 | reward 1 (demo) | 1 | unclear | unclear | no task text; long episode with a zip bag and a box |
| 65 | reward never 1 | 0 | unclear | unclear | no task text; wooden spoon lifted off the stove and end state unclear |
| 67 | reward never 1 | 0 | unclear | unclear | no task text; toy microwave door handled and end state unclear |
| 69 | reward 1 (demo) | 1 | success | success confirmed | orange objects picked from the pullout table and carried to the desk |
| 71 | reward 1 (demo) | 1 | success | success confirmed | white item moved and the blue and white item ends on the left heap |
| 75 | reward 1 (demo) | 1 | success | success confirmed | cup moved to the right |
| 76 | reward never 1 | 0 | success | disputed | no task text; plastic bag picked up and moved across the table |
| 77 | reward 1 (demo) | 1 | success | success confirmed | drawer open at the start and closed at the end |
| 78 | reward 1 (demo) | 1 | unclear | unclear | no task text; gripper works around a cup and a bowl with no clear end state |
| 79 | reward never 1 | 0 | failure | failure confirmed | no task text; 0.9 s long and nothing moves in either view |
| 82 | reward never 1 | 0 | unclear | unclear | no task text; cardboard box lid opened and closed again |
| 83 | reward never 1 | 0 | success | disputed | no task text; yellow star placed in the green bowl |
| 84 | reward 1 (demo) | 1 | unclear | unclear | no task text; long episode handling cutlery in a tray |
| 85 | reward never 1 | 0 | unclear | unclear | no task text; red pepper grasped and set down again and goal unknown |
| 86 | reward never 1 | 0 | success | disputed | no task text; toaster lever pressed and the toaster light comes on |
| 87 | reward never 1 | 0 | unclear | unclear | no task text; item taken from a drawer unit and end state unclear |
| 95 | reward 1 (demo) | 1 | unclear | unclear | no task text; letter tiles pushed around the table |
| 96 | reward 1 (demo) | 1 | success | success confirmed | marker ends up in the clear cup |

Idle check against the verified outcomes (positives are confirmed failures, negatives are
episodes whose reward reaches one, minus any the blind check disputed):

| Check | Episodes | Positives | Flagged | Precision | Recall | F1 | Source |
|---|---|---|---|---|---|---|---|
| idle | 76 | 4 | 3 | 0.67 [0.00, 1.00] | 0.50 [0.00, 1.00] | 0.57 [0.00, 1.00] | reward + blind visual; reward only |


### Ship / no-ship

- Episodes: 100 (0.60 h of robot time)
- Combined reject rate, all checks (an episode counts once): 16% [9, 24], 16 episodes, 0.07 h (12.4% of hours)
- Same, held-out split only: 26% [14, 38]
- Per-check flag rates added up: 23.0% (the gap to the combined rate is episodes flagged by more than one check)

| Check | Episodes flagged | Only reason | Hours flagged |
|---|---|---|---|
| timing | 7 | 5 | 0.036 |
| blur | 5 | 3 | 0.019 |
| idle | 4 | 1 | 0.010 |
| motion_mismatch | 4 | 2 | 0.013 |
| sensor | 2 | 1 | 0.020 |
| blank | 1 | 0 | 0.007 |
| frozen | 0 | 0 | 0.000 |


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
  1.75 s, which hid gaps and desyncs. The sync tolerance is now
  fitted per camera, so a noisy view no longer sets the threshold for the others.
- **Shuffled actions went unnoticed.** Overall motion energy does not change when actions are
  shuffled in time. For position commands the check now also measures how far commands sit
  from the joints.
- **DROID split.** Almost every DROID episode has its own task text, so stratifying by task
  put 27 episodes in tuning and 73 in held-out. Small tasks are now
  pooled. A rounding error in the threshold rule also made every DROID threshold stricter than
  the budget.

Severe recall on injected faults, first run and now:

| Check | First run | Now |
|---|---|---|
| motion_mismatch | 0.54 | 1.00 |
| timing | 0.14 | 0.77 |
| sensor | 0.01 | 0.86 |

The code of the other checks did not change. Their numbers moved slightly because tasks
with an odd number of episodes now split at random.

## Failure strips

Real episodes that a check flagged, one per check where available. Red frames and shaded
spans are where the check fired. Whether each one is a real problem is not verified until the
hand labels are in.

**timing**, `aloha_static_vinh_cup/000016` (real episode, task: Pick up the platic cup with the right arm, then pop its lid open with the left arm.)

![strip_1_timing.png](docs/figures/A/strip_1_timing.png)

**frozen**, `aloha_static_cups_open/000034` (real episode, task: Pick up the plastic cup and open its lid.)

![strip_2_frozen.png](docs/figures/A/strip_2_frozen.png)

**camera_drift**, `aloha_static_battery/000030` (real episode, task: Place the battery into the slot of the remote controller.)

![strip_3_camera_drift.png](docs/figures/A/strip_3_camera_drift.png)

**sensor**, `aloha_static_towel/000017` (real episode, task: Pick up a piece of paper towel and place it on the spilled liquid.)

![strip_4_sensor.png](docs/figures/A/strip_4_sensor.png)

**motion_mismatch**, `aloha_static_screw_driver/000040` (real episode, task: Pick up the screwdriver with the right arm, hand it over to the left arm then place it into the cup.)

![strip_5_motion_mismatch.png](docs/figures/A/strip_5_motion_mismatch.png)


**sensor**, `droid_100/000087` (real episode, task: (no task text))

![strip_1_sensor.png](docs/figures/B/strip_1_sensor.png)

**blank**, `droid_100/000053` (real episode, task: Pick up the computer mouse and put it in the microwave)

![strip_2_blank.png](docs/figures/B/strip_2_blank.png)

**timing**, `droid_100/000083` (real episode, task: (no task text))

![strip_3_timing.png](docs/figures/B/strip_3_timing.png)

**blur**, `droid_100/000088` (real episode, task: (no task text))

![strip_4_blur.png](docs/figures/B/strip_4_blur.png)

**motion_mismatch**, `droid_100/000061` (real episode, task: (no task text))

![strip_5_motion_mismatch.png](docs/figures/B/strip_5_motion_mismatch.png)


## Runtime

Measured on a Windows laptop (AMD Ryzen, 16 logical cores),
one run each, with the machine in normal use. Download time is not included.

| Stage | Set A | Set B |
|---|---|---|
| Decode every frame once, per-frame stats, low resolution cache | 6.6 min | 1.2 min |
| Fit, check every real and injected episode, evaluate, report | 4.7 min | 0.5 min |

Set A has 699600 camera frames. Before the first full run, `robocheck bench`
decoded a sample and estimated 27.6 min to
decode set A with stats at native resolution and
8.7 min at 320 px wide.
The stats are computed at 320 px to keep the whole pipeline inside the
half-hour budget. The checks themselves use
32.0 min of CPU time across workers for
2520 injected and 350 real episodes.

## Limitations

- **The held-out split is not untouched.** The checks were revised twice after looking at
  held-out results (see "Changes after the first run"). Every fix was calibrated on tuning
  data only, but the decision to make it came from held-out numbers. A clean test needs data
  the checks have never been run on.
- **No hand labels yet.** The 100 episodes to label are drawn
  (`labels/aloha_static/sample.csv`) and the labeling tool works, but the label files are
  empty. Precision on real data, inverse-probability-weighted metrics and Cohen's kappa
  appear only after someone labels them. No labels were made up to fill the table.
- **Synthetic faults are my definitions.** Real failures will not look exactly like them, and
  injected precision is measured at an even mix of faulty and clean episodes.
- **Intervals are probably too narrow.** The bootstrap resamples episodes as if they were
  independent. Episodes recorded in the same session by the same operator are not.
- **DROID ground truth is thin.** Only 4 episodes are
  confirmed failures, so the idle check's precision and recall on set B have intervals that
  cover almost everything. The visual calls come from a single blind judge.
- **Thresholds do not transfer.** Set A is one lab and one robot. On set B, thresholds fitted
  on half the scenes flag 26% of the other half against a
  budget of 2% per check. New sites need their own tuning episodes.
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
