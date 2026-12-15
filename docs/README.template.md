# robocheck

## Findings

Automated quality checks for robot episode data in LeRobot format, evaluated against injected
faults and against outside reports. What the evaluation found:

- **The idle score agrees with an outside report of bad episodes, but the threshold hid
  them.** On set C,
  a public SO-100 dataset run once with the checks frozen, the idle score ranks the
  {{community:C:idle:n_reported}} episodes that a Hugging Face user had reported as false
  starts or no-motion recordings as its {{community:C:idle:n_top}} highest. Yet the idle
  check flagged {{community:C:idle:n_flagged_check}} of them:
  {{community:C:idle:n_tune}} sit in the tuning half, which the threshold rule assumes is
  clean, so the threshold rose to the highest score the check can give. Other checks flagged
  {{community:C:idle:n_flagged_any}}, for other reasons.
- **Small per-check budgets add up.** Each check may flag
  {{cfg:eval.target_fpr|pct}} of clean tuning episodes, yet together they reject
  {{A:ship.reject_rate_all.value|pct}} of set A, because the checks mostly flag different
  episodes.
- **Thresholds do not carry over between scenes.** Fitted on {{B:n_tune}} DROID episodes,
  each recorded in its own scene, the checks flag {{B:ship.reject_rate_heldout.value|pct}} of
  the other {{B:n_heldout}} against the same budget.
- **Mild faults mostly pass.** On set A the median injected fault is caught by its target
  check {{faultrecall:A:severe:median|pct}} of the time at severe strength and
  {{faultrecall:A:mild:median|pct}} at mild. At mild strength
  {{faultrecall:A:mild:n_below_half}} of {{faultrecall:A:mild:n}} faults are caught less than
  half the time, against {{faultrecall:A:severe:n_below_half}} at severe.

Every number in this file is written by `robocheck readme` from the report folders that
`python scripts/reproduce.py` produces and from the label files. Nothing is typed by hand
except the prose.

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

- **Three datasets, reported separately.** Set A ({{A:dataset}}) is the controlled benchmark:
  {{A:n_episodes}} episodes, {{A:hours_total|.2f}} h of robot time, with injected faults. Set B
  ({{B:dataset}}) answers what the checks find on messy in-the-wild data: {{B:n_episodes}}
  episodes, {{B:hours_total|.2f}} h. The camera drift check is off on set B, because every DROID
  episode is recorded in a different scene and a camera has no usual view to drift from. Set C
  ({{C:dataset}}, {{C:n_episodes}} episodes, a different robot) is the clean test: it was run
  once with the checks frozen, after all the changes made while looking at set A.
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
  gaps, swapped cameras and NaNs. Every severe fault except camera desync (covered below) is
  caught by some check at least {{A:detected_by_any.sensor_clip.severe.any_check.value|pct}}
  of the time (the lowest is clipped sensor readings).
- The differences between checks are in the mild column. Mild blur
  ({{A:synthetic.blur.pooled.mild.recall.value|.2f}}), mild truncation
  ({{A:synthetic.idle.pooled.mild.recall.value|.2f}}), mild sensor faults
  ({{A:synthetic.sensor.pooled.mild.recall.value|.2f}}) and mildly shuffled actions
  ({{A:synthetic.motion_mismatch.by_fault.actions_shuffled.mild.recall.value|.2f}}) mostly
  pass. At the {{cfg:eval.target_fpr|pct}} budget these faults are as small as the variation
  between clean episodes.
- Camera desync is now injected as a shift: the late camera shows what it saw a fixed
  offset earlier, and the episode is trimmed so that no frame is held or repeated (see the
  camera desync table below). For the other faults, the "any" value is what matters for a
  filter and the target value says whether the reason given is right.
- Precision on injected faults is high for every check, but that is at an even mix of faulty
  and clean episodes by construction. Real faults are rarer, so real precision will be lower.
  Only the hand labels can measure it.

### Camera desync: which check catches it

Share of injected desync episodes flagged by each check (held-out split). Blank, blur and
sensor flag at most a few percent of them and are left out.

| Strength | Offset | timing (target) | camera_drift | idle | motion_mismatch | frozen | Any check |
|---|---|---|---|---|---|---|---|
| mild | {{cfg:faults.camera_desync.mild.offset_s}} s | {{A:detected_by_any.camera_desync.mild.by_check.timing|.2f}} | {{A:detected_by_any.camera_desync.mild.by_check.camera_drift|.2f}} | {{A:detected_by_any.camera_desync.mild.by_check.idle|.2f}} | {{A:detected_by_any.camera_desync.mild.by_check.motion_mismatch|.2f}} | {{A:detected_by_any.camera_desync.mild.by_check.frozen|.2f}} | {{A:detected_by_any.camera_desync.mild.any_check.value|.2f}} |
| medium | {{cfg:faults.camera_desync.medium.offset_s}} s | {{A:detected_by_any.camera_desync.medium.by_check.timing|.2f}} | {{A:detected_by_any.camera_desync.medium.by_check.camera_drift|.2f}} | {{A:detected_by_any.camera_desync.medium.by_check.idle|.2f}} | {{A:detected_by_any.camera_desync.medium.by_check.motion_mismatch|.2f}} | {{A:detected_by_any.camera_desync.medium.by_check.frozen|.2f}} | {{A:detected_by_any.camera_desync.medium.any_check.value|.2f}} |
| severe | {{cfg:faults.camera_desync.severe.offset_s}} s | {{A:detected_by_any.camera_desync.severe.by_check.timing|.2f}} | {{A:detected_by_any.camera_desync.severe.by_check.camera_drift|.2f}} | {{A:detected_by_any.camera_desync.severe.by_check.idle|.2f}} | {{A:detected_by_any.camera_desync.severe.by_check.motion_mismatch|.2f}} | {{A:detected_by_any.camera_desync.severe.by_check.frozen|.2f}} | {{A:detected_by_any.camera_desync.severe.any_check.value|.2f}} |

The frozen check barely fires now that no frame is held. The timing check is the only one that
measures the lag itself, and it is the number to trust here. The camera drift and idle flags
come from the trimming, not from the lag. Each camera keeps the {{cfg:cache.thumbs_per_episode}}
thumbnails cached at decode time, and the trim drops the first or the last of them (more on
short episodes), which moves the camera's average view. The trimmed episode is also shorter and shows less change between
its first and last frames. A real late camera would not lose a thumbnail, so those flags would
not happen in the wild. Timing recall is low, and the next section shows why: on two of the
four cameras the sync test is effectively off.

### Why the sync test is off on two cameras

For each camera, the timing check finds the lag at which image motion best matches joint speed,
searching up to {{fitted:A:timing.sync_search_s|.1f}} s either way. A camera's tolerance is
the {{cfg:checks.timing.sync_quantile}}th percentile of the lags it shows on clean tuning
episodes, leaving out estimates whose correlation is below
{{fitted:A:timing.sync_min_corr|.1f}}. Every clean estimate:

{{figure:A:sync_lags.png}}

- On `cam_high` and `cam_left_wrist` every kept estimate stays close to zero, so the
  tolerances are {{fitted:A:timing.sync_tolerance_s.cam_high|.2f}} s and
  {{fitted:A:timing.sync_tolerance_s.cam_left_wrist|.2f}} s.
- On `cam_low`, {{fitted:A:timing.sync_summary.cam_low.n_used_at_edge}} of the
  {{fitted:A:timing.sync_summary.cam_low.n_used}} kept estimates
  ({{fitted:A:timing.sync_summary.cam_low.frac_used_at_edge|pct}}) sit at the edge of the
  search range and more are spread toward it, almost all on the negative side: the image
  would be moving well before the joints. A clean recording does not have a camera that far
  ahead, so these are not real lags. The search has locked onto the wrong correlation peak,
  likely because this view's image motion follows the joints only loosely: its median
  correlation is {{fitted:A:timing.sync_summary.cam_low.median_corr|.2f}}, against
  {{fitted:A:timing.sync_summary.cam_high.median_corr|.2f}} on `cam_high`. The wrong
  estimates are not weak (median correlation at the edge
  {{fitted:A:timing.sync_summary.cam_low.median_corr_at_edge|.2f}}), so the minimum
  correlation filter keeps them.
- On `cam_right_wrist` the estimates are clean except for
  {{fitted:A:timing.sync_summary.cam_right_wrist.n_used_at_edge}} at the edge
  ({{fitted:A:timing.sync_summary.cam_right_wrist.frac_used_at_edge|pct}} of kept estimates).

A high percentile lets through only the very top of the distribution, so a handful of edge
estimates is enough to set the tolerance to the whole search range. On both cameras the
tolerance is {{fitted:A:timing.sync_tolerance_s.cam_low|.1f}} s, and no injected lag can
exceed it. Dropping estimates at the search edge before taking the percentile, or using a
robust spread instead of a high percentile, would likely fix this. Neither was applied,
because the checks are frozen at `frozen-v1` for the clean test.

### What averages hide

Slices where a check that looks fine overall does much worse (recall at least
{{cfg:eval.callout_gap}} below its overall value with the interval clear of it, or a false
positive rate well above it). The full breakdown by camera, task and episode length is in
`reports/{{A:dataset}}/slices.csv`.

{{table:A:callouts}}

The timing check misses every severe desync on `cam_low` and `cam_right_wrist`, for the reason
in the previous section. Medium blur on the right wrist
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

> **Provisional.** The blind visual calls in this section are pending review by the author.
> Until that review, the confirmed and disputed counts below may change.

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
are confirmed failures (provisional)**, {{vcount:B:reward_flag=0,confirmed=disputed}} look like successes
(disputed), and {{vcount:B:reward_flag=0,confirmed=unclear}} are unclear from the frames.
None of the controls was judged a failure ({{vcount:B:reward_flag=1,visual=failure}} of
{{vcount:B:reward_flag=1}}). The confirmed ones are the rows marked `failure confirmed`:

{{verification:B}}

Idle check against the verified outcomes (provisional, like the calls it rests on; positives
are confirmed failures, negatives are episodes whose reward reaches one, minus any the blind
check disputed):

{{table:B:reference}}

### Ship / no-ship

{{table:B:ship}}

## Clean test, set C: {{C:dataset}}

{{C:description}}

Set A's held-out numbers stopped being a clean test once the checks were revised after
looking at them. Set C is the clean test. Before it was downloaded, the check code,
`checks.yaml` and the threshold rule were tagged `frozen-v1`. Set C was then run once at that
tag, and nothing was changed afterwards. The tag also holds set C's entry in `checks.yaml`,
which lists only its repos and a description: no overrides and no disabled checks.

Frozen does not mean set A's thresholds are reused. Set C is a different robot with different
joints and cameras, so per-channel and per-camera baselines cannot carry over. The same rule
fits them on set C's own tuning half, exactly as for sets A and B. What is frozen is every line
of code and every setting. The results below are the first and only run.

{{C:n_episodes}} episodes ({{C:ship.hours_total|.2f}} h), split {{C:n_tune}} tune / {{C:n_heldout}}
held-out.

### Thresholds

{{table:C:thresholds}}

### Injected faults, held-out split

{{table:C:synthetic}}

{{figure:C:pr_curves.png}}

{{table:C:by_fault}}

What carried over to a new robot, with nothing retuned by hand:

- Black frames, timestamp gaps, NaNs and zeroed actions are caught at every strength, as on
  set A. Frozen frames, shuffled actions and the other sensor faults go from partly caught at
  mild to nearly always caught at severe.
- Camera desync works far better than on set A: the timing check catches
  {{C:synthetic.timing.by_fault.camera_desync.mild.recall.value|.2f}},
  {{C:synthetic.timing.by_fault.camera_desync.medium.recall.value|.2f}} and
  {{C:synthetic.timing.by_fault.camera_desync.severe.recall.value|.2f}} of mild, medium and
  severe desyncs. Both SO-100 cameras give clean lag estimates (no kept estimate at the
  search edge), so the tolerances stay at
  {{fitted:C:timing.sync_tolerance_s.top|.2f}} s and
  {{fitted:C:timing.sync_tolerance_s.wrist|.2f}} s. That supports the explanation given for
  set A: the timing check works when the lag estimates are clean.

What broke:

- **The idle check never fires.** Recall is zero at every strength, and the tuned threshold
  ({{C:thresholds.idle.tuned|.2f}}) is the highest score the check can give, so nothing can
  exceed it. The threshold rule assumes the tuning half is clean, and on set C it is not: it
  holds episodes that had already been reported as false starts or as having no motion (see
  "Checked against outside reports" below).
- **Camera shifts are missed.** The camera drift threshold is
  {{C:thresholds.camera_drift.tuned|.1f}}, against {{A:thresholds.camera_drift.tuned|.1f}} on
  set A. The tuning episodes with the highest drift scores are two of the reported no-motion
  recordings (`svla_so100_sorting/000023` and `svla_so100_sorting/000008`), so the threshold
  rose until only large changes stand out: a swapped camera, and some severe shifts of the
  `top` camera. Shifts of the wrist camera are never caught:

{{slices:C:camera_drift:fault_camera}}

- **Blur on the wrist camera is invisible.** The blur check catches every injected blur on
  `top` and none on `wrist`:

{{slices:C:blur:fault_camera}}

  The wrist camera's frames are already soft and vary a lot. Its baseline log Laplacian
  variance is {{fitted:C:blur.wrist.median_log_lapvar|.2f}} with a spread of
  {{fitted:C:blur.wrist.scale|.2f}}, against {{fitted:C:blur.top.median_log_lapvar|.2f}}
  and {{fitted:C:blur.top.scale|.2f}} for `top`. Injected blur does not push a wrist frame
  {{cfg:checks.blur.z_max}} robust standard deviations below that baseline.
- **Timing raises false alarms.** On held-out clean episodes the timing check flags
  {{C:synthetic.timing.pooled.all.fpr.value|pct}}, above the
  {{cfg:eval.target_fpr|pct}} budget. Almost every clean timing score is effectively zero,
  so the threshold landed at {{C:thresholds.timing.tuned|.2g}} s, and tiny residues that
  grow with episode length (likely rounding in the stored timestamps) now cross it. These are
  the timing flags on real episodes:

{{top:C:timing:6}}

  The top rows are flagged for a camera lag just past the minimum tolerance. The rest have
  scores that are zero in practice.

### What averages hide

{{table:C:callouts}}

### Real episodes

{{table:C:real}}

### Ship / no-ship

{{table:C:ship}}

The checks would reject {{C:ship.reject_rate_all.value|pct}} of set C.

### Checked against outside reports

About a month before this run, Hugging Face user
[`maxmccutcheon59`](https://huggingface.co/maxmccutcheon59) reported
{{community:C:idle:n_reported}} episodes of these datasets on their discussion pages, as false
starts in `svla_so100_stacking` and as episodes with no motion in `svla_so100_sorting`, found
with their own checker, robolint. Credit for finding these episodes goes to them. robocheck
never saw the reports: they were saved to
[`labels/so100/community_reports.csv`](labels/so100/community_reports.csv) after the frozen
run, and the comparison below is computed from that file and the run's scores.

{{communitytable:C:idle}}

- **The idle score matches the reports {{community:C:idle:n_top}} for
  {{community:C:idle:n_reported}}.** The reported episodes are the
  {{community:C:idle:n_reported}} highest idle scores in set C, each at least
  {{community:C:idle:min_reported_score|.4f}}, and no other episode scores above
  {{community:C:idle:max_other_score|.2f}}.
- **The idle threshold flagged {{community:C:idle:n_flagged_check}} of them.**
  {{community:C:idle:n_tune}} of the {{community:C:idle:n_reported}} sit in the tuning half.
  The threshold rule treats every tuning episode as clean, so it put the threshold at
  {{community:C:idle:threshold|.2f}}, the highest score the check can give, and nothing can
  exceed that. The reported episodes in the held-out half were missed for the same reason.
- **Other checks flagged {{community:C:idle:n_flagged_any}} of them,** each for its own
  reason, as the last column shows, and {{community:C:idle:n_not_flagged}} were flagged by
  nothing. In the held-out half, {{community:C:idle:n_flagged_any_heldout}} of
  {{community:C:idle:n_heldout}} was flagged. The motion mismatch strip for
  `svla_so100_stacking/000055` below shows why that check fired: the joint readings stay at
  zero while a person's hand moves the cubes.

The lesson from the clean test is about calibration, not about any single check. The
threshold rule assumes the tuning half is clean, and a public dataset is not. A few broken
recordings in the tuning half, ones that the idle score itself ranks as the worst in the set,
were enough to switch off the idle check and blunt camera drift. The fix is to clean the tuning half before fitting (for example, drop episodes with no
joint motion or with almost no frames, which no check needs to learn from), or to fit
thresholds with a rule that a few outliers cannot move. Neither was applied: the checks stay
at `frozen-v1`, and these are the results of the one run.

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

Recall on injected faults by strength, first run and now (held-out split):

| Check | Mild, first run | Mild, now | Medium, first run | Medium, now | Severe, first run | Severe, now |
|---|---|---|---|---|---|---|
| motion_mismatch | {{A0:synthetic.motion_mismatch.pooled.mild.recall.value|.2f}} | {{A:synthetic.motion_mismatch.pooled.mild.recall.value|.2f}} | {{A0:synthetic.motion_mismatch.pooled.medium.recall.value|.2f}} | {{A:synthetic.motion_mismatch.pooled.medium.recall.value|.2f}} | {{A0:synthetic.motion_mismatch.pooled.severe.recall.value|.2f}} | {{A:synthetic.motion_mismatch.pooled.severe.recall.value|.2f}} |
| timing, timestamp gaps | {{A0:synthetic.timing.by_fault.timestamp_gap.mild.recall.value|.2f}} | {{A:synthetic.timing.by_fault.timestamp_gap.mild.recall.value|.2f}} | {{A0:synthetic.timing.by_fault.timestamp_gap.medium.recall.value|.2f}} | {{A:synthetic.timing.by_fault.timestamp_gap.medium.recall.value|.2f}} | {{A0:synthetic.timing.by_fault.timestamp_gap.severe.recall.value|.2f}} | {{A:synthetic.timing.by_fault.timestamp_gap.severe.recall.value|.2f}} |
| sensor | {{A0:synthetic.sensor.pooled.mild.recall.value|.2f}} | {{A:synthetic.sensor.pooled.mild.recall.value|.2f}} | {{A0:synthetic.sensor.pooled.medium.recall.value|.2f}} | {{A:synthetic.sensor.pooled.medium.recall.value|.2f}} | {{A0:synthetic.sensor.pooled.severe.recall.value|.2f}} | {{A:synthetic.sensor.pooled.severe.recall.value|.2f}} |

Camera desync is left out of this table because its injection changed after the first
run (see "Camera desync: which check catches it" under set A), so the two runs did not test
the same fault.

The code of the other checks did not change. Their numbers moved slightly because tasks
with an odd number of episodes now split at random.

Before the clean test, the camera desync fault was changed to a shift (see under set A) and
the timing check started recording every lag estimate it sees during tuning, for the figure
in "Why the sync test is off on two cameras". Neither changes any check score: every real
episode score and flag on sets A and B is the same as before these changes.

## Failure strips

Real episodes that a check flagged, one per check where available. Red frames and shaded
spans are where the check fired. Whether each one is a real problem is not verified until the
hand labels are in.

{{strips:A}}

{{strips:B}}

{{strips:C}}

## Runtime

Measured on a Windows laptop (AMD Ryzen, {{bench:A:decode.machine.cpu_count}} logical cores),
one run each, with the machine in normal use. Download time is not included.

| Stage | Set A | Set B | Set C |
|---|---|---|---|
| Decode every frame once, per-frame stats, low resolution cache | {{cache:A:decode_s|min}} | {{cache:B:decode_s|min}} | {{cache:C:decode_s|min}} |
| Fit, check every real and injected episode, evaluate, report | {{A:timings.total_s|min}} | {{B:timings.total_s|min}} | {{C:timings.total_s - timings.cache_s|min}} |

Set A has {{cache:A:camera_frames}} camera frames. Before the first full run, `robocheck bench`
decoded a sample and estimated {{bench:A:decode.decode.0.est_full_decode_min|.1f}} min to
decode set A with stats at native resolution and
{{bench:A:decode.decode.1.est_full_decode_min|.1f}} min at {{cfg:cache.stats_width}} px wide.
The stats are computed at {{cfg:cache.stats_width}} px to keep the whole pipeline inside the
half-hour budget. The checks themselves use
{{A:timings.checks_busy_s|min}} of CPU time across workers for
{{A:timings.n_checked_injected|.0f}} injected and {{A:timings.n_checked_real|.0f}} real episodes.

## Limitations

- **Set A's held-out split is not untouched.** The checks were revised after looking at
  held-out results (see "Changes after the first run"). Every fix was calibrated on tuning
  data only, but the decision to make it came from held-out numbers. Set C is the clean test
  for that reason, and it was run once with the checks frozen.
- **The threshold rule trusts the tuning half.** Thresholds are set so that at most
  {{cfg:eval.target_fpr|pct}} of tuning episodes are flagged, which assumes those episodes are
  clean. On set C a few broken recordings in the tuning half switched off the idle check and
  raised the camera drift threshold. Nothing screens the tuning half today.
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
  cover almost everything. The blind visual calls are provisional, pending review by the
  author.
- **Thresholds do not transfer.** Set A is one lab and one robot. On set B, thresholds fitted
  on half the scenes flag {{B:ship.reject_rate_heldout.value|pct}} of the other half against a
  budget of {{cfg:eval.target_fpr|pct}} per check. New sites need their own tuning episodes.
- **Camera drift is off on set B.** On two of set A's cameras the timing check's sync tolerance
  covers the whole search range, so it cannot catch a desync there (see "Why the sync test is
  off on two cameras").
- **The desync injection trims the episode.** It drops cached thumbnails and shortens the
  episode, which makes the camera drift and idle checks fire on some desyncs for reasons a
  real late camera would not cause. Only the timing column measures the lag.

## Reproduce

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[dev,label]"   # .venv\Scripts\python on Windows
python scripts/reproduce.py                          # tests, download, bench, run, sample, clean, readme
git checkout frozen-v1 && python scripts/reproduce.py clean   # the clean test exactly as it was run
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
docs/first_run/          results of the first full run, before the checks were revised
docs/frozen_v1/          results of the one clean-test run on set C, as written by that run
```
