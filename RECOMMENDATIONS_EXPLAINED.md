# Why the Current Approach Falls Short, and What to Do Instead

This is a companion to [AUDIT_REPORT.md](AUDIT_REPORT.md). It assumes the 201/202 patient overlap is being fixed. 

Part A gives the background needed to follow the rest. Part B takes each problem in turn and covers:

- what the code does now;
- why that doesn't work, with the evidence;
- what to do instead;
- why the change addresses the cause;
- how you'll know it worked.

All numbers come from my independent re-run of the team's code. Code links point to the project files, none of which I changed.

---

# Part A — Background

## A1. The heartbeat on an ECG

Each heartbeat produces three main waves on an ECG:

| Wave | What the heart is doing | Typical timing relative to the R peak |
|---|---|---|
| **P wave** | The atria (upper chambers) are activated by the heart's natural pacemaker, the sinus node | about 120–250 ms before |
| **QRS complex** | The ventricles (lower chambers) are activated. This is the tall, sharp spike; its tallest point is the **R peak** | 0 ms (width ~80–120 ms) |
| **T wave** | The ventricles recover | about 150–400 ms after |

The **RR interval** is the time between one R peak and the next, i.e. the time between beats. In a normal ("sinus") rhythm, RR intervals are fairly regular.

## A2. The five beat classes the project uses

The project follows the **AAMI** standard, which groups the cardiologists' detailed beat labels into five classes:

| Class | What it is | How a cardiologist recognizes it | Difficulty for software |
|---|---|---|---|
| **N** (normal) | A beat starting from the sinus node. Also includes bundle-branch-block beats, which have a wide QRS but are "normal" for that patient | Regular timing, normal P wave before it | Easy, but it is 89% of all beats |
| **S** (supraventricular ectopic) | A beat triggered early by a spot in the atria (outside the sinus node) | **Comes early**, with an **abnormal or hidden P wave**. The QRS usually looks normal, because the ventricles are activated the normal way | **Hard.** The QRS looks like N, so you must rely on timing and the P wave |
| **V** (ventricular ectopic, "PVC") | A beat triggered from within the ventricles | **Wide, bizarre QRS**, no P wave before it, usually followed by a long pause | Easy. The shape is very different |
| **F** (fusion) | A normal beat and a V beat colliding | A QRS shape partway between N and V | Hard, and rare |
| **Q** (paced / unclassifiable) | Pacemaker beats or beats nobody could classify | — | Almost absent here, because paced recordings are excluded |

**Atrial fibrillation (AFib)** is a rhythm rather than a beat type. The atria quiver chaotically instead of contracting, so:

- there are **no proper P waves**;
- the ventricles are triggered at random times, so RR intervals are **irregularly irregular**;
- the QRS complexes look normal.

By convention, those beats are labelled **N**: they are conducted normally, and "premature" has no meaning when there is no regular rhythm to be premature against.

## A3. The dataset

The **MIT-BIH Arrhythmia Database** has 48 half-hour ECG recordings from 47 patients, recorded in Boston in 1975–79 at 360 samples per second. Two cardiologists independently labelled every beat, and they also marked rhythm episodes such as AFib or ventricular tachycardia (VT). It is the standard benchmark in this field.

The team uses the **DS1/DS2 split** from de Chazal et al. (2004): 22 recordings for training (DS1) and 22 for testing (DS2), chosen so that no recording appears in both. The point is to test on **people the model has never seen**, which is what matters for a real product. The alternative, testing on new beats from the same people, is much easier and gives inflated numbers.

## A4. The pipeline

```
raw ECG → cleaning.py → beats.py → classify.py → rhythm.py → report.py
          (filter)      (find R      (label each   (find AFib,   (Holter
                         peaks)       beat N/S/V/F) VT, etc.)     summary)
```

`classify.py` does the following for each beat:

1. Cuts a window from 250 ms before to 400 ms after the R peak.
2. Computes **36 numbers ("features")** describing it:
   - 7 **timing** features from the RR intervals around the beat;
   - 9 **shape** features (QRS height, width, similarity to the patient's typical beat, T-wave size);
   - 20 **raw waveform samples** around the QRS.
3. Passes those features to a **Random Forest**: 300 decision trees, each a flowchart of yes/no questions such as "is the RR before this beat less than 0.8× the average?". The trees vote on the label.

## A5. Two ideas the rest of this depends on

- **Patient-relative features.** Most of the team's features are measured *relative to the same patient's typical beat*. For example, they compare each RR interval with the patient's median RR, and each beat's shape with the patient's median beat. This is a sensible idea: a wide QRS is abnormal for most people but normal for someone with bundle branch block, so comparing each beat with the patient's own baseline makes the model less sensitive to differences between people. **It works as long as most of the patient's beats are normal.**
- **Memorization vs. generalization.** A model can do well by learning "what patient 209's S beats look like" rather than "what S beats look like". On those same patients, both give perfect scores. Only testing on new patients tells them apart.

---

# Part B — Each problem: why the current approach doesn't work, and what to do instead

## 1. How performance is measured

### What the code does now
`pipeline.evaluate_test_set()` ([pipeline.py:112-137](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/pipeline.py#L112-L137)) runs all 22 test recordings and **pools every beat into one list** (line 122). It then computes one sensitivity and one precision (PPV) per class (line 133, via [classify.py:244-261](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/classify.py#L244-L261)).

The model itself is trained once, on all of DS1, with fixed settings ([classify.py:218-222](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/classify.py#L218-L222)). Nothing evaluates it on unseen patients *within* the training data.

### Why that doesn't work

**(a) Pooling makes one patient look like many pieces of evidence.**
- Beats from the same person share that person's heart shape, electrode placement, noise and rhythm. They are not independent observations.
- Of the 1,837 S beats in the test set, **1,382 (75%) come from one patient, record 232.** The pooled "S sensitivity = 0.17" mostly says "the model failed on record 232". Excluding 232, the same model catches 67% of S beats.
- It is like surveying 22 people where one person answers 1,382 times.
- Treating beats as independent gives a false sense of precision. A standard calculation would put S sensitivity at 0.15–0.18. Resampling **patients** instead gives **0.03–0.78**: we genuinely don't know S performance to better than "somewhere between bad and decent".

**(b) There is nowhere to test ideas except the final test set.**
- Because the only evaluation is DS2, every time the team tries a new feature or setting and checks the result, DS2 is quietly being used for tuning.
- After enough rounds, DS2 performance stops being an honest estimate. This isn't an accusation; it is the natural outcome of having no other check.

**(c) Accuracy is dominated by the common class.**
- 89.0% of test beats are N, so a "model" that always answers N scores 89.0%.
- The team's 91.8% is only 2.8 points better. Accuracy cannot tell a useful classifier from a useless one here.

### What to do instead

1. **Patient-held-out cross-validation within DS1** for every design decision:
   - train on 21 DS1 patients, test on the 22nd, and repeat 22 times;
   - the tool already exists ([classify.py:229-233](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/classify.py#L229-L233) uses `GroupKFold`) but is only run in an optional mode the notebook never uses;
   - evaluate on DS2 **once**, at the end.
2. **Report per patient:** a table of results for each test recording.
3. **Confidence ranges from resampling patients, not beats.**
4. **Always show the "always N" baseline** next to accuracy, and lead with per-class sensitivity and PPV, plus macro-F1 (the average F1 across N, S, V, F, which weights rare classes equally).

### Why this fixes it

- Patient-held-out CV gives the team a second, honest test that they are *allowed* to look at as often as they like, so DS2 stays clean.
- It also measures the thing that matters, performance on new people. Beat-level checks on the same patients would score this model at 0.92 macro-F1, while patient-held-out CV scores it at 0.50; only the latter reflects reality.
- Per-patient tables and patient-level ranges show immediately when one recording is driving a number.

### How you'll know
- The DS1 cross-validation numbers and the final DS2 numbers land in roughly the same range.
- Every headline number comes with a range and a baseline.

---

## 2. Training on one kind of beat position, using another

### What the code does now
- **During training**, each beat's window is centred on the **cardiologist's annotation mark** ([classify.py:197-198](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/classify.py#L197-L198), `beats_from_annotations`).
- **During actual use**, there are no annotations. The window is centred on wherever **the beat detector** puts the peak ([pipeline.py:56-57](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/pipeline.py#L56-L57)).
- The detector snaps each beat to the largest *absolute* value of a heavily filtered copy of the signal ([beats.py:49-50](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/beats.py#L49-L50)).

### Why that doesn't work

**Many features read the signal at fixed time offsets from the window's centre:**
- `r_amp` reads the exact centre sample ([classify.py:159](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/classify.py#L159));
- the QRS features read ±60 ms around it ([classify.py:149-150](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/classify.py#L149-L150));
- the 20 `shape_xx` features read fixed points from −150 to +150 ms ([classify.py:171-176](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/classify.py#L171-L176)).

**If the centre moves, every one of those readings moves with it.**
- A 20 ms shift is 7 samples at 360 Hz. At that distance, `r_amp` is reading the down-slope of the QRS instead of its peak, and each `shape_xx` point is reading a different part of the waveform.
- The model has learned "N beats have values like *this* at these positions". When the positions shift, a normal beat produces values it never saw for N during training.

**How often the two centring methods disagree:**
- For most N beats they agree.
- For V beats, the detector often lands on the large *negative* part of the wide QRS rather than where the cardiologist marked: **22% of V beats in DS1 are more than 20 ms off.**
- Noisy or unusual normal beats also shift sometimes (2% of N beats). With 44,000 N beats in the test set, that is roughly 900 beats.

**Evidence.** Same model, same test patients:

| | False "V" on normal beats | False "F" on normal beats | V precision | F precision |
|---|---|---|---|---|
| Windows centred on cardiologist marks | 276 | 93 | 0.90 | 0.44 |
| Windows centred on detector peaks (real use) | **592** | **288** | **0.82** | **0.23** |

False V and F alarms more than double purely because of where the window is centred.

### What to do instead
In `build_dataset` ([classify.py:192-205](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/classify.py#L192-L205)):

1. Run the team's own beat detector on each **training** recording.
2. Match each detected beat to the nearest cardiologist mark within 150 ms. This is the same matching the evaluation already uses, `wfdb.processing.compare_annotations`.
3. Take the **label** from the cardiologist and the **position** from the detector.
4. Compute features from the detector positions.

### Why this fixes it
The model then learns from exactly the kind of windows it will see in use, including the detector's habit of landing on the negative part of V beats. The mismatch is removed at its source rather than compensated for.

### How you'll know
- End-to-end V precision moves from 0.82 back toward 0.90, and F precision from 0.23 toward 0.44.
- Record 117, which has no abnormal beats at all but currently gets 305 false V/F labels, becomes clean or close to it.

---

## 3. Two training paths producing different models under the same name

### What the code does now
There are two ways to train the model, and they don't do the same thing.

| | Notebook path (`pipeline.setup`) | Command-line path (`python classify.py`) |
|---|---|---|
| Lead used | MLII, chosen by name ([loader.py:42](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/loader.py#L42)) | **Channel 0, whatever it is** ([classify.py:55](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/classify.py#L55)) |
| Filter | `cleaning.clean`: 4th-order SOS | Stand-in 2nd-order filter ([classify.py:60-63](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/classify.py#L60-L63)) |
| How it switches | **Overwrites** classify's functions at runtime ([pipeline.py:33-37](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/pipeline.py#L33-L37)) | Uses its own |
| Scored on | Detected beats | Cardiologist-marked beats |
| Saves to | `beat_rf.joblib` | `beat_rf.joblib` (same file, [classify.py:303](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/classify.py#L303)) |

`pipeline.setup()` loads `beat_rf.joblib` if the file exists, without checking how it was made ([pipeline.py:39-40](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/pipeline.py#L39-L40)).

### Why that doesn't work
- **The lead difference is real.** "Channel 0" is MLII for most recordings, but for **record 114 it is V5**. V5 is a different lead that views the heart from a different angle, so the beats look different. The command-line model is therefore trained on the wrong view of one patient's heart.
- **The numbers differ.** I ran both. The command-line path reports accuracy 0.929, V precision 0.898 and F precision 0.435. The notebook reports 0.918, 0.818 and 0.227.
- **Results can be swapped without anyone noticing.** If any teammate has run the command line, the notebook may silently be using *that* model, and people could quote different "official" numbers.

### What to do instead
- Delete the stand-in functions in `classify.py` and import the real ones from `loader.py` and `cleaning.py`.
- Save the model with a small "label" recording:
  - the code version;
  - the training recordings;
  - the library versions;
  - the beat-position method.

  `pipeline.setup()` should refuse to load a model whose label doesn't match.
- Pin exact library versions in `requirements.txt`.

### Why this fixes it
With one training path, there is only one possible model for a given code version. The label check makes it impossible to evaluate a model built some other way by accident. Pinned versions mean a re-run next month gives the same answer. (I reproduced the notebook exactly today, but `wfdb` already warns that a function the team uses is deprecated.)

### How you'll know
The command line and the notebook give identical numbers.

---

## 4. Atrial fibrillation: normal beats get called S, and that stops AFib being detected

This is the largest single source of errors, and it is a chain of two problems.

### What the code does now

**Step 1, the classifier.** The main "is this beat early?" feature is

```
r1 = (RR interval before this beat) / (average of the previous 10 RR intervals)
```

computed at [classify.py:99-106](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/classify.py#L99-L106) and [classify.py:114](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/classify.py#L114). In a regular rhythm, normal beats give r1 ≈ 1.0, and an S beat, which arrives early, gives something like 0.6–0.8.

**Step 2, the AFib detector.** The detector in `rhythm.py` looks for stretches where the RR intervals are very irregular. It only uses intervals where **both beats were labelled N** by the classifier ([rhythm.py:70](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/rhythm.py#L70), applied at line 74):

```python
clean = np.array([lab[k] == 'N' and lab[k + 1] == 'N' for k in range(n - 1)])
```

The idea is reasonable: ectopic beats create artificial irregularity, so filtering them out avoids calling AFib whenever there are a few PVCs.

### Why that doesn't work

**Step 1 fails because in AFib, roughly half of all beats are "early".**
- RR intervals in AFib vary randomly by 20–40%. Many perfectly normal beats arrive after a short interval and get r1 ≈ 0.7. Inside AFib, the median interval before beats the model called S is 0.43–0.62 s, versus 0.61–0.82 s for beats it called N.
- The model has no way to know it is inside AFib. Nothing in the 36 features describes how irregular the surrounding rhythm is.
- S beats have normal-looking QRS shapes, so timing is the main S cue the model has. It sees "early beat, normal shape" and answers S.
- The training data barely covers this situation. DS1 contains only **two** AFib recordings (201 and 203), so the model has seen few examples of irregular-but-normal beats.

**Evidence:** **92% of all false S calls on the test set (1,149 of 1,253) are inside cardiologist-marked AFib or atrial flutter.**

**Step 2 fails because of Step 1. The detector throws away exactly the evidence it needs.**
- The beats labelled S are the ones that came early, i.e. the most irregular ones.
- The N–N filter removes both intervals touching each such beat: the short one before and the long one after.
- What's left is the *more regular* part of the AFib, so the irregularity score drops below the detector's threshold.

I measured this directly. Inside true AFib, the irregularity score the detector uses (nRMSSD, threshold 0.20) changes as follows:

| Record | Intervals the detector keeps | Irregularity, all intervals | Irregularity, kept intervals only |
|---|---|---|---|
| 210 | 69% | 0.264 | **0.183**, now below threshold |
| 219 | 57% | 0.255 | **0.196**, now below threshold |
| 221 | 57% | 0.391 | 0.288 |
| 222 | **31%** | 0.346 | 0.260, but too few intervals left to qualify |

Record 222 is the extreme case. The detector needs at least 16 usable intervals per 32-beat window and only keeps 31% of them, so it **finds no AFib at all** in a recording that is largely AFib and atrial flutter.

**Overall effect.** With the cardiologist's perfect labels, the AFib rules catch 58% of AFib time and 43 of 59 episodes. Through the real pipeline, that drops to **29% and 17 of 59**.

**Warning about the 201/202 fix.** Record 201 is one of only two AFib recordings in the training set.
- If you fix the overlap by removing 201 from training, this problem will likely get **worse**.
- When I removed 201, false S calls in record 202 rose from 29 to 453, and overall S precision fell from 0.19 to 0.12.
- Fixing the overlap is still correct. Just expect the numbers to drop, and treat this section as more urgent as a result.

### What to do instead

**(a) Detect AFib first, using timing only, without depending on beat labels.**
Irregularity is a property of the RR intervals themselves; it doesn't require knowing what each beat is. Two options:
- Run the AFib detector on all intervals, excluding only intervals touching beats confidently classified as **V**. V beats have a distinct shape, the model gets them right 95% of the time, and they don't depend on the timing cue that is failing here.
- Better, run AFib detection **before** beat classification.

**(b) Give the classifier rhythm context.** Add two features:
- **local irregularity:** how variable the ~16 surrounding RR intervals are;
- **inside detected AFib:** a 0/1 flag from step (a).

**(c) Apply the labelling convention.** Inside a detected AFib episode, a beat predicted S gets relabelled N.

### Why this fixes it

- **(a) breaks the chain.** The AFib detector no longer depends on the classifier's S mistakes, so those mistakes can't delete its evidence. It should then perform close to how it does with perfect labels.
- **(b) addresses the cause of the false S calls.** At present, "this beat is early" is the only story the model can tell about timing. With an irregularity feature, it can learn "early **within a chaotic rhythm** means nothing", which is exactly how a cardiologist reasons.
- **(c) isn't a hack.** It matches the definition the ground truth itself uses: in AFib there is no regular atrial rhythm for a beat to be premature against, so the cardiologists label these beats N.

**One risk to monitor:** if the AFib detector wrongly fires on a patient with frequent *real* S beats, rule (c) would hide those S beats. That is why AFib detector precision must be measured too.

### How you'll know
- False S calls in records 210, 219 and 222 (currently 264, 364 and 363) drop sharply.
- Overall S precision rises well above 0.20.
- Full-pipeline AFib detection approaches the perfect-label figures (58% of time, 43 of 59 episodes).

---

## 5. Record 232: when abnormal beats are the majority, they look normal

### What the code does now
Two "patient baselines" are computed from **all** of a recording's beats:
- the typical RR interval is the **median** of all RR intervals ([classify.py:108](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/classify.py#L108));
- the typical beat shape is the **median** of all beat windows ([classify.py:146](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/classify.py#L146)).

Several important features then compare each beat with those baselines:
- `r3_pre_over_record`, the RR interval divided by the median ([line 116](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/classify.py#L116));
- `corr_template` and `rmse_template`, the shape similarity to the median beat ([lines 164-165](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/classify.py#L164-L165)).

These are the model's #1, #2 and #3 most important features.

### Why that doesn't work

- **The median only represents "normal" if most beats are normal.** That holds for about 40 of the 44 recordings, which is why the design mostly works. In record 232, **78% of beats are S.**
- **So the median interval and median shape *are* the S beat.** Every S beat is compared against itself and scores as perfectly ordinary: r3 = 0.99 and shape similarity 0.99. The patient's true normal beats, which in 232 tend to follow long pauses, score as the *unusual* ones (r3 = 2.53).
- **The training data has never shown the model anything like this.** In DS1, S beats have a typical r3 of 0.63. As far as the forest knows, "S" means "about 60% of the usual interval". A beat with r3 = 0.99 and a typical shape is, to the model, N.

**Evidence:** of record 232's 1,382 S beats, the model labels **1,368 as N**. This one recording is 75% of all test S beats, so it single-handedly drags the headline S sensitivity down to 0.17.

### What to do instead

**(a) Make the baseline represent the underlying sinus rhythm, not the most common beat.**
- **RR baseline:** instead of the median RR, use something from the *longer* end of the distribution, such as the 75th–90th percentile, or the median of intervals that aren't immediately preceded by a short interval.
- **Shape baseline:** build the template only from beats that aren't premature.
- Add these as **new** features alongside the current ones, rather than replacing them, and let cross-validation decide.

**Why it fixes it:** a premature beat, by definition, comes *earlier* than the sinus rhythm would have produced a beat. Sinus intervals therefore sit at the longer end of a patient's RR distribution, however many premature beats there are. Measured against that, 232's S beats look premature again, which is what they are.

**(b) Add P-wave features.**
- **What the code does now:** no feature looks specifically at the P wave.
  - The shape features cover the QRS (±60 ms) and the T wave (+150 to +400 ms).
  - The 20 raw samples cover ±150 ms at coarse 15 ms spacing, which only clips the P wave (typically 120–250 ms before R).
  - The "baseline" is taken as the median of the first 50 ms of the window, −250 to −200 ms ([classify.py:143-144](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/classify.py#L143-L144)), and is **subtracted** from the beat. That region often contains part of the P wave, so P-wave information is partly *removed*.
- **Why that doesn't work:** an S beat's QRS usually looks normal, because once the ventricles are activated they behave normally. What makes it S happens *before* the QRS: the atria were triggered from an unusual spot, so the P wave is early, differently shaped, or buried in the preceding T wave. Without looking at the P wave, the model is trying to recognize S beats without the feature that defines them, which forces it to rely on timing alone. Timing alone fails in exactly the two cases that dominate the errors: AFib, where timing is chaotic, and record 232, where the baseline is wrong.
- **What to do:**
  - Measure the 120–250 ms window before the R peak: is there a P wave, what are its height and polarity, and does it match the patient's sinus P wave?
  - Measure the PR interval.
  - Take the baseline from a region less likely to contain the P wave, such as the flat segment just before the QRS.
- **Why it fixes it:** it gives the model the physiological feature that distinguishes S from N, and that feature works regardless of rhythm or baseline.

**(c) Train on more patients with S beats.**
- **Why the current data can't support this:** DS1's 944 S beats come from about 8 patients, and **three of them supply 66%** (record 209 alone supplies 41%). The model's idea of "an S beat" is essentially those three people's S beats.
- **What to do:** add recordings from the **MIT-BIH Supraventricular Arrhythmia Database** (78 recordings, rich in S beats) and/or the **INCART** database to training, while keeping MIT-BIH DS2 as the untouched test set. These need resampling to 360 Hz and a check that the leads are comparable.
- **Why it fixes it:** no feature design can teach the full range of S beats from three people. More patients is the real cure for S generalization.

**Caveat:** DS1 contains no patient like 232, so patient-held-out CV on DS1 cannot directly confirm fix (a). It will show whether the change *hurts* anything. The final DS2 check, or external data, will show whether it helps 232.

### How you'll know
- Record 232 S sensitivity rises from about 1%.
- S sensitivity in DS1 cross-validation rises without more false S.

---

## 6. The model memorizes patients

### What the code does now
The Random Forest is configured at [classify.py:211-215](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/classify.py#L211-L215):

```python
n_estimators=300, class_weight="balanced", min_samples_leaf=5, max_features="sqrt"
# no max_depth
```

- **No depth limit:** each tree can keep asking yes/no questions until a group ("leaf") is down to as few as 5 beats.
- **`class_weight="balanced"`:** rare classes count more, to compensate for imbalance. In the training data, each S beat counts **49×** as much as an N beat, each F beat **111×**, and each of the 8 Q beats **~5,700×**.
- The 20 raw waveform samples are included as features ([classify.py:170-176](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/classify.py#L170-L176)).

### Why that doesn't work

**Each patient's beats are easy to tell apart from everyone else's.**
- Amplitude, exact QRS shape and T-wave shape vary systematically by person.
- A forest given the same 36 features can identify **which patient** a beat came from with **99.5% accuracy** (chance is 4.5%).

**So with unlimited depth and tiny leaves, a tree can build a leaf that effectively means "patient 209's S beats".**
- It never needs to learn what S beats have in common across people.
- On the training patients this is perfect: about **100%** sensitivity for every class.
- On a new patient, the beat falls into leaves defined by other individuals' particulars.

**Balanced weighting amplifies this.**
- Each S beat from patient 209 counts 49×, and 41% of S beats are from 209. Fitting that one person's beats becomes very valuable to the trees.
- For F, **90% of training F beats come from one patient (208)**, each counting 111×. The model's concept of F is "208's fusion beats".

**Evidence: the same model, tested different ways:**

| Test | S sensitivity | F sensitivity |
|---|---|---|
| On its own training patients | 1.00 | 1.00 |
| On new beats from the *same* patients | 0.95 | 0.90 |
| On a patient left out of training (DS1 cross-validation) | **0.39** | **0.02** |
| On the DS2 test patients | 0.17 | 0.25 |

The drop between rows 2 and 3 is the memorization.

**Why oversampling or a fancier model won't help:**
- The model already scores ~100% on the classes it has seen. It isn't short of capacity or examples of those patients.
- Synthetic oversampling (e.g. SMOTE) creates new beats by blending existing ones from the *same* few patients, which gives the model *more* of those individuals to memorize.
- A deep neural network has more capacity to memorize, not less. Published deep models on this same split typically also struggle with S beats.

### What to do instead

1. **Simplify the trees, and choose the settings with patient-held-out CV.** Try `min_samples_leaf` of 50, 100 or 200 and `max_depth` of roughly 8–15, and pick by DS1 cross-validation macro-F1.
   - **Why it fixes it:** if every leaf must contain, say, 100 beats, a leaf can't be one patient's handful of S beats. It has to group beats from many patients, so the questions the tree asks must be about patterns those patients *share*.
2. **Weight patients equally.** Give each beat a weight of (class weight) ÷ (number of beats of that class from that patient).
   - **Why it fixes it:** currently patient 209 contributes 41% of the S signal. With equal patient weighting, each of the ~8 S patients contributes equally, so no single person defines the class.
3. **Remove the 20 raw waveform samples if cross-validation agrees.**
   - **Why it fixes it:** they are the features most specific to each patient, and the other features already capture the meaningful shape information. In my test, removing them didn't lower test performance (macro-F1 0.614 without vs 0.596 with). That was on DS2, so it must be confirmed with DS1 cross-validation before acting on it.
4. **Drop Q from training and from averaged metrics.**
   - **Why:** 8 training beats, each counting ~5,700×, is just noise with enormous influence. Standard practice when paced recordings are excluded is not to evaluate Q.

**About the F class:** with essentially one training patient (208) and one test patient (213), the problem is not the model. One person cannot teach a model what fusion beats look like in general, and one test person cannot measure it. Present F as "not enough data to evaluate" unless more F patients are added.

### How you'll know
- The gap between training performance and patient-held-out performance shrinks.
- Patient-held-out macro-F1 improves, or at least holds steady with a simpler model.

---

## 7. Noise causes false beats, false labels and false VT alarms

### What the code does now
- `cleaning.py` applies a frequency filter that keeps 0.5–40 Hz ([cleaning.py:4-7](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/cleaning.py#L4-L7)). This correctly removes slow baseline drift and 60 Hz electrical hum.
- The beat detector finds anything with QRS-like energy ([beats.py:8-12](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/beats.py#L8-L12)).
- Ventricular tachycardia is declared for any run of **3 or more consecutive beats labelled V** faster than 100 bpm ([rhythm.py:48-52](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/rhythm.py#L48-L52)).
- **Nothing anywhere checks whether the signal is clean enough to analyze.**

### Why that doesn't work

- **The filter can't remove motion artefact.** Electrode movement and muscle activity produce signals *in the same frequency range as the ECG*, so any filter that keeps the ECG also keeps the artefact.
- **The errors then cascade:**
  1. A burst of artefact has QRS-like energy, so the detector counts it as beats.
  2. Those fake "beats" come close together, so they look early, and they have odd shapes, so they look V or F.
  3. Three odd-shaped, fast fake beats in a row meet the VT definition.
  4. VT is the most alarming finding in a Holter report.
- **The classifier's output is all-or-nothing.** `model.predict` returns just a label. A beat that 51% of trees voted V counts exactly the same as one that 99% voted V, so uncertain beats can trigger VT.

**Evidence:** record **105** is a normal rhythm with a lot of noise. The pipeline produced **49 extra beats, 109 false F labels and 19 false VT episodes** there. Across the test set, only **13 of the pipeline's 36 VT alarms were real**. With the cardiologist's labels, the same VT rule is 17 of 17 correct, so the rule itself is fine and its inputs are the problem.

### What to do instead
1. **Add a signal-quality check.** Score each ~10-second segment, mark low-quality segments as "unanalyzable", and make no beat-class or rhythm calls there. Simple, well-established ways to score quality:
   - run two different beat detectors (the team's and `wfdb.processing.xqrs`) and check how well they agree;
   - check whether the two ECG leads agree on where beats are.
2. **Require confidence for VT.** Use `predict_proba` and only count a beat toward a VT run if, say, ≥70% of trees voted V.

### Why this fixes it
- **Quality gating:** real heartbeats are seen by both detectors and both leads, but artefact usually isn't. Disagreement is a reliable noise flag, and excluding flagged segments removes the bad input at the start instead of trying to classify it.
- **Confidence threshold:** a VT alarm then requires three beats the model is genuinely sure about, which filters out runs built from ambiguous, noise-driven beats.

### How you'll know
- Record 105 has close to zero VT episodes.
- VT precision rises well above 13 of 36.
- Real VT detection (currently 13 of 21) holds steady.

---

## 8. Rhythm outputs that are reported but never checked

### What the code does now
- `rhythm.py` produces seven kinds of episode: AFib, VT, bigeminy, trigeminy, bradycardia, tachycardia and pause.
- The evaluation scores only **four** of them ([pipeline.py:117](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/pipeline.py#L117)):
  ```python
  for k in ['AFIB', 'VT', 'B', 'T']
  ```
- The report shows all seven ([report.py:26-31](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/report.py#L26-L31)).
- Scoring measures how much *time* overlaps with the cardiologist's episodes ([pipeline.py:127-128](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/pipeline.py#L127-L128)), not how many episodes were caught.

### Why that doesn't work

- **Unchecked outputs reach the report.** Bradycardia, tachycardia and pauses are shown to the reader with no evidence they're right. For example, the pipeline reports 27 bradycardia episodes in record 113 and 116 pauses in record 232. Some may be real (232 does have long pauses), but nobody has checked.
- **Time-overlap scoring hides what clinicians care about.**
  - A 4-second VT episode barely registers in "percent of time", so missing it costs almost nothing in the score.
  - Time scoring also ignores fragmentation. In the showcase record, one cardiologist episode can appear as several detected episodes; the report lists 17 AFib episodes and 50 VT episodes, against 21 VT episodes annotated.
  - A clinician reading a Holter report cares whether each episode was caught and how many alarms were false.
- **The heart-rate bug.** The heart rate used for bradycardia and tachycardia is a 10-beat moving average with `mode='same'` ([rhythm.py:85](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/rhythm.py#L85)). That setting pads the start and end with zeros, which pulls the average interval down and the heart rate up: a steady 75 bpm reads as **150, 125, 107…** bpm at both ends of every recording.

### What to do instead
1. **Score every output.** The ground truth already exists:
   - pauses are RR intervals over 2 s between the cardiologist's beats;
   - bradycardia and tachycardia can be computed from the true beat times;
   - MIT-BIH also marks sinus bradycardia ("SBR") episodes.

   Anything that can't be validated should come out of the report or be clearly labelled experimental.
2. **Add episode-level scoring** alongside time scoring: what fraction of true episodes were caught, and what fraction of detected episodes were real. This follows the AAMI EC57 standard.
3. **Fix the edge bug:** use `mode='valid'` and line up the indices. `report.py` already does it this way, so the two disagree now.
4. **Tune rhythm thresholds on DS1 only, and record that you did.** The helper `score_record` ([rhythm.py:105-113](../DBBH-Medtronic-Incubator/DBBH-Medtronic-Incubator%202/rhythm.py#L105-L113)) suggests the thresholds were tuned against cardiologist labels, but on which recordings isn't recorded.

### Why this fixes it
Every number in the report would then have a measured accuracy behind it. Episode scoring reflects how a clinician would judge the output, and the edge fix removes a source of false tachycardia.

---

## 9. The showcase example uses a training recording

### What the code does now
Notebook cell 4 runs `pipeline.analyze_record('203')` and displays its Holter report. Record 203 is in **DS1, the training set**.

### Why that doesn't work
The beat classifier has already seen this patient's labelled beats, so the example report is partly the model reciting what it was taught. Anyone reading the notebook will naturally assume it shows performance on new data.

### What to do instead
Use a DS2 recording, and label it as a test recording.

---

# Summary: the order to do this in

| Order | Change | The current flaw it addresses | Expected impact | Confidence |
|---|---|---|---|---|
| 1 | Patient-held-out CV; per-patient reporting; patient-level ranges; baseline | One pooled number; no way to test ideas without touching the test set; accuracy dominated by N | Makes every other result trustworthy | Certain |
| 2 | Train on detector beat positions | Model sees differently centred windows in use than in training | V/F false alarms roughly halved | High (measured both ends) |
| 3 | One training path, model labels, pinned versions | Two different models can share one filename | Consistent, reproducible numbers | Certain |
| 4 | Label-independent AFib detection, irregularity feature, S→N inside AFib | Classifier calls irregular AFib beats S; AFib detector then discards that evidence | Most false S removed; AFib detection near perfect-label level | High for false S; moderate for AFib |
| 5 | Sinus-based baselines, P-wave features, more S patients | "Normal" baseline is wrong when ectopy dominates; no P-wave information; S learned from ~3 people | Better S detection, especially cases like 232 | Moderate |
| 6 | Simpler trees, equal patient weighting, drop raw samples and Q | Trees memorize individual patients | Smaller gap between seen and unseen patients | Moderate |
| 7 | Signal-quality gating; confidence threshold for VT | Noise becomes fake beats, then false V, then false VT | Far fewer false VT alarms | High |
| 8 | Score all rhythm outputs; episode scoring; fix edge bug | Unchecked numbers in the report | Every reported number validated | Certain |
| 9 | Demo on a test recording | Showcase is partly in-sample | Honest demonstration | Certain |
