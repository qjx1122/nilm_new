# V3 power foundation screen v1 — research only

Directories contain only difference configurations. Data/prepared features/reference
assets are reused read-only from an existing `pm01`; outputs go under `outputs_v3`,
never under `exp`. No copy of V1/V2/V3 runtime. Common code lives in
`scripts/v3_power_screen_models.py` and `scripts/run_v3_power_screen.py`.

## Why redesign

Evidence and boundaries (full context in REPORT_TEST):

| Pipeline link | Established evidence | Design response |
|---|---|---|
| loading/scaling | configured multipliers confirmed; scored bus/truth reproduced | reuse SHA-bound prepared rows, don't invent scale fixes |
| measurement/alignment | bus instantaneous, mean is not a same-point bound; user accepts three discrepancies | no bus-mean upper clipping or containment gate; no dropping exceptions, no timestamp search |
| features | available bus context may not determine load amplitude uniquely | compare linear/nonlinear/local partition/kernel/energy/hurdle mechanisms on exactly the same inputs; no promise of identifiability |
| state vs power | high F1 only establishes timing, not amplitude or cumulative bias | separate power estimator, no hard multiplication by original state |
| objective | cap-normalized point loss differs from per-user cumulative bias | include explicit train-only daily-mean constraints; report both SAE and point errors |
| fit/generalization | B1 train63/63, date-val56/63, held4/9 | do not default to deeper training; compare cross-group foundations |
| selection | outer data already viewed development screen | select per outer by inner group OOF only; new independent data still needed for final qualification |
| deployment | original state can use power threshold/fusion | never replace state power/reference with new power; this runner exports research power only, not an integrated production bundle |

Potential causes such as feature insufficiency, calendar shortcuts or domain-dependent
background are hypotheses, not established causal conclusions. No model can be
promised to reach the threshold merely by changing its architecture.

## Six untuned foundations

| Directory | Mechanism | Fixed starting settings / objective |
|---|---|---|
| baseline | original V3 selected formal state and power trace | no refit, original thresholds/policies |
| candidate_01 | standardized direct Ridge | alpha1; linear shrinkage control |
| candidate_02 | direct histogram GBDT | 100 iterations/31 leaves; point MSE; common-feature B1-family control, **not** a repeat of the old exact B1 reproduction |
| candidate_03 | ExtraTrees | 200 trees/leaf10; randomized nonlinear partitions |
| candidate_04 | RBF approximate kernel + Ridge | 128 Nyström components/gamma.1/alpha1; smooth interactions |
| candidate_05 | linear point + daily energy objective | alpha1; equal contribution of point MSE and complete train-day mean error; no held calibration |
| candidate_06 | independent probabilistic hurdle | train-only on classifier and on-amplitude GBDT, soft product; never feeds/retrains original state |

Six configurations are not six independent scientific hypotheses: C01/C05 share a
linear function class but differ in objective; C02/C06 share tree machinery but
change conditional factorization. This is disclosed, not marketed as six proven
improvements. Hurdle may amplify probability/amplitude error and lose off-state
standby; daily constraints may improve SAE while harming shape. Compare before tuning.

All use the same 11 original bus-only columns (C2_COLUMNS), preserving the ALREADY cap-normalized power columns from the original
prepared `data["X"]` (not physical `bus`). They are never divided by cap a second time. No IDs, held labels, original predicted-state features, data87
changes or label-derived held statistics are introduced. New StandardScaler/kernel
fit occurs strictly inside each training role. Original cap policy is reused unchanged
from the frozen reference and is not re-estimated on held labels. Equal user total
weights; no label-conditioned sampling except C06's declared train-only on head.
C05 adds equal-user complete-day rows with equal total point/day objective weight.
Prediction is nonnegative, not upper-clipped to bus. Current bin remains the existing
15min bin: no added lookahead beyond the original scoring semantics; this is not
an instantaneous zero-latency deployment claim.

## Protocol / no tuning until improvement

1. `--dry-run`: verify old protocol/environment/raw/reference/prepared SHA, complete
   user/role/label coverage, physical group exclusion, finite inputs, positive cap,
   nonnegative target, two hurdle training classes, train complete days per user.
   Write original state F1, per-user/split target distributions and inner feature
   out-of-training-range fractions. No estimator import/fit, no new prepare/B1.
   Quantile/range shifts are described, not automatically cherry-picked away.
2. Review baseline: an existing state F1 failure is disclosed, never converted to
   success by freezing. In current foundation this remains 8/9; users must not
   treat that package as the historical 11/11 package. A different baseline state
   asset requires a new compatible formal reference, not a trace swap.
3. Explicit `--allow-fits`: freeze configs/code/old input fingerprints via plan.
   Each outer train group is held out in turn for inner OOF. Each candidate gets
   one fixed configuration, no grids/seeds/gains/early stopping validation scans.
   Lowest equal-user inner macro SAE wins; tie candidate ID. Write choice before
   any outer candidate predictions. Train split only; date-val excluded from
   selection and no outer labels enter fit. Other outer candidate scores are
   descriptive and must not be used to pick a new global winner.
4. 8 groups => 384 model fit calls, 448 estimator fits (hurdle has two estimators),
   zero state fits. ExtraTrees's 200 trees count as one estimator fit. Reference
   loads read original numeric inputs but never load model pickles. No results
   overwrite/resume; preserve failed output, do not repeatedly retry seeds.
5. Clear basic improvement requires **all**: macro SAE at least20% below original,
   net>=2 additional SAE-pass users, retain original pass users, >=75% groups not
   worse, worst SAE not worse, and no worse than Ridge in macroSAE/pass count.
   Absolute all-user SAE success is reported separately and does not waive these
   improvement tests. If clear improvement fails: stop, no fine tuning.
6. State traces/meta/manifest are copied byte-for-byte and originals reverified.
   This proves research isolation/preserved trace, **not** production entry-point
   replay equivalence. A future deployable sidecar must return original pred_state,
   probability/state-power untouched and must pass actual inference replay before
   deployment. Current runner exports no replacement deployment model or model
   pickle. F1>=.85/SAE<=.30 remain per-user. deployment_qualified=false always.

See docs/V3_DUAL_ADAPTER_GUIDE.md §23 for commands and evidence collection.

## New independent foundation: `full64_energy/experiment.json`

This directory uses `experiment.json`, not another six-screen `config.json`, so
existing screen source/config locks remain unchanged. It is **not** tuning the
failed six candidates. Full design and commands: guide §24.

Primary is fixed in advance: relative-energy tree boosting with train-user DRO.
All original 64 features, order, scaled numeric matrices and row roles are reused.
Original scaler was fitted on the original outer training side; there is no inner
model selection in this fixed-primary experiment, so no outer scaler is passed
into an inner fit. No user ID/predicted or true state/new measurement feature is
added to inference inputs. `target_component_count` remains original config input.

The existing full64 B1 predictions are reused, **not refitted**. Original selected
power remains the true improvement baseline. Eight groups require only 8 new
primary model fits, each up to100 depth3 trees; no state fits. All reused B1 keys,
truth/cap and nonnegative finite predictions are checked before any primary fit.
Source/environment/raw/reference/prepared and representation audit are SHA-bound.

### Actual new mechanism (not restoration of old features)

For training user g let normalized target be y=P/cap and
m_g=max(mean_train(y),.02). Risk_g is

`mean((prediction-y)^2)/m_g^2`
`+ mean(prediction-y)^2/m_g^2`
`+ mean_complete_train_days(day_mean(prediction-y)^2)/m_g^2`.

The first term emphasizes relative amplitude rather than allowing high normalized
loads to dominate; the second penalizes whole-user signed cumulative bias; the
third penalizes day-to-day cancellation. Every train point is retained for the
first two terms. Complete-day membership uses only timestamps; partial days are
not removed from point/user objectives. Day normalization uses user m_g, not each
day's near-zero label sum. No automatic extension/imputation of missing days.

Users initially have equal risk weight. After each stage, exponentiated-gradient
DRO raises weights for high train-risk users (step.05, risk clipped10, logweight
spread clipped5). New trees fit the exact joint-loss gradient using a positive
point-curvature proxy. Fixed training-only backtracking (.1 halved, max12 trials)
accepts only nonincreasing current-weight objective; projection to nonnegative
power is applied at every stage in both fit and predict. Group weights change
between stages, so risks across iterations are not one fixed monotone objective.
All optimizer constants are frozen starting values, not validation tuning.

Train-user mean/identity appears only in loss construction, never as an inference
gain, user lookup, output offset or held energy calibration. No same-point mean-bus
upper bound. This is a **hypothesis**: relatively balanced loss and robust training
may transfer amplitude better; DRO can also overemphasize noise, squared energy
penalties may harm shape, and ambiguous bus inputs may remain unidentifiable.
It does not create information absent from the full features.

### Stop rule

Primary is designated before fits. No winner is chosen between arms using held
scores. It must pass existing original-baseline direction gates (>=20% macro SAE
reduction, net>=2 pass users while retaining original passes, >=75% groups not
worse, worst SAE not worse, no worse than Ridge) **and** not worsen full64 B1
macroSAE/pass count. Report absolute per-user SAE<=.30 and original F1>=.85
separately. Failure => stop, no coefficient/depth/seed/gain search. Success still
requires independent evaluation and standalone state replay before deployment.

Outputs include train metrics, held per-point power, train objective/group-weight
history, original immutable state trace/meta and fit ledger. Full date-val matrices
were not exported in the old reference; date-val is explicitly unavailable, not
substituted by held or reconstructed silently. This is a research power experiment,
not a production sidecar; it does not reconnect new power into original state paths.
