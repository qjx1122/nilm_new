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
