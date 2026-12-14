# MollyData — Guide for Agents

## Project goal

**Working goal, inferred from the code and supplied figures:** investigate how chromosome-level copy-number alteration (CNA) counts scale with chromosome length, and identify chromosomes with unusually high or low counts within individual cell populations.

This Julia project compares Poisson and negative-binomial backgrounds, robust fitting methods, and bootstrap-calibrated outlier decisions across **unique**, **subclonal**, and **ancestral** CNAs from human and mouse sources.

## Environment

- Use the project-local [Project.toml][project] and [Manifest.toml][manifest]. The manifest records **Julia 1.12.5**.
- Run Julia from the project root with `--project=.`; do not use the global Julia environment.
- Principal libraries include DataFrames, CSV, Distributions, Optim, Rmath, JLD2, and CairoMakie.
- Before proposing, editing, or reviewing scientific/Julia code, read the [shared scientific and Julia rules][rules].

## Project map

| Location | Responsibility |
|---|---|
| [Data/][data] | Input tables, chromosome lengths, and supplied reference figures. |
| [Data/Results/][results] | Saved analysis selections in JLD2 format. |
| [Figures/][figures] | Generated plots, calibration tables, checkpoints, and historical logs. |
| [src/cnaAnalysis.jl][analysis] | Main selected-analysis API: loading, fitting, calibration loading, persistence, and comparison. |
| [src/poissonAccumulation.jl][accumulation] | Part of `CNAAnalysis`: clone-level conditional Poisson goodness-of-fit test and result cache. See the [statistical rationale][accumulationmethod]. |
| [src/cnaBackgrounds.jl][backgrounds] | Lower-level side-by-side fitting API and model-prefixed output tables. |
| [src/robustPoisson.jl][poisson] | Robust Poisson rate fitting and lower-level leave-one-out assessments. |
| [src/robustNB2.jl][nb2] and [src/nb2MLE.jl][mle] | Robust NB2 moment fitting and separate joint maximum-likelihood fitting. |
| [src/clippingDiagnostics.jl][clipping] | Residuals, clipping flags, and expected clipping fractions. |
| [src/cnaCalibration.jl][calibration] | Chromosome-specific parametric-bootstrap calibration and resumable checkpoints. |
| [src/cnaSimulation.jl][simulation] | Aggregate background-model simulation diagnostics, separate from chromosome-specific calibration. |
| [scripts/utilities/compareCNAAnalyses.jl][compare] | Read-only CLI/REPL utility for comparing fit summaries and outlier flags from saved JLD2 analyses. |

### User-facing entry points

- [CNA-chrSize_correlation.jl][entry]: select an analysis, save results, and generate diagnostic and comparison plots directly in the script.
- [CNA-outliersByCellLine.jl][cellline]: use one model, fit, and background scope to plot chromosome outlier counts for each cell line across all three datasets.
- [CNA-poissonAccumulationTest.jl][accumulationscript]: test how well each clone's observed CNA allocation follows chromosome length, then browse clone summaries and chromosome counts.
- [runCNACalibration.jl][runner]: explicitly run or resume calibration.
- [Apocrita cluster workflow][cluster]: push the workspace, submit the six pooled NB2 calibrations, and retrieve completed results.

The [legacy analysis][legacy] and [legacy diagnostics][legacyplots] are archived reference workflows, not the primary entry points.

## Data contract

Use `CNAAnalysis.loadCNAData(:unique; source=:mouse)` or set `cnaSource` in the plotting scripts. `source` defaults to `:human`. Patient integration is on hold: do not infer zero counts from missing patient chromosomes.

| Dataset selector | `:human` | `:mouse` |
|---|---|---|
| `:unique` | [Unique_CNA_prop_values_per_chrom.csv][unique] | [mouse_Unique_CNA_values_per_chrom_Compat.csv][mouseunique] |
| `:subclonal` | [subclonal_CNA_values_per_chrom.csv][subclonal] | [mouse_Subclonal_CNA_values_per_chrom_Compat.csv][mousesubclonal] |
| `:ancestral` | [ancestral_small_CNA_values_per_chrom.csv][ancestral] | [mouse_ancestralCNA_values_per_chrom_Compat.csv][mouseancestral] |

- In each human dataset, `background=:clone` fits one background per `(cell_line, cell_population)`; `background=:cell_line` pools the populations sharing a `cell_line` without summing their counts or changing the observation identities.
- Mouse additionally separates `treatment` in **both** scopes (19 populations, five pools). The two `60577_cell_line` parents are distinct. Use `CNABackgrounds.backgroundKeys(background, df)` and add `chrom` to the clone keys for observation identity.
- The response is the integer **`total` count**, not the percentage or proportion. Ancillary columns differ across datasets; not all contain gain/loss fields.
- The loader matches `chrom` to [hg38][sizes] (human chr1–22 and X) or [mm39][mousesizes] (mouse chr1–19 and X) in **base pairs**. Mouse lengths are the relevant rows of [UCSC mm39.chrom.sizes](https://hgdownload.soe.ucsc.edu/goldenPath/mm39/bigZips/mm39.chrom.sizes). These are length references, not assertions about CNA calling assemblies. Rates are **CNAs per base pair**.
- Preserve external column names and chromosome identities.
- The supplied fold-change heatmap and MDA-MB-231 chromosome-size plot in `Data/` are reference material, not inputs to the count-fitting workflow.

## Statistical semantics to preserve

The common mean is `μ = rate × chromosome_length`, with no intercept. Poisson has `Var(N) = μ`; NB2 has `Var(N) = μ + dispersion × μ²`, with zero dispersion at the Poisson boundary.

### Fitting and assessment

- Poisson supports `:ols`, `:rate_clipped`, `:unclipped`, and `:joint_mle`. `:ols` is the legacy origin-constrained least-squares slope; `:unclipped` and `:joint_mle` both use `sum(counts)/sum(lengths)`.
- NB2 supports `:rate_clipped`, `:rate_dispersion_clipped`, `:dispersion_clipped`, `:unclipped`, and `:joint_mle`. **Unclipped NB2 moment fitting is not joint MLE.** Fitting reuses equal chromosome lengths; this shares model expectations or likelihood terms, not observations or flags.
- In `CNAAnalysis`, NB2 assessments leave out **one observation**; in pooled mode, other populations' observations for the same chromosome stay in the reference. Poisson uses the **full background group**. Plotted prediction bands always use the full fit, not the NB2 LOO `CI` column.
- A pooled flag means unusual relative to the cell line, not necessarily unusual within the population. Broad differences in population CNA burden can produce several pooled flags; the model does not account for within-population dependence.
- Raw Poisson outliers are counts strictly outside the full-fit prediction interval; endpoint counts are not flagged. Raw NB2 outliers use the LOO two-sided score.
- Calibrated outliers use two-sided calibrated `pvalue < q`; raw decisions remain available as `raw_outlier`. **No multiple-testing/FDR adjustment is applied**; `q` is a cutoff, not a q-value.
- Clipping flags describe bounded fitting contributions, not significance decisions.

### Calibration

- Defaults are `nSim=1999`, `seed=2026`, `q=0.05`, `c=1.345`, and `dispersionC=2.5`.
- Each target's bootstrap generates counts from a target-excluded background, refits simulated data, and repeats the selected assessment: full-group for Poisson, LOO for NB2.
- Calibrated p-values use `(1 + extreme_count)/(B + 1)` with inclusive ties, so the smallest possible p-value is `1/2000` at the default budget. Monte Carlo intervals describe simulation error, not chromosome-count uncertainty.
- Aggregate simulation diagnostics assess overall model fit; they are not a substitute for chromosome-specific calibration.

## Normal workflow

### Inspect an uncalibrated selection

Start Julia from the project root:

```sh
julia --project=. --startup-file=no
```

Then:

```julia
include("src/cnaAnalysis.jl")

result = CNAAnalysis.analyseCNA(
    source=:mouse,
    dataset=:unique,
    model=:nb2,
    fitting=:rate_dispersion_clipped,
    background=:cell_line,
    bootstrapped=false,
)
```

The return value contains `chromosomes` (one row per observation), `clones` (one summary per fitted background, including in pooled mode), and `settings` (including `source` and `assembly`). The outliers-by-cell-line script uses pooled fits; for the size-correlation script select `cnaBackground = :cell_line` for pooling.

### Load or run calibration

Use `bootstrapped=true` to load calibration with matching settings. **`analyseCNA` never starts simulations** and errors on missing, incomplete, or incompatible calibration rather than silently falling back to raw scores.

To explicitly run or resume calibration for one selection:

```sh
julia --threads=4 --project=. --startup-file=no \
  scripts/user-facing/runCNACalibration.jl \
  mouse unique poisson rate_clipped 1999 cell_line
```

The first CLI argument is the source (`human` or `mouse`). This explicitly runs pooled simulations and writes a pooled checkpoint and calibration table. Omit `cell_line` for the per-clone mode. The short form `SOURCE DATASET [NSIM]` runs both per-clone NB2 fits. Do not launch it just to inspect the project.

Threads share the work on independent bootstrap replicates within one process. A single thread uses the same seeds and scoring rules. Do not start multiple processes writing the same checkpoint.

### Save and compare

- `CNAAnalysis.saveCNAResults(result)` saves `dfCNA`, `dfClones`, and `settings` in a JLD2 file.
- `CNAAnalysis.loadCNAResults(path)` restores a saved analysis.
- `CNAAnalysis.compareCNAResults(paths)` aligns saved observations without refitting. It requires matching sources, assemblies, datasets, thresholds, chromosome identities, counts, and lengths.

### Test Poisson accumulation within clones

This is **one test per clone per dataset**, separating mouse treatments. Holding the clone total fixed, simulate multinomial allocations across the source's autosomes and chrX with probabilities proportional to chromosome length. Compare the observed χ² statistic (`clones.chi2`) with the simulations: the lower tail detects unusually regular allocations, the upper tail unusually uneven ones. Both tails include ties and use the `+1` correction; `pvalue` is twice the smaller tail probability, capped at 1 and unadjusted across clones. Keep zero-count chromosomes; a zero-total clone remains in the tables with no test result.

Use the `##` cells in the [accumulation script][accumulationscript]:

1. **Specify:** select source, datasets, simulation count, and seed.
2. **Load or run:** `CNAAnalysis.loadOrRunPoissonAccumulation(dataset; source, nSim, seed)` loads a matching JLD2 result or **runs and saves** the missing analysis. For an in-memory table, `CNAAnalysis.analysePoissonAccumulation(df; source, dataset, nSim, seed)` computes `(chromosomes, clones, settings)` without file I/O.
3. **Plot:** `dfAccumulationClones` supplies the cell-line overview (observed statistic versus simulated median and central 95% range); `dfAccumulationChromosomes` supplies the selected clone's observed versus expected counts. Changing the display selection only requires rerunning the relevant plot cell; figures are displayed, not saved.

Completed results live in `Data/Results/<source>/<dataset>/PoissonAccumulation/`. The cache key includes the method revision, simulation count, seed, and a fingerprint of both the counts CSV and the source's length table. Use one writer per key. These files are not calibration checkpoints.

## Outputs and operational cautions

- Saved analyses live in `Data/Results/<source>/<dataset>/`; current diagnostic figures live in `Figures/<source>/<dataset>/<selection>/`. Selection names include the fitting revision so a new run does not overwrite older results.
- Current checkpoints and calibration CSVs live in `Figures/<source>/<dataset>/ChromosomeCalibration/fit_v2/<configuration>/` for per-clone analysis, or `fit_v2/cell_line/<configuration>/` under the same calibration directory for pooled analysis. The optimized fitters require fresh calibration: old checkpoints are not read, resumed, or overwritten. Historical JLD2 results can still be inspected without refitting. Pooled saved result names end in `_cell_line`.
- Preserve existing checkpoints and results unless changes are explicitly requested. Checkpoint or PID files alone do not establish completion or prove that a worker is running.
- Calibration RNG streams depend on input row indices. Preserve input row order for reproducibility and checkpoint reuse.
- Historical logs and checksum manifests contain paths from an earlier directory layout; use paths derived by the current source.
- Running the main analysis script end to end writes the selected result and both sets of figures. In the IDE, use the `##` cells to run or skip saving, diagnostics, and comparison independently. A calibrated comparison requires matching stored calibration for all selections.

## Tests and development conventions

Tests are standalone scripts under [test/][tests]: [test_cnaAnalysis.jl][testanalysis], [test_cnaBackgrounds.jl][testbackgrounds], [test_cnaCalibration.jl][testcalibration], [test_cnaSimulation.jl][testsimulation], and [test_robustPoisson.jl][testpoisson].

For example, from the project root:

```sh
julia --project=. --startup-file=no test/test_cnaAnalysis.jl
```

Run the narrowest relevant tests after changes. Calibration-related tests use small replicate budgets and temporary checkpoints, not production calibration runs.

The conditional allocation and cache tests are in [test_cnaAnalysis.jl][testanalysis]; they cover inclusive ties, zero totals, chromosome completeness, and reuse or invalidation of temporary results.

Follow the shared scientific rules, especially the array-specific Underscore Protocol for new names, explicit `if ... end` guards for conditional includes and declarations, tiered `# @h1`/`# @h2` headings, and proportionate testing. Preserve intentional external schemas.

## Unresolved context

The biological definitions and upstream preprocessing of “unique,” “subclonal,” and “ancestral small” events were not established by the inspected workflow. Confirm them before making biological claims or interpreting statistical flags as evidence of a mechanism.

This guide is based on read-only inspection of source, test definitions, input schemas, and reference figures. Julia tests and existing numerical outputs were not independently validated during onboarding.

[project]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/Project.toml
[manifest]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/Manifest.toml
[rules]: file:///Users/ahw774/.config/opencode/rules/scientific-julia.md
[data]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/Data/
[results]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/Data/Results/
[figures]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/Figures/
[analysis]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/src/cnaAnalysis.jl
[accumulation]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/src/poissonAccumulation.jl
[accumulationmethod]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/poissonAccumulationTest.md
[accumulationscript]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/scripts/user-facing/CNA-poissonAccumulationTest.jl
[backgrounds]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/src/cnaBackgrounds.jl
[poisson]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/src/robustPoisson.jl
[nb2]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/src/robustNB2.jl
[mle]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/src/nb2MLE.jl
[clipping]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/src/clippingDiagnostics.jl
[calibration]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/src/cnaCalibration.jl
[simulation]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/src/cnaSimulation.jl
[entry]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/scripts/user-facing/CNA-chrSize_correlation.jl
[cellline]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/scripts/user-facing/CNA-outliersByCellLine.jl
[runner]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/scripts/user-facing/runCNACalibration.jl
[cluster]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/scripts/cluster/README.md
[compare]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/scripts/utilities/compareCNAAnalyses.jl
[legacy]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/scripts/cnaLegacyAnalysis.jl
[legacyplots]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/scripts/cnaLegacyDiagnostics.jl
[unique]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/Data/Unique_CNA_prop_values_per_chrom.csv
[subclonal]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/Data/subclonal_CNA_values_per_chrom.csv
[ancestral]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/Data/ancestral_small_CNA_values_per_chrom.csv
[sizes]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/Data/hg38_chrom_sizes.tsv
[mouseunique]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/Data/mouse_Unique_CNA_values_per_chrom_Compat.csv
[mousesubclonal]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/Data/mouse_Subclonal_CNA_values_per_chrom_Compat.csv
[mouseancestral]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/Data/mouse_ancestralCNA_values_per_chrom_Compat.csv
[mousesizes]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/Data/mm39_chrom_sizes.tsv
[tests]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/test/
[testanalysis]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/test/test_cnaAnalysis.jl
[testbackgrounds]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/test/test_cnaBackgrounds.jl
[testcalibration]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/test/test_cnaCalibration.jl
[testsimulation]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/test/test_cnaSimulation.jl
[testpoisson]: file:///Users/ahw774/Library/CloudStorage/OneDrive-QueenMary,UniversityofLondon/GitHub/MollyData/test/test_robustPoisson.jl
