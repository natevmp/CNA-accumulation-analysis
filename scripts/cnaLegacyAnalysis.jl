# Archived side-by-side analysis, retained for reference.
using CSV
using DataFrames

include(joinpath(@__DIR__, "..", "src", "cnaBackgrounds.jl"))
include(joinpath(@__DIR__, "..", "src", "cnaCalibration.jl"))

## @h1 Load data ===========================================
# ==========================================================

# Select the dataset once; figures and checkpoints follow the same selection.
cnaDataset = :unique
cnaDataFiles = (
    unique="Unique_CNA_prop_values_per_chrom.csv",
    subclonal="subclonal_CNA_values_per_chrom.csv",
    ancestral="ancestral_small_CNA_values_per_chrom.csv"
)
hasproperty(cnaDataFiles, cnaDataset) || throw(ArgumentError("cnaDataset must be :unique or :subclonal"))
analysisFigDir = normpath(joinpath(@__DIR__, "..", "Figures", String(cnaDataset)))

dfCNA = CSV.read(
    joinpath(@__DIR__, "..", "Data", getproperty(cnaDataFiles, cnaDataset)),
    DataFrame;
    types = Dict(
        :cancer => String,
        :cell_line => String,
        :cell_population => String,
        :chrom => String,
        # :gain => Int,
        # :loss => Int,
        :total => Int,
        :display_name => String,
    ),
)

for column in (:cancer, :cell_line, :cell_population, :chrom)
    dfCNA[!, column] = Symbol.(dfCNA[!, column])
end

# Match each chromosome to its hg38 length in base pairs.
dfChromSizes = CSV.read(
    joinpath(@__DIR__, "..", "Data", "hg38_chrom_sizes.tsv"),
    DataFrame;
    delim = '\t',
    header = false,
    types = [Symbol, Int],
)
rename!(dfChromSizes, [:chrom, :chrom_size])
chromSizeLookup = Dict(dfChromSizes.chrom .=> dfChromSizes.chrom_size)
dfCNA[!, :chrom_size] = [chromSizeLookup[chrom] for chrom in dfCNA.chrom]

## @h1 Computations ========================================
# ==========================================================

## @h2 LSQ linear regression -------------------------------

# Least-squares fit `y=r*(x-x0)` and `y=r*x` for every clone,
# where x is chromosome size and y is the number of CNAs. 
# The least-squares fit returns y = r*x+b, from which x0 = -b/r.
dfClones = combine(
    groupby(dfCNA, [:cell_line, :cell_population]),
) do dfClone
    x = Float64.(dfClone.chrom_size)
    y = dfClone.total
    fitPars = hcat(x, ones(length(x))) \ y
    (
        CNA_total = sum(y),
        r0 = x \ y, 
        r = fitPars[1],
        x0 = -fitPars[2] / fitPars[1]
    )
end

## @h2 Clipped and MLE NB2 backgrounds ------------------

# Both fits use E[N] = rate * size and Var(N) = E[N] + dispersion * E[N]^2.
# :nb2 clips both estimating equations; :nb2_mle fits rate/dispersion jointly.
# Scores/intervals use leave-one-out fits and hold their parameters fixed.

fitQ = 0.05
backgroundFitOptions = (; c=1.345, dispersionC=2.5)
fitModel_id = [:nb2, :nb2_mle]
# Select a smaller tuple here to skip configurations during interactive work.
@time backgroundFits = CNABackgrounds.fitCNABackgrounds(dfCNA; models=fitModel_id, q=fitQ, backgroundFitOptions...)
dfCNA = backgroundFits.chromosomes
# Refresh model summaries when this section is rerun interactively.
modelColumn_id = setdiff(propertynames(backgroundFits.clones), [:cell_line, :cell_population])
select!(dfClones, Not(intersect(propertynames(dfClones), modelColumn_id)))
leftjoin!(dfClones, backgroundFits.clones; on=[:cell_line, :cell_population])
propertynames(dfCNA)

# Query either model directly, or compare predictions and scores side by side.
dfCNA[!, [:display_name, :chrom, :total, :nb2_expected, :nb2_mle_expected,
           :nb2_two_sided_score, :nb2_mle_two_sided_score]]

## @h2 Compare NB2 fitting configurations ------------------

# One row per clone/configuration, with full-fit rates, dispersion, likelihood
# and clipping counts. Both configurations use the same mean relationship.
# Matching prefixed fields and leave-one-out scores are available in dfCNA.
dfNB2Comparison = vcat([
    let dfComparison = select(
            dfClones, :cell_line, :cell_population,
            [Symbol(model, "_", field) => field for field in
             (:rate, :dispersion, :loglikelihood, :converged,
              :rate_clipping, :dispersion_clipping,
              :rate_clip_count, :dispersion_clip_count)]...,
        )
        dfComparison[!, :configuration] = fill(model, nrow(dfComparison))
        dfComparison
    end
    for model in fitModel_id
]...)
sort!(dfNB2Comparison, [:cell_line, :cell_population, :configuration])

# Example: compare LOO means, intervals and scores on the same chromosome rows.
comparisonColumn_id = [Symbol(model, "_", field) for model in fitModel_id
                       for field in (:expected, :CI, :two_sided_score)]
select(dfCNA, :display_name, :chrom, :total, comparisonColumn_id...)

nb2Model_id = copy(fitModel_id)

## @h2 Chromosome-specific calibrated scores ----------------

# Each target generates from its own LOO background. Simulated reference
# chromosomes are refitted with the same method before scoring their target.
# Calibrate every row rather than selecting only raw outliers. Increase the
# fixed replicate count to improve tail resolution; checkpoints resume partial
# targets and extend completed targets. Default minimum p is 1/2000.
calibrationCount = 1999
# Load completed calibration by default; enable only to run or extend replicates.
runCalibration = false
calibrationDir = joinpath(analysisFigDir, "ChromosomeCalibration")
mkpath(calibrationDir)
@time calibratedFits = CNACalibration.calibrateCNAChromosomes(
    dfCNA; models=fitModel_id, nSim=calibrationCount, q=fitQ,
    seed=2026, fitOptions=backgroundFitOptions,
    checkpoint=joinpath(calibrationDir, "checkpoint.bin"),
    simulate=runCalibration,
)
dfCNA = calibratedFits.chromosomes
CNACalibration.applyCalibratedOutliers!(dfCNA, fitModel_id; q=fitQ)
dfCNACalibration = calibratedFits.scores
CSV.write(joinpath(calibrationDir, "ChromosomeCalibration.csv"), dfCNACalibration)

# Raw and calibrated scores coexist in dfCNA. These approximate bootstrap
# p-values and flags have no multiple-testing correction. Monte Carlo intervals
# measure simulation error, not uncertainty of the chromosome count itself.
calibrationColumn_id = [Symbol(model, "_", field) for model in fitModel_id for field in
    (:enrichment_score, :enrichment_calibrated_p, :enrichment_mc_interval,
     :depletion_calibrated_p, :two_sided_score, :two_sided_calibrated_p,
     :calibration_nsim, :calibration_status)]
select(dfCNA, :display_name, :chrom, :total, calibrationColumn_id...)

# Enrichment alone is available for a hypermutation question; a two-sided
# decision also includes depletion. Missing scores remain missing.
subset(dfCNA, :nb2_enrichment_calibrated_p => ByRow(p -> !ismissing(p) && p < fitQ))
subset(dfCNA, :nb2_mle_enrichment_calibrated_p => ByRow(p -> !ismissing(p) && p < fitQ))
calibratedOutlierColumn_id = [Symbol(model, "_calibrated_outlier") for model in fitModel_id]
dfCNACalibratedOutliers = subset(
    dfCNA, calibratedOutlierColumn_id =>
        ByRow((flag_id...) -> any(flag -> coalesce(flag, false), flag_id)),
)

# Canonical *_outlier flags use calibrated two-sided p < fitQ. The original
# plug-in decisions remain available as *_raw_outlier for comparison.
nb2OutlierColumn_id = [Symbol(model, "_outlier") for model in nb2Model_id]
dfNB2Outliers = select(
    dfCNACalibratedOutliers,
    # :cell_line, :cell_population, :display_name, :chrom, :total,
    # :display_name,
    [column => model for (column, model) in zip(nb2OutlierColumn_id, nb2Model_id)]...,
)
sum.([skipmissing(col) for col in eachcol(dfNB2Outliers)])
# sort!(dfNB2Outliers, [:cell_line, :cell_population, :chrom])

subset(dfCNA, :nb2_outlier; skipmissing=true)[!,
    [:display_name, :chrom, :total, :nb2_expected, :nb2_CI, :nb2_two_sided_calibrated_p]]

# Plot calibrated flags; aggregate simulations remain separately opt-in.
runDiagnostics = true
if runDiagnostics
    include(joinpath(@__DIR__, "cnaLegacyDiagnostics.jl"))
end
