# Load the shared fitting and calibration modules in the caller's namespace.
if !isdefined(@__MODULE__, :CNABackgrounds)
    include(joinpath(@__DIR__, "cnaBackgrounds.jl"))
end
if !isdefined(@__MODULE__, :CNACalibration)
    include(joinpath(@__DIR__, "cnaCalibration.jl"))
end

module CNAAnalysis

using CSV, DataFrames, Distributions, JLD2
using ..CNABackgrounds, ..CNACalibration

export loadCNAData, analyseCNA, runCalibration, saveCNAResults, loadCNAResults,
       compareCNAResults, configurationFor, analysePoissonAccumulation, loadOrRunPoissonAccumulation

const projectRoot = dirname(@__DIR__)

# @h1 Data sources ==========================================

const sources = (
    human=(assembly=:hg38, chromosomes=[Symbol.("chr", 1:22); :chrX], files=(
        unique="Unique_CNA_prop_values_per_chrom.csv",
        subclonal="subclonal_CNA_values_per_chrom.csv",
        ancestral="ancestral_small_CNA_values_per_chrom.csv",
    )),
    mouse=(assembly=:mm39, chromosomes=[Symbol.("chr", 1:19); :chrX], files=(
        unique="mouse_Unique_CNA_values_per_chrom_Compat.csv",
        subclonal="mouse_Subclonal_CNA_values_per_chrom_Compat.csv",
        ancestral="mouse_ancestralCNA_values_per_chrom_Compat.csv",
    )),
)

function sourceConfig(source::Symbol)
    hasproperty(sources, source) || throw(ArgumentError("source must be one of $(keys(sources))"))
    return sources[source]
end

function inputPaths(source, dataset, dataDir)
    config = sourceConfig(source)
    hasproperty(config.files, dataset) || throw(ArgumentError("dataset must be one of $(keys(config.files))"))
    return (joinpath(dataDir, config.files[dataset]), joinpath(dataDir, "$(config.assembly)_chrom_sizes.tsv"))
end

function checkSource(source, df)
    config = sourceConfig(source)
    hasproperty(df, :treatment) == (source == :mouse) ||
        throw(ArgumentError("mouse tables require treatment; use source=:mouse for treated data"))
    return config
end

"""
    loadCNAData(dataset; source=:human, dataDir=...) -> DataFrame

Load `:unique`, `:subclonal` or `:ancestral` counts with hg38 (`:human`) or
mm39 (`:mouse`) lengths in bp. Preserve file order, identifiers and mouse treatment.
"""
function loadCNAData(dataset::Symbol; source::Symbol=:human, dataDir=joinpath(projectRoot, "Data"))
    return readCNATables(inputPaths(source, dataset, dataDir)...)
end

# CSV.read accepts file paths or byte snapshots (used to identify cached inputs).
function readCNATables(countsInput, sizesInput)
    df = CSV.read(countsInput, DataFrame; types=Dict(:total => Int, :display_name => String))
    for column in propertynames(df)
        if column != :display_name && Base.nonmissingtype(eltype(df[!, column])) <: AbstractString
            df[!, column] = map(value -> ismissing(value) ? missing : Symbol(value), df[!, column])
        end
    end
    dfSizes = CSV.read(sizesInput, DataFrame; delim='\t', header=false, types=[Symbol, Int])
    rename!(dfSizes, [:chrom, :chrom_size])
    sizeLookup = Dict(dfSizes.chrom .=> dfSizes.chrom_size)
    df[!, :chrom_size] = [sizeLookup[chrom] for chrom in df.chrom]
    return df
end

# @h1 Selected analysis =====================================

const nb2Fits = (
    rate_clipped=:nb2_rate_only,
    rate_dispersion_clipped=:nb2,
    dispersion_clipped=:nb2_dispersion_only,
    unclipped=:nb2_unclipped,
    joint_mle=:nb2_mle,
)

"""Map the independent model/fitting choices to an existing fitter.
Poisson supports :ols (the former legacy slope), :rate_clipped, :unclipped
and :joint_mle. The latter two use sum(counts)/sum(lengths); no dispersion
parameter exists for Poisson. NB2 supports all five clipping/MLE choices.
"""
function configurationFor(model::Symbol, fitting::Symbol)
    if model == :nb2
        hasproperty(nb2Fits, fitting) || throw(ArgumentError("NB2 fitting must be one of $(keys(nb2Fits))"))
        return getproperty(nb2Fits, fitting)
    elseif model == :poisson
        fitting == :ols && return :poisson_ols
        fitting == :rate_clipped && return :poisson
        fitting in (:unclipped, :joint_mle) && return :poisson_mle
        throw(ArgumentError("Poisson fitting must be :ols, :rate_clipped, :unclipped or :joint_mle; it has no dispersion to clip"))
    end
    throw(ArgumentError("model must be :poisson or :nb2"))
end

# Strip only the selected configuration's prefix. DataFrame names are the
# common, documented output schema, independent of the chosen model.
function selectedFields(df, configuration)
    prefix = String(configuration) * "_"
    column_id = filter(column -> startswith(String(column), prefix), propertynames(df))
    return select(df, [column => Symbol(chop(String(column); head=length(prefix), tail=0))
                      for column in column_id]...)
end

function fitPoisson(df, configuration, q, options, groupColumn_id)
    dfCNA = DataFrame(df)
    for column in (:rate, :dispersion, :expected, :variance, :enrichment_score,
                   :depletion_score, :two_sided_score, :count_difference, :residual,
                   :rate_clip_probability)
        dfCNA[!, column] = zeros(nrow(df))
    end
    dfCNA[!, :CI] = Vector{Tuple{Int, Int}}(undef, nrow(df))
    for column in (:within_interval, :outlier, :rate_clipped)
        dfCNA[!, column] = falses(nrow(df))
    end
    dfCNA[!, :direction] = fill(:expected, nrow(df))
    summary_cid = NamedTuple[]
    rateClipping = configuration == :poisson
    for dfClone in groupby(dfCNA, groupColumn_id)
        fitted = CNACalibration.fitReference(dfClone.total, dfClone.chrom_size, configuration, options)
        diagnostics = CNABackgrounds.RobustPoisson.CountClipping.clippingDiagnostics(
            dfClone.total, dfClone.chrom_size, fitted.rate, 0.0;
            c=rateClipping ? options.c : Inf)
        push!(summary_cid, (;
            (column => dfClone[1, column] for column in groupColumn_id)...,
            rate=fitted.rate, ordinary_rate=sum(dfClone.total) / sum(dfClone.chrom_size),
            dispersion=0.0, converged=fitted.converged, n_chromosomes=nrow(dfClone),
            rate_clipping=rateClipping, dispersion_clipping=false,
            rate_clip_count=diagnostics.rate_clip_count,
            rate_clip_fraction=diagnostics.rate_clip_fraction,
            rate_clip_expected_fraction=diagnostics.rate_clip_expected_fraction,
            loglikelihood=sum(logpdf(Poisson(fitted.rate * x), n)
                              for (n, x) in zip(dfClone.total, dfClone.chrom_size)),
        ))
        for cid in 1:nrow(dfClone)
            μ = fitted.rate * dfClone.chrom_size[cid]
            d = Poisson(μ)
            interval = (Int(quantile(d, q / 2)), Int(quantile(d, 1 - q / 2)))
            score_tid = exp.(CNACalibration.logScores(dfClone.total[cid], μ, 0.0))
            dfClone.rate[cid] = fitted.rate
            dfClone.expected[cid] = dfClone.variance[cid] = μ
            dfClone.CI[cid] = interval
            dfClone.within_interval[cid] = interval[1] <= dfClone.total[cid] <= interval[2]
            # Preserve the exact legacy rule, including discrete endpoint ties.
            dfClone.outlier[cid] = !dfClone.within_interval[cid]
            dfClone.enrichment_score[cid], dfClone.depletion_score[cid], dfClone.two_sided_score[cid] = score_tid
            dfClone.count_difference[cid] = dfClone.total[cid] - μ
            dfClone.direction[cid] = dfClone.total[cid] > μ ? :enriched : dfClone.total[cid] < μ ? :depleted : :expected
            dfClone.residual[cid] = diagnostics.residual_cid[cid]
            dfClone.rate_clipped[cid] = diagnostics.rateClipped_cid[cid]
            dfClone.rate_clip_probability[cid] = diagnostics.rateClipProbability_cid[cid]
        end
    end
    return (chromosomes=dfCNA, clones=DataFrame(summary_cid))
end

function checkpointPath(dataset, configuration; source::Symbol=:human, background::Symbol=:clone, root=projectRoot)
    CNABackgrounds.backgroundKeys(background)
    scope = background == :cell_line ? ("cell_line",) : ()
    return joinpath(root, "Figures", String(source), String(dataset),
                    "ChromosomeCalibration", "fit_v$(CNACalibration.fitRevision)",
                    scope..., String(configuration), "checkpoint.bin")
end

function loadCalibration(df, dataset, model, configuration, options, nSim, seed, q;
                         source, background, checkpoint, root)
    path = checkpoint === nothing ? checkpointPath(dataset, configuration; source, background, root) : checkpoint
    result = CNACalibration.calibrateCNAChromosomes(df; models=configuration,
        background, nSim=nSim, seed=seed, q=q, fitOptions=options, checkpoint=path,
        simulate=false, progressEvery=0, assessment=model == :poisson ? :full : :loo)
    return (fields=selectedFields(result.chromosomes, configuration), path=path)
end

"""
    analyseCNA(; source=:human, dataset=:unique, background=:clone, model=:nb2, fitting=:rate_dispersion_clipped,
                 bootstrapped=true, q=0.05, nSim=1999, seed=2026,
                  fitOptions=(;), df=nothing, checkpoint=nothing, root=projectRoot) -> NamedTuple

Return the selected analysis as `(chromosomes, clones, settings)`. The common
DataFrame schema uses `rate`, `dispersion`, `expected`, `variance`, `CI`,
`enrichment_score`, `depletion_score`, `two_sided_score`, `pvalue`, `outlier`,
`raw_outlier` and, when loaded, `*_calibrated_p` and Monte Carlo diagnostics.
NB2 assessments exclude only the target row. Poisson uses full-background intervals and the exact
legacy outside-interval rule when bootstrapped=false. Its :ols option retains
the legacy origin-constrained slope; other rate fits are explicit alternatives.

bootstrapped=true ONLY reads matching, complete checkpoint results for the
selected model. Missing/incomplete/mismatched calibration raises an error;
this function never starts simulations or silently falls back to raw scores.
`background=:clone` fits each `(cell_line, cell_population)` separately.
`:cell_line` pools populations without collapsing clone×chromosome rows.
For `source=:mouse`, both scopes additionally separate `treatment` within each cell line.
`clones` retains its name for persistence but contains one summary per selected
background: pooled summaries omit `cell_population`, identify the cell line in
`display_name`, count observations in `n_chromosomes`, and sum counts in `CNA_total`.
Summaries contain full-fit parameters and fitting diagnostics. `pvalue`
is the selected two-sided score (raw or approximate bootstrap); there is no
multiple-testing adjustment. Count prediction bands always use the full fit.
"""
function analyseCNA(; source::Symbol=:human, dataset::Symbol=:unique, background::Symbol=:clone, model::Symbol=:nb2,
                      fitting::Symbol=:rate_dispersion_clipped, bootstrapped::Bool=true,
                      q=0.05, nSim=1999, seed=2026, fitOptions=(;), df=nothing,
                      checkpoint=nothing, root=projectRoot)
    configuration = configurationFor(model, fitting)
    isfinite(q) && 0 < q < 1 || throw(ArgumentError("q must lie between zero and one"))
    all(key -> key in keys(CNACalibration.defaultFitOptions), keys(fitOptions)) ||
        throw(ArgumentError("unknown fit option"))
    options = merge(CNACalibration.defaultFitOptions, fitOptions)
    dfInput = df === nothing ? loadCNAData(dataset; source, dataDir=joinpath(root, "Data")) : DataFrame(df)
    config = checkSource(source, dfInput)
    groupColumn_id = CNABackgrounds.backgroundKeys(background, dfInput)
    if model == :poisson
        result = fitPoisson(dfInput, configuration, q, options, groupColumn_id)
        dfCNA, dfClones = result.chromosomes, result.clones
    else
        result = CNABackgrounds.fitCNABackgrounds(dfInput; background, models=configuration, q=q, options...)
        dfCNA = hcat(dfInput, selectedFields(result.chromosomes, configuration))
        dfClones = hcat(select(result.clones, groupColumn_id),
                        selectedFields(result.clones, configuration))
    end
    dfCNA[!, :raw_outlier] = copy(dfCNA.outlier)
    dfCNA[!, :pvalue] = copy(dfCNA.two_sided_score)
    calibrationPath = nothing
    if bootstrapped
        calibrated = loadCalibration(dfInput, dataset, model, configuration, options, nSim, seed, q;
                                     source, background, checkpoint, root)
        for column in propertynames(calibrated.fields)
            if occursin("calibrat", String(column)) || endswith(String(column), "_mc_interval")
                dfCNA[!, column] = copy(calibrated.fields[!, column])
            end
        end
        dfCNA[!, :pvalue] = copy(dfCNA.two_sided_calibrated_p)
        dfCNA[!, :outlier] = Union{Missing, Bool}[ismissing(p) ? missing : p < q for p in dfCNA.pvalue]
        calibrationPath = calibrated.path
    end
    # Common background metadata; external DataFrame field names are intentional.
    dfIdentity = combine(groupby(dfInput, groupColumn_id)) do dfClone
        (; cancer=hasproperty(dfClone, :cancer) ? dfClone.cancer[1] : missing,
           display_name=background == :cell_line ? join((dfClone[1, key] for key in groupColumn_id), " ") :
               hasproperty(dfClone, :display_name) ? dfClone.display_name[1] : missing,
           CNA_total=sum(dfClone.total))
    end
    leftjoin!(dfClones, dfIdentity; on=groupColumn_id)
    for table in (dfCNA, dfClones)
        table[!, :source] = fill(source, nrow(table))
        table[!, :dataset] = fill(dataset, nrow(table))
        table[!, :background] = fill(background, nrow(table))
        table[!, :model] = fill(model, nrow(table))
        table[!, :fitting] = fill(fitting, nrow(table))
        table[!, :bootstrapped] = fill(bootstrapped, nrow(table))
    end
    settings = (; schemaVersion=2, fitRevision=CNACalibration.fitRevision, source, assembly=config.assembly,
                dataset, background, model, fitting, configuration, bootstrapped,
                q, nSim=bootstrapped ? nSim : 0, seed, fitOptions=options,
                assessment=model == :poisson ? :full : :loo, calibrationPath)
    return (chromosomes=dfCNA, clones=dfClones, settings=settings)
end

"""
    runCalibration(dataset; source=:human, background=:clone, model=:nb2,
                   fitting=:rate_dispersion_clipped, kwargs...) -> NamedTuple

Explicitly run/resume replicates for ONE selection, separately from analysis
and plotting. Poisson simulates from the target-excluded fit and repeats the
full-background assessment (including the simulated target); NB2 repeats its LOO
assessment. Checkpoint directories separate fitting revisions, scopes and
configurations; rerun the same selection to resume its current checkpoint.
An explicit `checkpoint` writes the score table to `<checkpoint>.scores.csv`.
"""
function runCalibration(dataset::Symbol; source::Symbol=:human, background::Symbol=:clone, model::Symbol=:nb2,
                          fitting::Symbol=:rate_dispersion_clipped, nSim=1999,
                          seed=2026, q=0.05, fitOptions=(;), checkpoint=nothing,
                          df=nothing, root=projectRoot, progressEvery=20)
    CNABackgrounds.backgroundKeys(background)
    configuration = configurationFor(model, fitting)
    dfInput = df === nothing ? loadCNAData(dataset; source, dataDir=joinpath(root, "Data")) : df
    config = checkSource(source, dfInput)
    path = checkpoint === nothing ? checkpointPath(dataset, configuration; source, background, root) : checkpoint
    result = CNACalibration.calibrateCNAChromosomes(dfInput; models=configuration,
        background, nSim=nSim, seed=seed, q=q, fitOptions=fitOptions, checkpoint=path,
        simulate=true, assessment=model == :poisson ? :full : :loo, progressEvery=progressEvery)
    scoresPath = checkpoint === nothing ? joinpath(dirname(path), "ChromosomeCalibration.csv") :
                                          path * ".scores.csv"
    CSV.write(scoresPath, result.scores)
    return (; result..., settings=(; result.settings..., source, assembly=config.assembly, dataset))
end

# @h1 Saved selections ======================================

function resultName(settings)
    configurationFor(settings.model, settings.fitting)
    revision = settings.fitRevision
    prefix = isnothing(revision) ? "" : "fit_v$(revision)_"
    name = "$(prefix)$(settings.model)_$(settings.fitting)_$(settings.bootstrapped ? "calibrated" : "raw")_q$(settings.q)"
    if settings.fitting in (:rate_clipped, :rate_dispersion_clipped)
        name *= "_c$(settings.fitOptions.c)"
    end
    if settings.model == :nb2 && settings.fitting in (:dispersion_clipped, :rate_dispersion_clipped)
        name *= "_d$(settings.fitOptions.dispersionC)"
    end
    settings.bootstrapped && (name *= "_B$(settings.nSim)")
    if settings.background == :cell_line
        name *= "_cell_line"
    end
    return name
end

resultPath(settings; root=projectRoot) = joinpath(root, "Data", "Results", String(settings.source),
    String(settings.dataset), resultName(settings) * ".jld2")

function saveCNAResults(result; root=projectRoot, path=nothing)
    destination = path === nothing ? resultPath(result.settings; root) : path
    mkpath(dirname(abspath(destination)))
    temporaryPath = destination * ".tmp"
    JLD2.jldsave(temporaryPath; dfCNA=result.chromosomes, dfClones=result.clones, settings=result.settings)
    mv(temporaryPath, destination; force=true)
    return destination
end

function loadCNAResults(path)
    saved = JLD2.load(path)
    chromosomes, clones, settings = saved["dfCNA"], saved["dfClones"], saved["settings"]
    return (; chromosomes, clones, settings)
end

"""Compare saved selections, aligning chromosome identities and validating
identical input counts/lengths, dataset and threshold. No models are refitted.
Returns a long clone summary and a wide outlier table (union of flagged rows).
"""
function compareCNAResults(path_id)
    isempty(path_id) && throw(ArgumentError("provide at least one saved analysis"))
    result_id = loadCNAResults.(path_id)
    base = first(result_id)
    key_id = [CNABackgrounds.backgroundKeys(:clone, base.chromosomes); :chrom]
    dfComparison = select(base.chromosomes, key_id..., :total, :chrom_size)
    allunique(eachrow(select(dfComparison, key_id...))) || throw(ArgumentError("duplicate chromosome identities"))
    summary_cid = DataFrame[]
    flagColumn_id = Symbol[]
    for result in result_id
        all(key -> result.settings[key] == base.settings[key], (:source, :assembly, :dataset, :q)) ||
            throw(ArgumentError("comparisons require the same source, assembly, dataset and q"))
        identity_id = vcat(key_id, [:total, :chrom_size])
        isequal(sort(select(result.chromosomes, identity_id...), key_id),
                sort(select(base.chromosomes, identity_id...), key_id)) ||
            throw(ArgumentError("saved inputs differ"))
        label = Symbol(resultName(result.settings))
        label in flagColumn_id && throw(ArgumentError("duplicate selected analysis: $label"))
        push!(flagColumn_id, label)
        leftjoin!(dfComparison, select(result.chromosomes, key_id..., :outlier => label); on=key_id)
        dfSummary = copy(result.clones)
        dfSummary[!, :selection] = fill(label, nrow(dfSummary))
        push!(summary_cid, dfSummary)
    end
    dfOutliers = subset(dfComparison, flagColumn_id =>
        ByRow((flag_id...) -> any(flag -> coalesce(flag, false), flag_id)))
    return (clones=vcat(summary_cid...; cols=:union), outliers=dfOutliers)
end

include("poissonAccumulation.jl")

end # module
