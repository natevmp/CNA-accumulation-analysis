module CNASimulation

using DataFrames
using Distributions
using Random
using Serialization
using Statistics
using ..CNABackgrounds

export simulateCNABackgrounds, looQuantileResiduals

"""Randomized quantile residuals from a model's stored leave-one-out predictions.
Use the same uniforms for observed plots and simulation summaries. Impossible
counts retain infinite residuals; summaries report these separately.
"""
function looQuantileResiduals(df::AbstractDataFrame, model::Symbol, uniform_rid)
    length(uniform_rid) == nrow(df) || throw(ArgumentError("one uniform per row is required"))
    all(v -> 0 < v < 1, uniform_rid) || throw(ArgumentError("uniforms must lie strictly between zero and one"))
    μ_rid = df[!, Symbol(model, "_expected")]
    dispersion_rid = df[!, Symbol(model, "_dispersion_loo")]
    return [
        let d = CNABackgrounds.RobustNB2.nb2Distribution(μ_rid[rid], dispersion_rid[rid]),
            n = df.total[rid], v = uniform_rid[rid]
            mass = pdf(d, n)
            lower = cdf(d, n - 1) + v * mass
            upper = ccdf(d, n) + (1 - v) * mass
            lower <= upper ? quantile(Normal(), lower) : -quantile(Normal(), upper)
        end
        for rid in eachindex(μ_rid)
    ]
end

# These DataFrame field names are the documented output schema, not array names.
const metricColumns = (:enriched_count, :depleted_count, :outlier_count,
                       :residual_median, :residual_sd, :nonfinite_count,
                       :length_slope)

function diagnosticSummary(df, model, uniform_rid)
    residual_rid = looQuantileResiduals(df, model, uniform_rid)
    outlier_rid = df[!, Symbol(model, "_outlier")]
    direction_rid = df[!, Symbol(model, "_direction")]
    summary = DataFrame()
    function addGroup(scope, group, _rid)
        _finiteRid = _rid[isfinite.(residual_rid[_rid])]
        z_rid = residual_rid[_finiteRid]
        x_rid = df.chrom_size[_finiteRid] ./ 1e8
        lengthSlope = length(x_rid) > 1 && var(x_rid) > 0 ? cov(x_rid, z_rid) / var(x_rid) : missing
        push!(summary, (
            model=model, scope=scope, group=group,
            length_mb=scope == :chromosome ? df.chrom_size[first(_rid)] / 1e6 : missing,
            n_observations=length(_rid),
            enriched_count=count(rid -> outlier_rid[rid] && direction_rid[rid] == :enriched, _rid),
            depleted_count=count(rid -> outlier_rid[rid] && direction_rid[rid] == :depleted, _rid),
            outlier_count=count(rid -> outlier_rid[rid], _rid),
            residual_median=isempty(z_rid) ? missing : median(z_rid),
            residual_sd=length(z_rid) < 2 ? missing : std(z_rid),
            nonfinite_count=length(_rid) - length(_finiteRid),
            length_slope=scope == :all ? lengthSlope : missing,
        ); cols=:union)
    end
    for chrom in sort(unique(df.chrom); by=chrom -> df.chrom_size[findfirst(==(chrom), df.chrom)])
        addGroup(:chromosome, chrom, findall(==(chrom), df.chrom))
    end
    for (group, mask_rid) in (
        (:short, df.chrom_size .< 1e8),
        (:medium, (df.chrom_size .>= 1e8) .& (df.chrom_size .< 1.75e8)),
        (:long, df.chrom_size .>= 1.75e8),
    )
        addGroup(:length_bin, group, findall(mask_rid))
    end
    addGroup(:all, :all, collect(1:nrow(df)))
    return summary
end

function checkConvergence(fits, model, context)
    all(fits.clones[!, Symbol(model, "_converged")]) &&
        all(fits.chromosomes[!, Symbol(model, "_converged_loo")]) ||
        error("Nonconverged $model fit in $context; no failed replicate is silently discarded. Adjust fitOptions and restart with a new checkpoint.")
end

function simulationComparison(observed, replicates, coverage)
    comparison = DataFrame()
    tail = (1 - coverage) / 2
    for row in eachrow(observed)
        dfGroup = subset(replicates, :model => ByRow(==(row.model)),
                         :scope => ByRow(==(row.scope)), :group => ByRow(==(row.group)))
        for metric in metricColumns
            value = row[metric]
            ismissing(value) && continue
            simulated_sid = collect(skipmissing(dfGroup[!, metric]))
            isempty(simulated_sid) && continue
            # Inclusive tails and the +1 convention avoid zero estimates. With
            # fitted generating parameters these are approximate bootstrap
            # comparisons, not exact tests or chromosome outlier p-values.
            upper = (1 + count(>=(value), simulated_sid)) / (length(simulated_sid) + 1)
            lower = (1 + count(<=(value), simulated_sid)) / (length(simulated_sid) + 1)
            p = metric == :nonfinite_count ? upper : min(1.0, 2 * min(lower, upper))
            push!(comparison, (
                model=row.model, scope=row.scope, group=row.group,
                length_mb=row.length_mb, n_observations=row.n_observations,
                metric=metric, observed=value,
                simulated_median=median(simulated_sid),
                simulated_lower=quantile(simulated_sid, tail),
                simulated_upper=quantile(simulated_sid, 1 - tail),
                bootstrap_p=p, comparison_tail=metric == :nonfinite_count ? :upper : :two_sided,
                n_simulations=length(simulated_sid),
            ); cols=:union)
        end
    end
    return comparison
end

"""
    simulateCNABackgrounds(df; models=(:nb2, :nb2_mle), nSim=199, q=0.05,
                          seed=2026, coverage=0.95, fitOptions=(;),
                          checkpoint=nothing, progressEvery=10)

Parametric bootstrap of the NB2 fitting/leave-one-out assessment pipeline.
For each selected configuration separately, refit the observed counts, then
generate independent chromosome counts from each clone's FULL fitted
`mean = rate * chrom_size` and dispersion. Clone totals vary across replicates.
`models=:all` selects the five NB2 configurations. Refit that same configuration
on every replicate, including all leave-one-out fits, and recompute tail flags
and randomized quantile residuals. Observed
uniforms use `MersenneTwister(seed)`, as in the residual plot; every replicate
gets independent, reproducible count and residual streams. Existing annotated
columns are not reused, and input is unchanged. Poisson boundaries and all-zero
clones are supported. Nonconvergence stops the run rather than selecting only
successful replicates. Use `fitOptions` for the same fitting settings as the
original analysis (e.g. `(; c=1.345, dispersionC=2.5)`).

Returns `(observed, replicates, comparison, settings)` as queryable summaries.
`observed`/`replicates` contain directional outlier counts, finite quantile
residual median/SD, nonfinite counts, and a global residual-versus-length slope
in residual units per 100 Mb. `replicates.simulation` identifies the replicate.
The three length bins are <100, 100–175, and ≥175 Mb. `comparison` is long format
(one metric per row), with pointwise simulation envelopes and approximate
bootstrap tail comparisons. Missing residual summaries remain missing.
Envelopes are NOT simultaneous across chromosomes/metrics. `bootstrap_p`
has no multiple-testing correction; it diagnoses aggregate fit, not individual
chromosome outlier status. Finite-only summaries must be read alongside
`nonfinite_count`, which includes positive counts with zero LOO fitted mean.

This evaluates independent NB2 counts at plug-in fitted parameters; it does
not include dependence between clones/chromosomes or prove an underlying CNA
mechanism. Refitting includes sampling variability of the estimator, but does
not integrate uncertainty in the generating parameters. A checkpoint caches
summaries, validates the exact input/settings, and permits increasing `nSim`
without repeating completed simulations. Progress is logged every
`progressEvery` replicates. For exploratory plots 199 replicates is a start;
increase to ≥999 for more precise tail comparisons.

Reference for simulation-and-refitting diagnostics:
https://florianhartig.r-universe.dev/DHARMa/doc/DHARMa.html
"""
function simulateCNABackgrounds(df::AbstractDataFrame; models=(:nb2, :nb2_mle),
                                nSim=199, q=0.05, seed=2026, coverage=0.95,
                                fitOptions=(;), checkpoint=nothing, progressEvery=10)
    nSim isa Integer && nSim > 0 || throw(ArgumentError("nSim must be a positive integer"))
    isfinite(q) && 0 < q < 1 || throw(ArgumentError("q must be between zero and one"))
    seed isa Integer && 0 <= seed <= 1_000_000_000 || throw(ArgumentError("seed must be an integer in [0, 10^9]"))
    isfinite(coverage) && 0 < coverage < 1 || throw(ArgumentError("coverage must be between zero and one"))
    progressEvery isa Integer && progressEvery >= 0 || throw(ArgumentError("progressEvery must be a nonnegative integer"))
    fitOptions isa NamedTuple || throw(ArgumentError("fitOptions must be a NamedTuple"))
    any(key -> key in (:models, :q), keys(fitOptions)) && throw(ArgumentError("pass models and q directly"))
    # Record clipping defaults explicitly, so specifying the same defaults on
    # an interactive rerun does not invalidate a compatible checkpoint.
    defaultOptions = (; c=1.345, dispersionC=2.5)
    fitOptions = merge(defaultOptions, fitOptions)
    model_id = models === :all ? collect(keys(CNABackgrounds.nb2Configurations)) :
        models isa Symbol ? [models] : collect(models)
    !isempty(model_id) && all(model -> model in keys(CNABackgrounds.nb2Configurations), model_id) &&
        allunique(model_id) || throw(ArgumentError("select distinct NB2 configurations"))
    dfInput = select(df, :cell_line, :cell_population, :chrom, :total, :chrom_size)
    # In this dataset chromosome identity determines exposure. Refuse silently
    # mixing incompatible lengths in the per-chromosome summary.
    all(dfChrom -> all(==(first(dfChrom.chrom_size)), dfChrom.chrom_size), groupby(dfInput, :chrom)) ||
        throw(ArgumentError("each chromosome must have a consistent length"))
    any(dfClone -> !allunique(dfClone.chrom), groupby(dfInput, [:cell_line, :cell_population])) &&
        throw(ArgumentError("each clone must have at most one row per chromosome"))
    # Do not extend summaries produced by the previous numerical fitters.
    settings = (version=2, models=Tuple(model_id), q=q, seed=seed, fitOptions=fitOptions)
    observed = DataFrame()
    replicates = DataFrame()
    if checkpoint !== nothing && isfile(checkpoint)
        cached = deserialize(checkpoint)
        cachedSettings = (; cached.settings...,
                           fitOptions=merge(defaultOptions, cached.settings.fitOptions))
        isequal(cachedSettings, settings) && isequal(cached.input, dfInput) ||
            throw(ArgumentError("checkpoint input/settings differ; use a new checkpoint path"))
        observed = cached.observed
        replicates = cached.replicates
    end
    function saveCheckpoint()
        checkpoint === nothing && return
        mkpath(dirname(abspath(checkpoint)))
        temporaryPath = checkpoint * ".tmp"
        serialize(temporaryPath, (settings=settings, input=dfInput, observed=observed, replicates=replicates))
        mv(temporaryPath, checkpoint; force=true)
    end
    for model in model_id
        fits = fitCNABackgrounds(dfInput; models=model, q=q, fitOptions...)
        checkConvergence(fits, model, "observed data")
        if nrow(observed) == 0 || !(model in observed.model)
            append!(observed, diagnosticSummary(fits.chromosomes, model, rand(MersenneTwister(seed), nrow(dfInput))); cols=:union)
        end
        distribution_rid = [CNABackgrounds.RobustNB2.nb2Distribution(
            row[Symbol(model, "_rate")] * row.chrom_size, row[Symbol(model, "_dispersion")])
            for row in eachrow(fits.chromosomes)]
        completed = nrow(replicates) == 0 ? 0 : maximum(
            replicates.simulation[replicates.model .== model]; init=0)
        modelSeed = seed + 100_000 * findfirst(==(model), CNABackgrounds.backgroundModels)
        dfSimulated = select(dfInput, :cell_line, :cell_population, :chrom, :total, :chrom_size)
        for sid in (completed + 1):nSim
            countRng = MersenneTwister(modelSeed + sid)
            dfSimulated[!, :total] = [rand(countRng, d) for d in distribution_rid]
            simulatedFits = fitCNABackgrounds(dfSimulated; models=model, q=q, fitOptions...)
            checkConvergence(simulatedFits, model, "simulation $sid")
            uniform_rid = rand(MersenneTwister(modelSeed + sid + 10_000_000), nrow(dfInput))
            summary = diagnosticSummary(simulatedFits.chromosomes, model, uniform_rid)
            summary[!, :simulation] = fill(sid, nrow(summary))
            append!(replicates, summary; cols=:union)
            saveCheckpoint()
            if progressEvery > 0 && (sid % progressEvery == 0 || sid == nSim)
                @info "CNA bootstrap" model simulation=sid total=nSim
            end
        end
    end
    saveCheckpoint()
    # Requesting fewer replicates than a checkpoint contains uses its prefix.
    selected = subset(replicates, :simulation => ByRow(<=(nSim)))
    return (observed=observed, replicates=selected,
            comparison=simulationComparison(observed, selected, coverage),
            settings=(; settings..., nSim=nSim, coverage=coverage))
end

end # module
