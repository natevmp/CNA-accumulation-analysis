module CNABackgrounds

using DataFrames
using Distributions

include("robustPoisson.jl")
include("robustNB2.jl")

export fitCNABackgrounds, backgroundModels, backgroundModelLabel

# Stable prefixes are also the configuration identifiers accepted by `models`.
# Existing `nb2_` fields continue to describe clipping of both equations.
const nb2Configurations = (
    nb2=(method=:moments, rateClipping=true, dispersionClipping=true),
    nb2_rate_only=(method=:moments, rateClipping=true, dispersionClipping=false),
    nb2_dispersion_only=(method=:moments, rateClipping=false, dispersionClipping=true),
    nb2_unclipped=(method=:moments, rateClipping=false, dispersionClipping=false),
    nb2_mle=(method=:mle, rateClipping=false, dispersionClipping=false),
)
const backgroundModels = (:poisson, keys(nb2Configurations)...)
const modelLabels = (
    poisson="Poisson (rate clipped)",
    nb2="NB2 (rate and dispersion clipped)",
    nb2_rate_only="NB2 (rate clipped)",
    nb2_dispersion_only="NB2 (dispersion clipped)",
    nb2_unclipped="NB2 (unclipped moments)",
    nb2_mle="NB2 (joint MLE)",
)
backgroundModelLabel(model::Symbol) = getproperty(modelLabels, model)

# @h2 Background grouping -----------------------------------
function backgroundKeys(background::Symbol)
    background == :clone && return [:cell_line, :cell_population]
    background == :cell_line && return [:cell_line]
    throw(ArgumentError("background must be :clone or :cell_line"))
end

# Explicit field mappings keep the two documented DataFrame schemas parallel.
const poissonCloneColumns = (
    :poisson_rate_mle => :poisson_rate_mle,
    :robust_rate => :poisson_rate,
    :robust_to_mle_ratio => :poisson_to_mle_ratio,
    :robust_alpha => :poisson_lograte,
    :robust_converged => :poisson_converged,
    :robust_iterations => :poisson_iterations,
    :n_chromosomes => :poisson_n_chromosomes,
    :rate_clip_threshold => :poisson_rate_clip_threshold,
    :rate_clip_count => :poisson_rate_clip_count,
    :rate_clip_fraction => :poisson_rate_clip_fraction,
    :rate_clip_expected_fraction => :poisson_rate_clip_expected_fraction,
)
const nb2CloneColumns = (
    :robust_rate => :rate,
    :dispersion => :dispersion,
    :dispersion_status => :dispersion_status,
    :robust_converged => :converged,
    :fit_method => :fit_method,
    :rate_clipping => :rate_clipping,
    :dispersion_clipping => :dispersion_clipping,
    :loglikelihood => :loglikelihood,
    :optimizer_iterations => :optimizer_iterations,
    :n_chromosomes => :n_chromosomes,
    :rate_clip_threshold => :rate_clip_threshold,
    :dispersion_clip_threshold => :dispersion_clip_threshold,
    :rate_clip_count => :rate_clip_count,
    :rate_clip_fraction => :rate_clip_fraction,
    :rate_clip_expected_fraction => :rate_clip_expected_fraction,
    :dispersion_clip_count => :dispersion_clip_count,
    :dispersion_clip_fraction => :dispersion_clip_fraction,
    :dispersion_clip_expected_fraction => :dispersion_clip_expected_fraction,
)
const chromosomeColumns = (
    :robust_rate_loo => :rate_loo,
    :robust_expected => :expected,
    :robust_residual => :residual,
    :robust_weight => :weight,
    :count_difference => :count_difference,
    :enrichment_score => :enrichment_score,
    :depletion_score => :depletion_score,
    :two_sided_score => :two_sided_score,
    :direction => :direction,
    :rate_clipped => :rate_clipped,
    :rate_clip_probability => :rate_clip_probability,
    :reference_count_loo => :reference_count_loo,
    :rate_clip_count_loo => :rate_clip_count_loo,
    :rate_clip_fraction_loo => :rate_clip_fraction_loo,
    :rate_clip_expected_fraction_loo => :rate_clip_expected_fraction_loo,
)

"""
    fitCNABackgrounds(df; background=:clone, models=(:poisson, :nb2), q=0.02, c=1.345,
                      dispersionC=2.5, tol=1e-8, dispersionTol=1e-6,
                      maxiter=200, mleTol=1e-10, mleMaxiter=2000) -> NamedTuple

Fit selected count backgrounds side by side. Requires clone identifiers
`cell_line, cell_population`, counts `total`, and positive lengths `chrom_size`.
Returns `(clones, chromosomes)` as new DataFrames without changing input rows.
`background=:cell_line` pools all populations in each cell line without
collapsing observations. Its `clones` summaries have no `cell_population` key;
`*_n_chromosomes` counts clone×chromosome observations, not distinct chromosomes.

`models=:all` fits Poisson and all five NB2 configurations:
- `:nb2`: rate and dispersion clipping (the existing default NB2 fit).
- `:nb2_rate_only`: rate clipping, ordinary Pearson dispersion moments.
- `:nb2_dispersion_only`: unclipped rate score, dispersion clipping.
- `:nb2_unclipped`: both estimating equations unclipped, still a moment fit.
- `:nb2_mle`: joint rate/dispersion maximum likelihood using Optim.jl.

A tuple or single model identifier selects only those fits, avoiding the cost
of unused configurations. `backgroundModels` lists all identifiers. `c` and
`dispersionC` control enabled clipping; disabled modes use exact unbounded
equations, not large finite caps. `mleTol`/`mleMaxiter` control the optimizer.

New model fields use their configuration as a prefix; input columns are retained.
On annotated input, selected model fields are refreshed on reruns.
Full-background rates, NB2 dispersion, and convergence diagnostics are repeated on
the chromosome rows for direct querying. `*_rate_loo`, `*_dispersion_loo`,
`*_expected`, `*_variance`, `*_CI`, tail scores and directions use fits made
without the target row only. `*_CI` holds central `(1-q)` prediction
intervals as `Tuple{Int,Int}`; `*_within_interval` checks interval membership.
`*_outlier` flags `*_two_sided_score < q` for exploratory inspection. All
intervals and scores condition on fitted parameters; they are uncalibrated
and have no multiple-testing correction. Residuals and Huber weights use the
full fit. These prefixed columns are a documented output schema.

`*_rate_clipped` and `*_dispersion_clipped` are Boolean flags for clipping
at the full fit. Clone summaries report `*_clip_count`, `*_clip_fraction`,
and `*_clip_expected_fraction`; these are also repeated in `chromosomes`.
`*_clip_*_loo` summarizes clipping among the reference chromosomes used for
each target's final leave-one-out fit. Clipping is a fitting diagnostic, not
an outlier decision. Expected fractions describe model clipping at the fitted
parameters and do not constitute calibrated tests.

NB2 uses `Var(N) = μ + nb2_dispersion*μ^2`. Its zero-dispersion boundary is
Poisson. All-zero references have mean zero and unidentified NB2 dispersion
(`missing`, also recorded in `nb2_dispersion_status[_loo]`).
"""
function fitCNABackgrounds(df::AbstractDataFrame; background::Symbol=:clone,
                           models=(:poisson, :nb2),
                           q=0.02, c=1.345, dispersionC=2.5, tol=1e-8,
                           dispersionTol=1e-6, maxiter=200,
                           mleTol=1e-10, mleMaxiter=2000)
    groupColumn_id = backgroundKeys(background)
    isfinite(q) && 0 < q < 1 || throw(ArgumentError("q must lie strictly between zero and one"))
    model_id = models === :all ? collect(backgroundModels) :
        models isa Symbol ? [models] : collect(models)
    !isempty(model_id) && all(model -> model in backgroundModels, model_id) ||
        throw(ArgumentError("models must select from $backgroundModels, or be :all"))
    length(unique(model_id)) == length(model_id) || throw(ArgumentError("models must not repeat configurations"))
    requiredColumns = (:cell_line, :cell_population, :total, :chrom_size)
    all(column -> column in propertynames(df), requiredColumns) ||
        throw(ArgumentError("DataFrame must contain $requiredColumns"))
    # Fit only the required data, avoiding copies of every existing model field
    # for each configuration when an annotated dfCNA is fitted again.
    dfInput = select(df, requiredColumns...; copycols=false)
    dfClones = unique(select(dfInput, groupColumn_id))
    dfChromosomes = DataFrame(df)

    for model in model_id
        if model == :poisson
            fits = RobustPoisson.robustPoissonBackground(dfInput;
                groupColumns=groupColumn_id, c, tol, maxiter)
            dfSummary = select(fits.clones, groupColumn_id..., poissonCloneColumns...)
        else
            config = getproperty(nb2Configurations, model)
            fits = RobustNB2.robustNB2Background(dfInput; config..., c, dispersionC,
                groupColumns=groupColumn_id, tol, dispersionTol, maxiter, mleTol, mleMaxiter)
            mapping_id = [source => Symbol(model, "_", suffix) for (source, suffix) in nb2CloneColumns]
            dfSummary = select(fits.clones, groupColumn_id..., mapping_id...)
        end
        leftjoin!(dfClones, dfSummary; on=groupColumn_id)
        for (source, suffix) in chromosomeColumns
            dfChromosomes[!, Symbol(model, "_", suffix)] = copy(fits.chromosomes[!, source])
        end
        if model == :poisson
            dfChromosomes[!, :poisson_variance] = copy(fits.chromosomes.robust_expected)
        else
            for column in (:variance, :dispersion_loo, :dispersion_status_loo, :converged_loo,
                           :dispersion_clipped, :dispersion_clip_probability,
                           :dispersion_clip_count_loo, :dispersion_clip_fraction_loo,
                           :dispersion_clip_expected_fraction_loo)
                dfChromosomes[!, Symbol(model, "_", column)] = copy(fits.chromosomes[!, column])
            end
        end
    end

    # Look up clone rows instead of joining the chromosome table, preserving
    # its order and allowing existing model columns to be refreshed on reruns.
    cloneLookup = Dict(Tuple(row[column] for column in groupColumn_id) => cid
                       for (cid, row) in enumerate(eachrow(dfClones)))
    cloneId_rid = [cloneLookup[Tuple(row[column] for column in groupColumn_id)]
                   for row in eachrow(dfChromosomes)]
    for column in propertynames(dfClones)
        column in groupColumn_id && continue
        dfChromosomes[!, column] = dfClones[cloneId_rid, column]
    end

    for model in model_id
        interval_rid = Tuple{Int, Int}[]
        μ_rid = dfChromosomes[!, Symbol(model, "_expected")]
        dispersion_rid = model == :poisson ? nothing : dfChromosomes[!, Symbol(model, "_dispersion_loo")]
        for rid in eachindex(μ_rid)
            d = model == :poisson ? Poisson(μ_rid[rid]) :
                RobustNB2.nb2Distribution(μ_rid[rid], dispersion_rid[rid])
            push!(interval_rid, (Int(quantile(d, q / 2)), Int(quantile(d, 1 - q / 2))))
        end
        dfChromosomes[!, Symbol(model, "_CI")] = interval_rid
        dfChromosomes[!, Symbol(model, "_within_interval")] =
            [interval[1] <= total <= interval[2] for (interval, total) in zip(interval_rid, dfChromosomes.total)]
        dfChromosomes[!, Symbol(model, "_outlier")] = dfChromosomes[!, Symbol(model, "_two_sided_score")] .< q
    end
    for table in (dfClones, dfChromosomes)
        table[!, :background] = fill(background, nrow(table))
    end
    return (clones=dfClones, chromosomes=dfChromosomes)
end

end # module
