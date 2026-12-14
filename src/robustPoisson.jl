module RobustPoisson

using DataFrames
using Distributions

include("backgroundKeys.jl")
include("clippingDiagnostics.jl")
using .CountClipping: clippingDiagnostics

export fitRobustPoissonRate, robustPoissonBackground

# Exact E[Huber((Y - μ)/sqrt(μ))] for Y ~ Poisson(μ).
# Cantoni & Ronchetti (2001), Appendix A:
# https://doi.org/10.1198/016214501753209004
function huberPoissonExpectation(μ::Float64, c::Float64)
    s = sqrt(μ)
    lower = floor(Int, μ - c * s)
    upper = floor(Int, μ + c * s)
    d = Poisson(μ)
    return c * (ccdf(d, upper) - cdf(d, lower)) +
           s * (pdf(d, lower) - pdf(d, upper))
end

function checkedData(nCNA_cid, chrSize_cid)
    length(nCNA_cid) == length(chrSize_cid) ||
        throw(ArgumentError("counts and lengths must have the same length"))
    isempty(nCNA_cid) && throw(ArgumentError("at least one chromosome is required"))
    all(y -> y isa Real && isfinite(y) && y >= 0 && isinteger(y), nCNA_cid) ||
        throw(ArgumentError("counts must be finite nonnegative integers"))
    all(x -> x isa Real && isfinite(x) && x > 0, chrSize_cid) ||
        throw(ArgumentError("chromosome lengths must be finite and positive"))
    return Float64.(nCNA_cid), Float64.(chrSize_cid)
end

"""
    fitRobustPoissonRate(nCNA_cid, chrSize_cid; c=1.345, tol=1e-10, maxiter=200)

Fit `Nᵢ ~ Poisson(rate * lengthᵢ)` using the bias-corrected Huber
Mallows quasi-likelihood estimating equation. This is the intercept-only,
log-exposure version of Cantoni–Ronchetti Mqle with no design downweighting.
Returns the robust `rate`, ordinary Poisson MLE `ordinary_rate`, log-rate
`alpha`, convergence flag, and iteration count. Rates are per base pair when
lengths are in base pairs. All-zero counts give the boundary estimate zero.
The ordinary MLE is `sum(nCNA_cid)/sum(chrSize_cid)`, distinct from an OLS slope.
The `_cid` suffix denotes the shared chromosome index of the input vectors.
"""
function fitRobustPoissonRate(nCNA_cid, chrSize_cid; c=1.345, tol=1e-10, maxiter=200)
    isfinite(c) && c > 0 || throw(ArgumentError("c must be finite and positive"))
    isfinite(tol) && tol > 0 || throw(ArgumentError("tol must be finite and positive"))
    maxiter > 0 || throw(ArgumentError("maxiter must be positive"))
    nCNA_cid, chrSize_cid = checkedData(nCNA_cid, chrSize_cid)
    ordinaryRate = sum(nCNA_cid) / sum(chrSize_cid)
    if all(iszero, nCNA_cid)
        return (rate=0.0, ordinary_rate=0.0, alpha=-Inf, converged=true, iterations=0)
    end

    # Scale exposure internally so exp(a) is a mean chromosome count, avoiding
    # numerical work with slopes of order 1e-8. Return rates in the input units.
    exposureScale = sum(chrSize_cid) / length(chrSize_cid)
    exposure_cid = chrSize_cid ./ exposureScale
    # Reuse only model expectations; accumulate observations in their input order.
    exposure_uid = unique(exposure_cid)
    uidLookup = Dict(x => uid for (uid, x) in enumerate(exposure_uid))
    uid_cid = [uidLookup[x] for x in exposure_cid]
    correction_uid = similar(exposure_uid)
    _cid = eachindex(nCNA_cid)
    tuning = Float64(c)
    function score(a)
        rateScaled = exp(a)
        for uid in eachindex(exposure_uid)
            correction_uid[uid] = huberPoissonExpectation(rateScaled * exposure_uid[uid], tuning)
        end
        scoreValue = 0.0
        for cid in _cid
            μ = rateScaled * exposure_cid[cid]
            s = sqrt(μ)
            z = (nCNA_cid[cid] - μ) / s
            scoreValue += s * (clamp(z, -tuning, tuning) -
                          correction_uid[uid_cid[cid]])
        end
        return scoreValue
    end

    center = log(ordinaryRate * exposureScale)
    lower, upper = center - 2.0, center + 2.0
    for _ in 1:maxiter
        score(lower) > 0 && break
        lower -= 2.0
    end
    for _ in 1:maxiter
        score(upper) < 0 && break
        upper += 2.0
    end
    score(lower) > 0 && score(upper) < 0 ||
        error("Could not bracket the robust Poisson estimating-equation root")

    # Bisection solves the scalar equation without additional dependencies.
    for iteration in 1:maxiter
        midpoint = (lower + upper) / 2
        value = score(midpoint)
        if value == 0 || upper - lower <= tol
            rate = exp(midpoint) / exposureScale
            return (rate=rate, ordinary_rate=ordinaryRate, alpha=log(rate),
                    converged=true, iterations=iteration)
        end
        if value > 0
            lower = midpoint
        else
            upper = midpoint
        end
    end
    error("Robust Poisson rate did not converge within $maxiter iterations")
end

"""
    robustPoissonBackground(df; groupColumns=backgroundKeys(:clone, df),
                            c=1.345, tol=1e-10, maxiter=200) -> NamedTuple

Fit each background identified by `groupColumns` (line, treatment if present, and population by default).
Requires `total` (CNA counts) and `chrom_size` (positive lengths).
Returns `(clones, chromosomes)` as new DataFrames, preserving input row order.

`clones` contains ordinary Poisson and robust background rates, their ratio,
and fitting diagnostics. `chromosomes` contains full-fit residuals/weights,
leave-one-out robust rates and expected counts, inclusive lower/upper Poisson
tail probabilities (`depletion_score`, `enrichment_score`), a doubled-minimum
two-sided score, count differences, and directions. Tail scores treat the
estimated rate as fixed; they are NOT calibrated or multiplicity-adjusted
p-values. The Huber weights describe fitting influence, not outlier decisions.
`rate_clipped` and `rate_clip_probability` diagnose each chromosome at the
full fit. Clone summaries report the clipped count/fraction and the fraction
expected under the fitted model. `rate_clip_*_loo` reports clipping among the
reference chromosomes at each final leave-one-out fit, excluding the target.
Clipping diagnostics describe final fits, not temporary solver evaluations.
Documented output fields and DataFrame column names retain their existing schema.
"""
function robustPoissonBackground(df::AbstractDataFrame;
                                 groupColumns=backgroundKeys(:clone, df),
                                 c=1.345, tol=1e-10, maxiter=200)
    requiredColumns = (groupColumns..., :total, :chrom_size)
    all(col -> col in propertynames(df), requiredColumns) ||
        throw(ArgumentError("DataFrame must contain $requiredColumns"))
    checkedData(df.total, df.chrom_size)
    dfChromosomes = DataFrame(df)
    n = nrow(dfChromosomes)
    for column in (:robust_rate_loo, :robust_expected, :robust_residual,
                   :robust_weight, :count_difference, :enrichment_score,
                   :depletion_score, :two_sided_score, :rate_clip_probability,
                   :rate_clip_fraction_loo, :rate_clip_expected_fraction_loo)
        dfChromosomes[!, column] = zeros(n)
    end
    dfChromosomes[!, :rate_clipped] = falses(n)
    dfChromosomes[!, :rate_clip_count_loo] = zeros(Int, n)
    dfChromosomes[!, :reference_count_loo] = zeros(Int, n)
    dfChromosomes[!, :direction] = fill(:expected, n)
    cloneSummary_id = NamedTuple[] # One summary per clone index.

    for dfClone in groupby(dfChromosomes, groupColumns)
        nCNA_cid, chrSize_cid = checkedData(dfClone.total, dfClone.chrom_size)
        length(nCNA_cid) >= 2 || throw(ArgumentError("leave-one-out fitting requires at least two observations per background"))
        fit = fitRobustPoissonRate(nCNA_cid, chrSize_cid; c, tol, maxiter)
        diagnostics = clippingDiagnostics(nCNA_cid, chrSize_cid, fit.rate, 0.0; c)
        push!(cloneSummary_id, (;
            (column => dfClone[1, column] for column in groupColumns)...,
            poisson_rate_mle=fit.ordinary_rate, robust_rate=fit.rate,
            robust_to_mle_ratio=fit.ordinary_rate == 0 ? missing : fit.rate / fit.ordinary_rate,
            robust_alpha=fit.alpha, robust_converged=fit.converged,
            robust_iterations=fit.iterations,
            n_chromosomes=length(nCNA_cid), rate_clip_threshold=Float64(c),
            rate_clip_count=diagnostics.rate_clip_count,
            rate_clip_fraction=diagnostics.rate_clip_fraction,
            rate_clip_expected_fraction=diagnostics.rate_clip_expected_fraction,
        ))

        _cid = eachindex(nCNA_cid)
        for cid in _cid
            # Full-fit diagnostics use the same residuals as the estimator.
            z = diagnostics.residual_cid[cid]
            dfClone.robust_residual[cid] = z
            dfClone.robust_weight[cid] = z == 0 ? 1.0 : min(1.0, c / abs(z))
            dfClone.rate_clipped[cid] = diagnostics.rateClipped_cid[cid]
            dfClone.rate_clip_probability[cid] = diagnostics.rateClipProbability_cid[cid]

            keep_cid = _cid .!= cid
            loo = fitRobustPoissonRate(nCNA_cid[keep_cid], chrSize_cid[keep_cid]; c, tol, maxiter)
            looDiagnostics = clippingDiagnostics(nCNA_cid[keep_cid], chrSize_cid[keep_cid], loo.rate, 0.0; c)
            dfClone.reference_count_loo[cid] = count(keep_cid)
            dfClone.rate_clip_count_loo[cid] = looDiagnostics.rate_clip_count
            dfClone.rate_clip_fraction_loo[cid] = looDiagnostics.rate_clip_fraction
            dfClone.rate_clip_expected_fraction_loo[cid] = looDiagnostics.rate_clip_expected_fraction
            μ = loo.rate * chrSize_cid[cid]
            d = Poisson(μ)
            low = cdf(d, nCNA_cid[cid])
            high = ccdf(d, nCNA_cid[cid] - 1)
            dfClone.robust_rate_loo[cid] = loo.rate
            dfClone.robust_expected[cid] = μ
            dfClone.count_difference[cid] = nCNA_cid[cid] - μ
            dfClone.depletion_score[cid] = low
            dfClone.enrichment_score[cid] = high
            dfClone.two_sided_score[cid] = min(1.0, 2 * min(low, high))
            dfClone.direction[cid] = nCNA_cid[cid] > μ ? :enriched : nCNA_cid[cid] < μ ? :depleted : :expected
        end
    end
    return (clones=DataFrame(cloneSummary_id), chromosomes=dfChromosomes)
end

end # module
