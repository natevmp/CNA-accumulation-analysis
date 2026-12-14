module RobustNB2

using DataFrames
using Distributions

include("backgroundKeys.jl")
include("clippingDiagnostics.jl")
using .CountClipping: clippingDiagnostics

export fitRobustNB2, fitNB2MLE, robustNB2Background, nb2Distribution

"""
    nb2Distribution(μ, dispersion)

Count distribution with mean `μ` and variance `μ + dispersion * μ^2`.
Dispersion zero uses the exact Poisson limit. A zero mean is a point mass at
zero, including when dispersion is unidentified (`missing`).
Distributions.jl uses `NegativeBinomial(shape, probability)`:
https://juliastats.org/Distributions.jl/latest/univariate/#Distributions.NegativeBinomial
"""
function nb2Distribution(μ::Real, dispersion)
    isfinite(μ) && μ >= 0 || throw(ArgumentError("mean must be finite and nonnegative"))
    μ == 0 && return Poisson(0.0)
    dispersion isa Real && isfinite(dispersion) && dispersion >= 0 ||
        throw(ArgumentError("dispersion must be finite and nonnegative for a positive mean"))
    dispersion == 0 && return Poisson(Float64(μ))
    return NegativeBinomial(inv(Float64(dispersion)), inv(1 + dispersion * μ))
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

include("nb2MLE.jl")

# Exact clipped moments from two tail probabilities and two boundary PMFs.
# For NB shape k=1/a, F_{k+1}(u-1) = F_k(u) - (1+a*u)*p_k(u).
# Applying this identity twice removes CDF evaluations at shifted shapes;
# the same boundary expressions also hold in the Poisson limit a=0.
function huberMoments(μ::Float64, dispersion::Float64, c::Float64)
    isinf(c) && return (first=0.0, second=1.0)
    variance = μ + dispersion * μ^2
    s = sqrt(variance)
    lower = floor(Int, μ - c * s)
    upper = floor(Int, μ + c * s)
    d = nb2Distribution(μ, dispersion)
    below, above = cdf(d, lower), ccdf(d, upper)
    mass = upper == lower ? 0.0 : max(0.0, 1 - below - above)
    lowerMass = (1 + dispersion * lower) * pdf(d, lower)
    upperMass = (1 + dispersion * upper) * pdf(d, upper)
    expectedHuber = c * (above - below) + (μ / s) * (lowerMass - upperMass)
    expectedSquare = c^2 * (below + above) + mass +
        ((lower + 1 + (dispersion - 1) * μ) * lowerMass -
         (upper + 1 + (dispersion - 1) * μ) * upperMass) / (1 + dispersion * μ)
    return (first=expectedHuber, second=clamp(expectedSquare, 0.0, c^2))
end

function brentRoot(score, lower, upper; tol, maxiter,
                   lowerValue=score(lower), upperValue=score(upper))
    lowerValue >= 0 && upperValue <= 0 || error("Could not bracket the NB2 estimating-equation root")
    a, b, fa, fb = lower, upper, lowerValue, upperValue
    fa == 0 && return a
    fb == 0 && return b
    if abs(fa) < abs(fb)
        a, b, fa, fb = b, a, fb, fa
    end
    c, fc, d = a, fa, a
    bisected = true
    for iteration in 1:maxiter
        abs(b - a) <= tol && return (a + b) / 2
        if fa != fc && fb != fc
            s = a * fb * fc / ((fa - fb) * (fa - fc)) +
                b * fa * fc / ((fb - fa) * (fb - fc)) +
                c * fa * fb / ((fc - fa) * (fc - fb))
        else
            s = b - fb * (b - a) / (fb - fa)
        end
        # Reject interpolation outside the safeguarded bracket or without
        # sufficient progress; bisection then guarantees bracket contraction.
        bound = (3a + b) / 4
        if !(min(bound, b) < s < max(bound, b)) ||
            (bisected && abs(s - b) >= abs(b - c) / 2) ||
            (!bisected && abs(s - b) >= abs(c - d) / 2) ||
            (bisected && abs(b - c) < tol) ||
            (!bisected && abs(c - d) < tol)
            s = (a + b) / 2
            bisected = true
        else
            bisected = false
        end
        fs = score(s)
        fs == 0 && return s
        d, c, fc = c, b, fb
        if signbit(fa) != signbit(fs)
            b, fb = s, fs
        else
            a, fa = s, fs
        end
        if abs(fa) < abs(fb)
            a, b, fa, fb = b, a, fb, fa
        end
    end
    error("NB2 estimating-equation root did not converge within $maxiter iterations")
end

function fitRate(nCNA_cid, exposure_cid, dispersion, exposure_uid, uid_cid,
                 correction_uid; c, tol, maxiter)
    center = log(sum(nCNA_cid) / sum(exposure_cid))
    function score(logRate)
        rate = exp(logRate)
        if !isinf(c)
            for uid in eachindex(exposure_uid)
                correction_uid[uid] = huberMoments(rate * exposure_uid[uid], dispersion, c).first
            end
        end
        value = 0.0
        for cid in eachindex(nCNA_cid)
            μ = rate * exposure_cid[cid]
            if isinf(c)
                # Exact unclipped NB2 rate score; no distribution moments needed.
                value += (nCNA_cid[cid] - μ) / (1 + dispersion * μ)
                continue
            end
            s = sqrt(μ + dispersion * μ^2)
            z = (nCNA_cid[cid] - μ) / s
            correction = correction_uid[uid_cid[cid]]
            value += (μ / s) * (clamp(z, -c, c) - correction)
        end
        return value
    end
    lower, upper = center - 2, center + 2
    lowerValue = score(lower)
    for _ in 1:maxiter
        lowerValue > 0 && break
        lower -= 2
        lowerValue = score(lower)
    end
    upperValue = score(upper)
    for _ in 1:maxiter
        upperValue < 0 && break
        upper += 2
        upperValue = score(upper)
    end
    return exp(brentRoot(score, lower, upper; tol, maxiter, lowerValue, upperValue))
end

"""
    fitRobustNB2(nCNA_cid, chrSize_cid; c=1.345, dispersionC=2.5,
                 tol=1e-8, dispersionTol=1e-6, maxiter=200)

Fit the origin-constrained mean `μᵢ = rate * lengthᵢ` and a clone-specific NB2
dispersion `a >= 0`, with `Var(Nᵢ) = μᵢ + a*μᵢ^2`.

The rate solves a bias-corrected Huber quasi-score:
`sum(μᵢ/sᵢ * (ψ(zᵢ) - E[ψ(Zᵢ)])) = 0`, where `sᵢ^2 = Var(Nᵢ)`.
Dispersion solves the bounded Pearson-moment equation
`sum(min(zᵢ^2, dispersionC^2) - E[min(Zᵢ^2, dispersionC^2)]) = 0`,
profiling the robust rate at each trial dispersion. Both corrections are
computed under the trial NB2 distribution, making the equations Fisher
consistent at the model. This is a bounded-moment dispersion estimator,
not maximum likelihood or Aeberhard et al.'s weighted-likelihood estimator.
No finite-sample correction or inference calibration is applied.
Use `c=Inf` to disable rate clipping, or `dispersionC=Inf` to disable
dispersion clipping. The latter solves `sum(zᵢ^2 - 1) = 0` exactly; even with
both modes disabled this remains a moment fit, not joint maximum likelihood.

If the dispersion score is nonpositive at zero, the estimate is the Poisson
boundary. All-zero counts give rate zero and unidentified dispersion
(`missing`). `dispersion_status` records these cases. `dispersionTol` controls
the bracket width in `log1p(dispersion)`; `tol` controls log-rate precision.
The `_cid` suffix denotes the shared chromosome index of the input vectors.
"""
function fitRobustNB2(nCNA_cid, chrSize_cid; c=1.345, dispersionC=2.5,
                      tol=1e-8, dispersionTol=1e-6, maxiter=200)
    for (name, value) in ((:c, c), (:dispersionC, dispersionC))
        value > 0 || throw(ArgumentError("$name must be positive (Inf disables clipping)"))
    end
    for (name, value) in ((:tol, tol), (:dispersionTol, dispersionTol))
        isfinite(value) && value > 0 || throw(ArgumentError("$name must be finite and positive"))
    end
    maxiter isa Integer && maxiter > 0 || throw(ArgumentError("maxiter must be a positive integer"))
    nCNA_cid, chrSize_cid = checkedData(nCNA_cid, chrSize_cid)
    length(nCNA_cid) >= 2 || throw(ArgumentError("estimating rate and dispersion requires at least two chromosomes"))
    if all(iszero, nCNA_cid)
        return (rate=0.0, dispersion=missing, converged=true, dispersion_status=:unidentified)
    end
    exposureScale = sum(chrSize_cid) / length(chrSize_cid)
    exposure_cid = chrSize_cid ./ exposureScale
    # Reuse only model expectations; accumulate observations in their input order.
    exposure_uid = unique(exposure_cid)
    uidLookup = Dict(x => uid for (uid, x) in enumerate(exposure_uid))
    uid_cid = [uidLookup[x] for x in exposure_cid]
    correction_uid = similar(exposure_uid)
    tuning, scaleTuning = Float64(c), Float64(dispersionC)
    function profile(logDispersion)
        # Separate names keep these temporaries local to the closure; sharing
        # the outer rate/value bindings would box every scalar calculation.
        dispersion = expm1(logDispersion)
        trialRate = fitRate(nCNA_cid, exposure_cid, dispersion, exposure_uid, uid_cid,
                            correction_uid; c=tuning, tol, maxiter)
        if !isinf(scaleTuning)
            for uid in eachindex(exposure_uid)
                correction_uid[uid] = huberMoments(trialRate * exposure_uid[uid], dispersion, scaleTuning).second
            end
        end
        spreadScore = 0.0
        for cid in eachindex(nCNA_cid)
            μ = trialRate * exposure_cid[cid]
            z = (nCNA_cid[cid] - μ) / sqrt(μ + dispersion * μ^2)
            correction = isinf(scaleTuning) ? 1.0 : correction_uid[uid_cid[cid]]
            spreadScore += min(z^2, scaleTuning^2) - correction
        end
        return spreadScore, trialRate
    end

    value, rate = profile(0.0)
    if value <= 0
        return (rate=rate / exposureScale, dispersion=0.0, converged=true,
                dispersion_status=:poisson_boundary)
    end
    # Search outward from the Poisson boundary and solve the first sign change.
    lower, upper = 0.0, log1p(0.05)
    lowerValue = value
    upperValue = profile(upper)[1]
    for _ in 1:maxiter
        upperValue <= 0 && break
        lower = upper
        lowerValue = upperValue
        upper *= 2
        upper <= log1p(1e6) || error("Could not bracket NB2 dispersion below 1e6")
        upperValue = profile(upper)[1]
    end
    logDispersion = brentRoot(a -> profile(a)[1], lower, upper;
                              tol=dispersionTol, maxiter, lowerValue, upperValue)
    _, rate = profile(logDispersion)
    return (rate=rate / exposureScale, dispersion=expm1(logDispersion),
            converged=true, dispersion_status=:fitted)
end

"""
    robustNB2Background(df; groupColumns=backgroundKeys(:clone, df),
                        method=:moments, rateClipping=true,
                        dispersionClipping=true, kwargs...) -> NamedTuple

Fit NB2 backgrounds per `groupColumns` (line, treatment if present, and population by default).
Returns new `clones`
and `chromosomes` DataFrames. Full-fit fields are `robust_rate`, `dispersion`,
`dispersion_status`, `robust_converged`, `robust_residual`, and `robust_weight`.
`robust_rate_loo`, `dispersion_loo`, `dispersion_status_loo`, `robust_expected`,
`variance`, tail scores, and `direction` use a background fitted without the
target observation only; other populations' copies of that chromosome remain.
Tail scores hold both fitted parameters fixed and are
uncalibrated. Column names are a documented output schema.

`rate_clipped` and `dispersion_clipped` indicate full-fit residuals whose
absolute values exceed `c` and `dispersionC`, respectively. Matching
`*_clip_probability` fields give model probabilities. Clone summaries contain
counts, fractions and expected fractions. `*_clip_*_loo` summarizes clipping
among the reference chromosomes of each final held-out fit; it excludes the
target. Counts describe final fits, not temporary solver evaluations.
`method=:mle` instead fits rate and dispersion jointly with Optim.jl and
disables both clipping modes. `fit_method`, `loglikelihood`, and
`optimizer_iterations` describe the full fit; `converged_loo` records each
reference fit's convergence. Log likelihoods are comparable across methods
on the same clone, but are not goodness-of-fit or outlier tests.
"""
function robustNB2Background(df::AbstractDataFrame;
                             groupColumns=backgroundKeys(:clone, df), method=:moments,
                             rateClipping=true, dispersionClipping=true,
                             c=1.345, dispersionC=2.5, tol=1e-8,
                             dispersionTol=1e-6, maxiter=200,
                             mleTol=1e-10, mleMaxiter=2000)
    method in (:moments, :mle) || throw(ArgumentError("method must be :moments or :mle"))
    tuning = method == :mle || !rateClipping ? Inf : Float64(c)
    scaleTuning = method == :mle || !dispersionClipping ? Inf : Float64(dispersionC)
    fitBackground(nCNA_cid, chrSize_cid) = method == :mle ?
        fitNB2MLE(nCNA_cid, chrSize_cid; tol=mleTol, maxiter=mleMaxiter) :
        fitRobustNB2(nCNA_cid, chrSize_cid; c=tuning, dispersionC=scaleTuning,
                     tol, dispersionTol, maxiter)
    requiredColumns = (groupColumns..., :total, :chrom_size)
    all(col -> col in propertynames(df), requiredColumns) ||
        throw(ArgumentError("DataFrame must contain $requiredColumns"))
    checkedData(df.total, df.chrom_size)
    dfChromosomes = DataFrame(df)
    n = nrow(dfChromosomes)
    for column in (:robust_rate_loo, :robust_expected, :variance, :robust_residual,
                   :robust_weight, :count_difference, :enrichment_score,
                   :depletion_score, :two_sided_score, :rate_clip_probability,
                   :dispersion_clip_probability, :rate_clip_fraction_loo,
                   :rate_clip_expected_fraction_loo, :dispersion_clip_fraction_loo,
                   :dispersion_clip_expected_fraction_loo)
        dfChromosomes[!, column] = zeros(n)
    end
    for column in (:rate_clipped, :dispersion_clipped, :converged_loo)
        dfChromosomes[!, column] = falses(n)
    end
    for column in (:reference_count_loo, :rate_clip_count_loo, :dispersion_clip_count_loo)
        dfChromosomes[!, column] = zeros(Int, n)
    end
    dfChromosomes[!, :dispersion_loo] = Vector{Union{Missing, Float64}}(missing, n)
    dfChromosomes[!, :dispersion_status_loo] = fill(:unidentified, n)
    dfChromosomes[!, :direction] = fill(:expected, n)
    cloneSummary_id = NamedTuple[]

    for dfClone in groupby(dfChromosomes, groupColumns)
        nCNA_cid, chrSize_cid = checkedData(dfClone.total, dfClone.chrom_size)
        length(nCNA_cid) >= 3 || throw(ArgumentError("NB2 leave-one-out fitting requires at least three observations per background"))
        fit = fitBackground(nCNA_cid, chrSize_cid)
        diagnostics = clippingDiagnostics(nCNA_cid, chrSize_cid, fit.rate, fit.dispersion;
                                          c=tuning, dispersionC=scaleTuning)
        push!(cloneSummary_id, (;
            (column => dfClone[1, column] for column in groupColumns)...,
            robust_rate=fit.rate, dispersion=fit.dispersion,
            dispersion_status=fit.dispersion_status, robust_converged=fit.converged,
            fit_method=method, rate_clipping=isfinite(tuning),
            dispersion_clipping=isfinite(scaleTuning),
            loglikelihood=nb2LogLikelihood(nCNA_cid, chrSize_cid, fit.rate, fit.dispersion),
            optimizer_iterations=method == :mle ? fit.iterations : missing,
            n_chromosomes=length(nCNA_cid), rate_clip_threshold=tuning,
            dispersion_clip_threshold=scaleTuning,
            rate_clip_count=diagnostics.rate_clip_count,
            rate_clip_fraction=diagnostics.rate_clip_fraction,
            rate_clip_expected_fraction=diagnostics.rate_clip_expected_fraction,
            dispersion_clip_count=diagnostics.dispersion_clip_count,
            dispersion_clip_fraction=diagnostics.dispersion_clip_fraction,
            dispersion_clip_expected_fraction=diagnostics.dispersion_clip_expected_fraction,
        ))
        _cid = eachindex(nCNA_cid)
        for cid in _cid
            z = diagnostics.residual_cid[cid]
            dfClone.robust_residual[cid] = z
            dfClone.robust_weight[cid] = isinf(tuning) || z == 0 ? 1.0 : min(1.0, tuning / abs(z))
            dfClone.rate_clipped[cid] = diagnostics.rateClipped_cid[cid]
            dfClone.dispersion_clipped[cid] = diagnostics.dispersionClipped_cid[cid]
            dfClone.rate_clip_probability[cid] = diagnostics.rateClipProbability_cid[cid]
            dfClone.dispersion_clip_probability[cid] = diagnostics.dispersionClipProbability_cid[cid]

            keep_cid = _cid .!= cid
            loo = fitBackground(nCNA_cid[keep_cid], chrSize_cid[keep_cid])
            dfClone.converged_loo[cid] = loo.converged
            looDiagnostics = clippingDiagnostics(nCNA_cid[keep_cid], chrSize_cid[keep_cid], loo.rate, loo.dispersion;
                                                 c=tuning, dispersionC=scaleTuning)
            dfClone.reference_count_loo[cid] = count(keep_cid)
            dfClone.rate_clip_count_loo[cid] = looDiagnostics.rate_clip_count
            dfClone.rate_clip_fraction_loo[cid] = looDiagnostics.rate_clip_fraction
            dfClone.rate_clip_expected_fraction_loo[cid] = looDiagnostics.rate_clip_expected_fraction
            dfClone.dispersion_clip_count_loo[cid] = looDiagnostics.dispersion_clip_count
            dfClone.dispersion_clip_fraction_loo[cid] = looDiagnostics.dispersion_clip_fraction
            dfClone.dispersion_clip_expected_fraction_loo[cid] = looDiagnostics.dispersion_clip_expected_fraction
            μ = loo.rate * chrSize_cid[cid]
            d = nb2Distribution(μ, loo.dispersion)
            low, high = cdf(d, nCNA_cid[cid]), ccdf(d, nCNA_cid[cid] - 1)
            dfClone.robust_rate_loo[cid] = loo.rate
            dfClone.dispersion_loo[cid] = loo.dispersion
            dfClone.dispersion_status_loo[cid] = loo.dispersion_status
            dfClone.robust_expected[cid] = μ
            dfClone.variance[cid] = μ == 0 ? 0.0 : μ + loo.dispersion * μ^2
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
