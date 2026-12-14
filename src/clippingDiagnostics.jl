module CountClipping

using Distributions

export clippingDiagnostics

# Strict clipping event |Z| > threshold; equality leaves the score unchanged.
function clippingProbability(d, μ, s, threshold)
    isinf(threshold) && return 0.0
    lower = ceil(Int, μ - threshold * s) - 1
    upper = floor(Int, μ + threshold * s)
    return clamp(cdf(d, lower) + ccdf(d, upper), 0.0, 1.0)
end

"""
    clippingDiagnostics(nCNA_cid, chrSize_cid, rate, dispersion;
                        c, dispersionC=nothing)

Diagnose clipping at the final fitted parameters, rather than during solver
iterations. Inputs share the chromosome index `_cid`. Dispersion zero gives
Poisson diagnostics; `missing` dispersion is allowed only for a zero rate.
Returns residuals, chromosome flags and model clipping probabilities, plus
counts and fractions using the documented `rate_clip_*` and
`dispersion_clip_*` summary fields. Expected fractions are averages of exact
model probabilities, conditional on the fitted parameters. They describe
ordinary model clipping and are not calibrated tests for excess clipping.
Without `dispersionC`, dispersion diagnostics are `nothing`/`missing`.
An infinite threshold disables that clipping mode exactly.
"""
function clippingDiagnostics(nCNA_cid, chrSize_cid, rate, dispersion; c, dispersionC=nothing)
    n = length(nCNA_cid)
    n > 0 && n == length(chrSize_cid) ||
        throw(ArgumentError("counts and lengths must have the same positive length"))
    isfinite(rate) && rate >= 0 || throw(ArgumentError("rate must be finite and nonnegative"))
    c > 0 || throw(ArgumentError("c must be positive (Inf disables clipping)"))
    dispersionC === nothing || dispersionC > 0 ||
        throw(ArgumentError("dispersionC must be positive (Inf disables clipping)"))
    (ismissing(dispersion) && rate == 0) ||
        (dispersion isa Real && isfinite(dispersion) && dispersion >= 0) ||
        throw(ArgumentError("dispersion must be nonnegative, or missing for a zero rate"))
    residual_cid = zeros(n)
    rateClipped_cid = falses(n)
    rateClipProbability_cid = zeros(n)
    dispersionClipped_cid = dispersionC === nothing ? nothing : falses(n)
    dispersionClipProbability_cid = dispersionC === nothing ? nothing : zeros(n)
    for cid in eachindex(nCNA_cid)
        μ = rate * chrSize_cid[cid]
        # Zero-mean model draws never clip. A positive observation against this
        # point mass has an infinite residual (not encountered in fitted references).
        if μ == 0
            if nCNA_cid[cid] > 0
                residual_cid[cid] = Inf
                rateClipped_cid[cid] = isfinite(c)
                dispersionC === nothing || (dispersionClipped_cid[cid] = isfinite(dispersionC))
            end
            continue
        end
        s = sqrt(μ + dispersion * μ^2)
        z = (nCNA_cid[cid] - μ) / s
        d = dispersion == 0 ? Poisson(μ) :
            NegativeBinomial(inv(Float64(dispersion)), inv(1 + dispersion * μ))
        residual_cid[cid] = z
        rateClipped_cid[cid] = abs(z) > c
        rateClipProbability_cid[cid] = clippingProbability(d, μ, s, c)
        if dispersionC !== nothing
            dispersionClipped_cid[cid] = abs(z) > dispersionC
            dispersionClipProbability_cid[cid] = clippingProbability(d, μ, s, dispersionC)
        end
    end
    return (
        residual_cid=residual_cid, rateClipped_cid=rateClipped_cid,
        rateClipProbability_cid=rateClipProbability_cid,
        dispersionClipped_cid=dispersionClipped_cid,
        dispersionClipProbability_cid=dispersionClipProbability_cid,
        rate_clip_count=count(rateClipped_cid),
        rate_clip_fraction=count(rateClipped_cid) / n,
        rate_clip_expected_fraction=sum(rateClipProbability_cid) / n,
        dispersion_clip_count=dispersionC === nothing ? missing : count(dispersionClipped_cid),
        dispersion_clip_fraction=dispersionC === nothing ? missing : count(dispersionClipped_cid) / n,
        dispersion_clip_expected_fraction=dispersionC === nothing ? missing : sum(dispersionClipProbability_cid) / n,
    )
end

end # module
