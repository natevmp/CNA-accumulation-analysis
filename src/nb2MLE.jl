# Included inside RobustNB2, sharing checkedData and the NB2 parameterization.
using Optim
import Rmath

# @h1 Cached NB2 likelihood =================================
# Repeated lengths share the mean terms; a tail histogram shares the rising
# factorial terms. Cap the histogram independently of the largest valid count.
struct GroupedNB2Data
    exposure_gid::Vector{Float64}
    count_gid::Vector{Int}
    total_gid::Vector{Float64}
    weight_jid::Vector{Int}
    totalCount::Float64
    baseRate::Float64
    poissonLoglikelihood::Float64
end

struct CompactNB2Data
    nCNA_cid::Vector{Float64}
    exposure_cid::Vector{Float64}
end

function groupedData(nCNA_cid, exposure_cid)
    # Large/sparse counts must not allocate or loop up to maximum(counts).
    maximum(nCNA_cid) > 4096 &&
        return CompactNB2Data(nCNA_cid, exposure_cid)
    totalCount, totalExposure = sum(nCNA_cid), sum(exposure_cid)
    baseRate = totalCount / totalExposure
    isfinite(baseRate) || return CompactNB2Data(nCNA_cid, exposure_cid)
    poissonLoglikelihood = sum(logpdf(Poisson(baseRate * exposure_cid[cid]), nCNA_cid[cid])
                              for cid in eachindex(nCNA_cid))
    # An unusable anchor must not spoil likelihoods at other supplied rates.
    isfinite(poissonLoglikelihood) ||
        return CompactNB2Data(nCNA_cid, exposure_cid)
    exposure_gid, count_gid, total_gid = Float64[], Int[], Float64[]
    groupLookup = Dict{Float64,Int}()
    histogram_yid = zeros(Int, Int(maximum(nCNA_cid)) + 1)
    for cid in eachindex(nCNA_cid)
        exposure = exposure_cid[cid]
        gid = get!(groupLookup, exposure) do
            push!(exposure_gid, exposure)
            push!(count_gid, 0)
            push!(total_gid, 0.0)
            length(exposure_gid)
        end
        count_gid[gid] += 1
        total_gid[gid] += nCNA_cid[cid]
        histogram_yid[Int(nCNA_cid[cid]) + 1] += 1
    end
    weight_jid = zeros(Int, max(0, length(histogram_yid) - 2))
    tailCount = 0
    for jid in reverse(eachindex(weight_jid))
        tailCount += histogram_yid[jid + 2]
        weight_jid[jid] = tailCount
    end
    return GroupedNB2Data(exposure_gid, count_gid, total_gid, weight_jid,
                          totalCount, baseRate, poissonLoglikelihood)
end

# μ - log1p(a*μ)/a, without cancellation at the Poisson boundary.
# With a*μ < 1e-4, the omitted term is smaller than μ*1e-28/8.
meanCorrection(μ, t) = μ * t * (1 / 2 + t * (-1 / 3 + t * (1 / 4 +
                              t * (-1 / 5 + t * (1 / 6 - t / 7)))))

function log1pProduct(a, b)
    product = a * b
    return isfinite(product) ? log1p(product) : log(a) + log(b)
end

function groupedLikelihood(data::GroupedNB2Data, rate, dispersion)
    rate == 0 && return data.totalCount == 0 ? 0.0 : -Inf
    isfinite(rate) && rate > 0 || return -Inf
    dispersion isa Real && isfinite(dispersion) && dispersion >= 0 || return -Inf
    # log1p preserves local changes; separate logs also support rates far below
    # the anchor, where (rate-baseRate)/baseRate can round to exactly -1.
    relativeRate = data.baseRate == 0 ? 0.0 : (rate - data.baseRate) / data.baseRate
    logRatio = abs(relativeRate) < 0.5 ? log1p(relativeRate) :
               log(rate) - log(data.baseRate)
    value = data.poissonLoglikelihood + data.totalCount * logRatio
    rising = 0.0
    for jid in eachindex(data.weight_jid)
        rising += data.weight_jid[jid] * log1pProduct(dispersion, jid)
    end
    adjustment = 0.0
    for gid in eachindex(data.exposure_gid)
        exposure = data.exposure_gid[gid]
        μ = rate * exposure
        isfinite(μ) && μ > 0 || return -Inf
        t = dispersion * μ
        logTerm = log1pProduct(dispersion, μ)
        # Anchor only the small-dispersion correction. In the interior this
        # form avoids cancelling a large Poisson mean against its correction.
        meanDelta = dispersion == 0 ? (data.baseRate - rate) * exposure :
                    t < 1e-4 ? (data.baseRate - rate) * exposure + meanCorrection(μ, t) :
                    data.baseRate * exposure - logTerm / dispersion
        adjustment += data.count_gid[gid] * meanDelta - data.total_gid[gid] * logTerm
    end
    return value + (rising + adjustment)
end

# A fixed six-term expansion of the *combined* correction, using Faulhaber
# power sums. Factoring (y-μ)^2 avoids cancellation when huge counts approach
# their means. No loop or integer conversion depends on the count magnitude.
function nearPoissonLogpdf(y, μ, dispersion)
    x, t = dispersion * y, dispersion * μ
    y == 0 && return -μ + meanCorrection(μ, t)
    difference = y - μ
    squareTerm = difference * (dispersion * difference)
    correction = 0.0
    for order in 1:6
        polynomial = 1.0
        for power in 1:(order - 1)
            polynomial = polynomial * x + (power + 1) * t^power
        end
        term = squareTerm * polynomial / (order * (order + 1)) - x^order / (2order)
        if order >= 2
            term += dispersion * x^(order - 1) / 12
        end
        if order >= 4
            term -= dispersion^3 * (order - 1) * (order - 2) * x^(order - 3) / 720
        end
        if order == 6
            term += dispersion^5 * x / 252
        end
        correction += isodd(order) ? term : -term
    end
    return Rmath.dpois(y, μ, true) + correction
end

# Rmath's mean parameterization is compact for large counts. The series also
# protects the large-shape/small-dispersion regime from density rounding.
function groupedLikelihood(data::CompactNB2Data, rate, dispersion)
    nCNA_cid, exposure_cid = data.nCNA_cid, data.exposure_cid
    rate == 0 && return all(iszero, nCNA_cid) ? 0.0 : -Inf
    isfinite(rate) && rate > 0 || return -Inf
    dispersion isa Real && isfinite(dispersion) && dispersion >= 0 || return -Inf
    value = 0.0
    for cid in eachindex(nCNA_cid)
        μ = rate * exposure_cid[cid]
        isfinite(μ) && μ > 0 || return -Inf
        y = nCNA_cid[cid]
        value += dispersion == 0 ? Rmath.dpois(y, μ, true) :
            dispersion * max(μ, y) < 1e-4 ? nearPoissonLogpdf(y, μ, dispersion) :
            Rmath.dnbinom_mu(y, inv(dispersion), μ, true)
    end
    return value
end

"""
    nb2LogLikelihood(nCNA_cid, chrSize_cid, rate, dispersion) -> Float64

NB2 log likelihood at the supplied parameters, including the exact Poisson
boundary. Counts and lengths are assumed validated as by `checkedData`.
"""
function nb2LogLikelihood(nCNA_cid, chrSize_cid, rate, dispersion)
    rate == 0 && return all(iszero, nCNA_cid) ? 0.0 : -Inf
    isfinite(rate) && rate > 0 || return -Inf
    dispersion isa Real && isfinite(dispersion) && dispersion >= 0 || return -Inf
    all(size -> isfinite(rate * size) && rate * size > 0, chrSize_cid) || return -Inf
    return groupedLikelihood(groupedData(Float64.(nCNA_cid), Float64.(chrSize_cid)), rate, dispersion)
end

# @h1 Joint maximum likelihood ==============================
"""
    fitNB2MLE(nCNA_cid, chrSize_cid; tol=1e-10, maxiter=2000) -> NamedTuple

Joint maximum-likelihood fit of `μᵢ = rate * lengthᵢ` and NB2 dispersion
`a >= 0`, where `Var(Nᵢ) = μᵢ + a*μᵢ^2`. Optim.jl's deterministic
Nelder–Mead solver minimizes negative log likelihood over log rate and log
dispersion from up to three distinct starting dispersions. Lengths are scaled
internally and sufficient statistics are cached once for all optimizer starts.
The exact Poisson boundary is fitted separately and compared by likelihood.
All-zero data give rate zero and unidentified dispersion (`missing`).

`tol` controls Optim's spread of simplex objective values and the numerical
likelihood tie with the boundary; it is not a bound on parameter error.
`maxiter` applies to each start; `iterations` reports the combined total.
`converged` records the best optimizer run's convergence, including when its
likelihood ties the boundary. Failed fits remain explicitly flagged.
Result fields are a documented schema shared with the moment fitter.
Inputs share chromosome index `_cid`; optimizer vectors use parameter index
`_pid` (log rate, log dispersion). No clipping or inference calibration is used.
"""
function fitNB2MLE(nCNA_cid, chrSize_cid; tol=1e-10, maxiter=2000)
    isfinite(tol) && tol > 0 || throw(ArgumentError("tol must be finite and positive"))
    maxiter isa Integer && maxiter > 0 || throw(ArgumentError("maxiter must be a positive integer"))
    nCNA_cid, chrSize_cid = checkedData(nCNA_cid, chrSize_cid)
    length(nCNA_cid) >= 2 || throw(ArgumentError("estimating rate and dispersion requires at least two chromosomes"))
    if all(iszero, nCNA_cid)
        return (rate=0.0, dispersion=missing, converged=true,
                dispersion_status=:unidentified, loglikelihood=0.0, iterations=0)
    end
    exposureScale = sum(chrSize_cid) / length(chrSize_cid)
    exposure_cid = chrSize_cid ./ exposureScale
    data = groupedData(nCNA_cid, exposure_cid)
    ordinaryRate = sum(nCNA_cid) / sum(exposure_cid)
    poissonLoglikelihood = groupedLikelihood(data, ordinaryRate, 0.0)
    μ_cid = ordinaryRate .* exposure_cid
    momentDispersion = max(0.05, sum((nCNA_cid .- μ_cid).^2 .- μ_cid) / sum(abs2, μ_cid))
    objective(parameter_pid) = -groupedLikelihood(data, exp(parameter_pid[1]), exp(parameter_pid[2]))
    options = Optim.Options(g_tol=tol, iterations=maxiter)
    bestFit = nothing
    bestValue = Inf
    iterations = 0
    for initialDispersion in unique((0.05, 0.5, momentDispersion))
        initial_pid = [log(ordinaryRate), log(initialDispersion)]
        candidate = Optim.optimize(objective, initial_pid, Optim.NelderMead(), options)
        iterations += Optim.iterations(candidate)
        candidateValue = Optim.minimum(candidate)
        if isfinite(candidateValue) && candidateValue < bestValue
            bestFit, bestValue = candidate, candidateValue
        end
    end
    bestFit === nothing && error("NB2 joint MLE failed to find a finite likelihood")
    # Tiny interior improvements within objective precision are boundary ties.
    if -bestValue <= poissonLoglikelihood + tol
        return (rate=ordinaryRate / exposureScale, dispersion=0.0,
                converged=Optim.converged(bestFit), dispersion_status=:poisson_boundary,
                loglikelihood=poissonLoglikelihood, iterations=iterations)
    end
    parameter_pid = Optim.minimizer(bestFit)
    return (rate=exp(parameter_pid[1]) / exposureScale, dispersion=exp(parameter_pid[2]),
            converged=Optim.converged(bestFit), dispersion_status=:fitted,
            loglikelihood=-bestValue, iterations=iterations)
end
