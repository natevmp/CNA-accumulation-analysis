using Test
using Random
using DataFrames
using Distributions

include("../src/cnaBackgrounds.jl")
using .CNABackgrounds
using .CNABackgrounds.RobustNB2

@testset "Bracket-preserving NB2 Brent roots" begin
    root = CNABackgrounds.RobustNB2.brentRoot
    unusedScore(x) = error("Cached endpoint scores should not be reevaluated")
    @test root(unusedScore, 0.0, 1.0; tol=1e-8, maxiter=1,
               lowerValue=0.0, upperValue=-1.0) == 0.0
    @test root(unusedScore, 0.0, 1.0; tol=1e-8, maxiter=1,
               lowerValue=1.0, upperValue=0.0) == 1.0
    @test root(unusedScore, 0.0, 1e-9; tol=1e-8, maxiter=1,
               lowerValue=1.0, upperValue=-1.0) == 5e-10
    for target in (0.1, 0.9)
        function score(x)
            0.0 <= x <= 1.0 || error("Root evaluation left the bracket")
            return target - x^7
        end
        @test root(score, 0.0, 1.0; tol=1e-10, maxiter=200) ≈ target^(1 / 7) atol=1e-10
    end
    @test_throws ErrorException("Could not bracket the NB2 estimating-equation root") root(
        x -> x - 0.5, 0.0, 1.0; tol=1e-8, maxiter=200)
    @test_throws ErrorException("NB2 estimating-equation root did not converge within 1 iterations") root(
        x -> 0.1 - x^7, 0.0, 1.0; tol=1e-10, maxiter=1)
end

@testset "Final-fit clipping diagnostics" begin
    diagnostics = CNABackgrounds.RobustNB2.CountClipping.clippingDiagnostics
    # Exact threshold equality is not clipping; both residual signs count.
    result = diagnostics([2, 1, 6, 7, 4], ones(5), 4.0, 0.0; c=1.0, dispersionC=2.0)
    @test result.residual_cid == [-1.0, -1.5, 1.0, 1.5, 0.0]
    @test result.rateClipped_cid == [false, true, false, true, false]
    @test result.rate_clip_count == 2
    @test result.rate_clip_fraction == 0.4
    @test result.dispersion_clip_count == 0

    # Independently enumerate PMFs for model clipping probabilities, including
    # exact integer cutoffs and the sparse-count regime.
    for μ in (0.1, 1.0, 4.0, 10.0), dispersion in (0.0, 0.3, 2.0), threshold in (0.2, 1.0, 2.5)
        d = nb2Distribution(μ, dispersion)
        upper = Int(quantile(d, 1 - 1e-13))
        s = sqrt(μ + dispersion * μ^2)
        expectedProbability = sum(pdf(d, k) for k in 0:upper if abs((k - μ) / s) > threshold)
        result = diagnostics([0, 1], ones(2), μ, dispersion; c=threshold, dispersionC=threshold)
        @test result.rate_clip_expected_fraction ≈ expectedProbability atol=2e-12
        @test result.dispersion_clip_expected_fraction ≈ expectedProbability atol=2e-12
    end
    # A tiny cap can saturate all integer counts; the expected fraction is one too.
    saturated = diagnostics([0, 1, 2, 3], ones(4), 1.5, 0.0; c=1.345, dispersionC=0.1)
    @test saturated.dispersion_clip_fraction == 1
    @test saturated.dispersion_clip_expected_fraction == 1
    zeroResult = diagnostics(zeros(3), ones(3), 0.0, missing; c=1.345, dispersionC=2.5)
    @test zeroResult.rate_clip_count == zeroResult.dispersion_clip_count == 0
    @test zeroResult.rate_clip_expected_fraction == zeroResult.dispersion_clip_expected_fraction == 0
    @test_throws ArgumentError diagnostics([], [], 1.0, 0.0; c=1.345)
end

@testset "Exact unclipped NB2 equations" begin
    diagnostics = CNABackgrounds.RobustNB2.CountClipping.clippingDiagnostics
    disabled = diagnostics([0, 1, 10000], ones(3), 1.0, 0.4; c=Inf, dispersionC=Inf)
    @test disabled.rate_clip_count == disabled.dispersion_clip_count == 0
    @test disabled.rate_clip_expected_fraction == disabled.dispersion_clip_expected_fraction == 0
    zeroDisabled = diagnostics([1, 0], ones(2), 0.0, missing; c=Inf, dispersionC=Inf)
    @test zeroDisabled.residual_cid[1] == Inf
    @test !any(zeroDisabled.rateClipped_cid)
    @test !any(zeroDisabled.dispersionClipped_cid)
    @test CNABackgrounds.RobustNB2.huberMoments(3.0, 0.5, Inf) == (first=0.0, second=1.0)

    # Equal exposures give closed-form unclipped moment estimates.
    nCNA_cid = [0, 1, 4, 6, 12, 28, 70, 100]
    chrSize_cid = fill(1e8, length(nCNA_cid))
    μ = sum(nCNA_cid) / length(nCNA_cid)
    expectedDispersion = (sum((nCNA_cid .- μ).^2) / length(nCNA_cid) - μ) / μ^2
    fit = fitRobustNB2(nCNA_cid, chrSize_cid; c=Inf, dispersionC=Inf)
    @test fit.rate * 1e8 ≈ μ rtol=1e-7
    @test fit.dispersion ≈ expectedDispersion atol=2e-6

    # Unequal exposures: independently check both unbounded score equations.
    chrSize_cid = collect(range(1e8, 2e8; length=length(nCNA_cid)))
    fit = fitRobustNB2(nCNA_cid, chrSize_cid; c=Inf, dispersionC=Inf)
    μ_cid = fit.rate .* chrSize_cid
    @test abs(sum((nCNA_cid .- μ_cid) ./ (1 .+ fit.dispersion .* μ_cid))) < 1e-5
    @test abs(sum((nCNA_cid .- μ_cid).^2 ./ (μ_cid .+ fit.dispersion .* μ_cid.^2)) - length(nCNA_cid)) < 1e-5
    boundary = fitRobustNB2(fill(10, 8), ones(8); c=Inf, dispersionC=Inf)
    @test boundary.rate ≈ 10 rtol=1e-7
    @test boundary.dispersion == 0
    @test_throws ArgumentError fitRobustNB2(nCNA_cid, chrSize_cid; c=NaN)
    @test_throws ArgumentError fitRobustNB2(nCNA_cid, chrSize_cid; dispersionC=-Inf)
end

@testset "Joint NB2 maximum likelihood" begin
    loglikelihood = CNABackgrounds.RobustNB2.nb2LogLikelihood
    function bigLogpdf(y, μ, dispersion)
        setprecision(256) do
            count, mean, a = BigFloat(y), BigFloat(μ), BigFloat(dispersion)
            poisson = count * log(mean) - mean - Distributions.loggamma(count + 1)
            a == 0 && return Float64(poisson)
            shape = inv(a)
            return Float64(Distributions.loggamma(count + shape) - Distributions.loggamma(shape) -
                           Distributions.loggamma(count + 1) + count * log(a * mean) -
                           (count + shape) * log1p(a * mean))
        end
    end
    # Repeated exposures still represent separate observations. Check the
    # grouped objective away from its anchor as well as at the Poisson limit.
    count_cid = [0, 1, 4, 0, 8, 13, 2, 6, 3]
    exposure_cid = repeat([0.5, 1.0, 2.0], 3)
    for rate in (1e-30, 0.1, 3.0, 20.0, 1e100), dispersion in (0.0, 1e-12, 0.03, 0.5, 5.0)
        expected = sum(bigLogpdf(count, rate * size, dispersion)
                       for (count, size) in zip(count_cid, exposure_cid))
        @test loglikelihood(count_cid, exposure_cid, rate, dispersion) ≈ expected atol=2e-9 rtol=2e-14
    end
    for rate in (1e-30, 0.3, 100.0), dispersion in (0.0, 1e-14, 0.2, 5.0)
        expected = dispersion == 0 ? -rate * sum(exposure_cid) :
                   -sum(log1p(dispersion * rate * size) / dispersion for size in exposure_cid)
        @test loglikelihood(zeros(9), exposure_cid, rate, dispersion) ≈ expected atol=2e-12
    end
    @test loglikelihood([0, 0], ones(2), 0.0, missing) == 0.0
    @test loglikelihood([0, 1], ones(2), 0.0, 0.2) == -Inf
    for rate in (-1.0, Inf, NaN)
        @test loglikelihood(count_cid, exposure_cid, rate, 0.2) == -Inf
    end
    for dispersion in (-1.0, Inf, NaN, missing)
        @test loglikelihood(count_cid, exposure_cid, 1.0, dispersion) == -Inf
    end
    @test loglikelihood([1, 2], [1.0, 2.0], floatmax(Float64), 0.2) == -Inf

    # Independently evaluate very small dispersions with BigFloat arithmetic.
    # These densities must approach the boundary without spurious improvements.
    for μ in (0.1, 10.0, 100.0), y in (0, 1, 10), dispersion in (1e-8, 1e-11, 1e-14)
        bigMean, bigDispersion = BigFloat(μ), BigFloat(dispersion)
        reference = y * log(bigMean) - bigMean - sum(log(BigFloat(j)) for j in 1:y; init=BigFloat(0)) +
            sum(log1p(j * bigDispersion) for j in 1:(y - 1); init=BigFloat(0)) -
            y * log1p(bigDispersion * bigMean) + bigMean - log1p(bigDispersion * bigMean) / bigDispersion
        @test CNABackgrounds.RobustNB2.nb2LogLikelihood([y], [1.0], μ, dispersion) ≈ Float64(reference) atol=2e-12
    end
    # Sparse huge counts, including values beyond Int's range, must not
    # allocate a histogram or evaluate one rising-factorial term per count.
    # Independent high-precision log-gamma references also check the compact
    # near-Poisson safeguard, including a large count equal to its mean.
    for count in (1e12, 1e20), rateFactor in (0.9, 1.0, 1.1), scaledDispersion in (0.0, 1e-12, 1e-5, 0.2)
        μ, dispersion = count * rateFactor, scaledDispersion / count
        @test loglikelihood([count], [1.0], μ, dispersion) ≈ bigLogpdf(count, μ, dispersion) atol=2e-10 rtol=2e-14
    end
    sparseCount_cid, sparseExposure_cid = [0.0, 3.0, 1e20], [1.0, 2.0, 3.0]
    for rate in (2.0, 1e19), dispersion in (1e-25, 0.2)
        expected = sum(bigLogpdf(count, rate * size, dispersion)
                       for (count, size) in zip(sparseCount_cid, sparseExposure_cid))
        @test loglikelihood(sparseCount_cid, sparseExposure_cid, rate, dispersion) ≈ expected atol=2e-10 rtol=2e-14
    end
    sparseFit = fitNB2MLE(sparseCount_cid, sparseExposure_cid)
    @test sparseFit.converged
    @test sparseFit.dispersion_status == :fitted
    @test sparseFit.loglikelihood ≈ sum(bigLogpdf(count, sparseFit.rate * size, sparseFit.dispersion)
                                       for (count, size) in zip(sparseCount_cid, sparseExposure_cid)) atol=1e-8
    rng = MersenneTwister(63)
    chrSize_cid = collect(range(0.5, 2.5; length=300))
    nCNA_cid = [rand(rng, nb2Distribution(20 * size, 0.3)) for size in chrSize_cid]
    fit = fitNB2MLE(nCNA_cid, chrSize_cid)
    @test fit.converged
    @test fit.iterations > 0
    @test fit.dispersion_status == :fitted
    @test fit.rate ≈ 20 rtol=0.12
    @test fit.dispersion ≈ 0.3 atol=0.1
    # Independent Distributions.jl likelihood, rather than the fitting objective.
    likelihood(rate, dispersion) = sum(logpdf(nb2Distribution(rate * size, dispersion), count)
                                       for (count, size) in zip(nCNA_cid, chrSize_cid))
    @test fit.loglikelihood ≈ likelihood(fit.rate, fit.dispersion) atol=1e-8
    h = 1e-4
    rateGradient = (likelihood(fit.rate * exp(h), fit.dispersion) -
                    likelihood(fit.rate * exp(-h), fit.dispersion)) / (2h)
    dispersionGradient = (likelihood(fit.rate, fit.dispersion * exp(h)) -
                          likelihood(fit.rate, fit.dispersion * exp(-h))) / (2h)
    @test abs(rateGradient) < 0.01
    @test abs(dispersionGradient) < 0.01
    for c in (1.345, Inf), dispersionC in (2.5, Inf)
        momentFit = fitRobustNB2(nCNA_cid, chrSize_cid; c, dispersionC)
        @test fit.loglikelihood >= likelihood(momentFit.rate, momentFit.dispersion) - 1e-7
    end
    rescaled = fitNB2MLE(nCNA_cid, 1e8 .* chrSize_cid)
    @test rescaled.rate ≈ fit.rate / 1e8 rtol=1e-5
    @test rescaled.dispersion ≈ fit.dispersion rtol=1e-5

    boundary = fitNB2MLE(fill(10, 23), fill(1e8, 23))
    @test boundary.converged
    @test boundary.rate == 1e-7
    @test boundary.dispersion == 0
    @test boundary.dispersion_status == :poisson_boundary
    zeroFit = fitNB2MLE(zeros(Int, 4), ones(4))
    @test zeroFit.rate == 0
    @test ismissing(zeroFit.dispersion)
    @test zeroFit.dispersion_status == :unidentified
    @test zeroFit.loglikelihood == 0
    @test zeroFit.iterations == 0
    unfinished = fitNB2MLE([0, 0, 5, 40, 1, 12], ones(6); maxiter=1)
    @test !unfinished.converged
    @test_throws ArgumentError fitNB2MLE([-1, 0], ones(2))
    @test_throws ArgumentError fitNB2MLE([1], [1])
    @test_throws ArgumentError fitNB2MLE([0, 1], [1, 0])
    @test_throws ArgumentError fitNB2MLE([0, 1], ones(2); tol=Inf)
    @test_throws ArgumentError fitNB2MLE([0, 1], ones(2); maxiter=0)
end

@testset "Clipping configurations and MLE output schemas" begin
    df = DataFrame(
        cell_line=repeat([:example, :zero], 8), cell_population=fill(:B5, 16),
        chrom=repeat(Symbol.("chr" .* string.(1:8)), inner=2),
        total=[4, 0, 25, 0, 2, 0, 30, 0, 10, 0, 40, 0, 6, 0, 50, 0],
        chrom_size=repeat(collect(range(1e8, 2e8; length=8)), inner=2),
    )
    result = fitCNABackgrounds(df; models=:all)
    @test result.chromosomes.cell_line == df.cell_line
    @test result.chromosomes.chrom == df.chrom
    changed = copy(df)
    changed.total[1] = 10000
    changedResult = fitCNABackgrounds(changed; models=:all)
    for model in backgroundModels
        @test hasproperty(result.chromosomes, Symbol(model, "_expected"))
        @test eltype(result.chromosomes[!, Symbol(model, "_CI")]) == Tuple{Int, Int}
        @test result.chromosomes[1, Symbol(model, "_rate_loo")] == changedResult.chromosomes[1, Symbol(model, "_rate_loo")]
        model == :poisson && continue
        @test isequal(result.chromosomes[1, Symbol(model, "_dispersion_loo")], changedResult.chromosomes[1, Symbol(model, "_dispersion_loo")])
        @test all(result.chromosomes[!, Symbol(model, "_converged")])
        @test all(result.chromosomes[!, Symbol(model, "_converged_loo")])
        isRateClipped = model in (:nb2, :nb2_rate_only)
        isDispersionClipped = model in (:nb2, :nb2_dispersion_only)
        @test all(==(isRateClipped), result.clones[!, Symbol(model, "_rate_clipping")])
        @test all(==(isDispersionClipped), result.clones[!, Symbol(model, "_dispersion_clipping")])
        @test all(==(model == :nb2_mle ? :mle : :moments), result.clones[!, Symbol(model, "_fit_method")])
        if !isRateClipped
            @test all(iszero, result.chromosomes[!, Symbol(model, "_rate_clip_count")])
            @test all(iszero, result.chromosomes[!, Symbol(model, "_rate_clip_count_loo")])
            @test all(iszero, result.chromosomes[!, Symbol(model, "_rate_clip_expected_fraction")])
            @test all(isone, result.chromosomes[!, Symbol(model, "_weight")])
        end
        if !isDispersionClipped
            @test !any(result.chromosomes[!, Symbol(model, "_dispersion_clipped")])
            @test all(iszero, result.chromosomes[!, Symbol(model, "_dispersion_clip_count_loo")])
            @test all(iszero, result.chromosomes[!, Symbol(model, "_dispersion_clip_expected_fraction")])
        end
        for row in eachrow(result.chromosomes)
            d = nb2Distribution(row[Symbol(model, "_expected")], row[Symbol(model, "_dispersion_loo")])
            @test row[Symbol(model, "_variance")] ≈ var(d)
            @test row[Symbol(model, "_enrichment_score")] ≈ ccdf(d, row.total - 1)
            @test row[Symbol(model, "_depletion_score")] ≈ cdf(d, row.total)
            @test row[Symbol(model, "_CI")] == (Int(quantile(d, 0.01)), Int(quantile(d, 0.99)))
        end
        @test all(result.clones.nb2_mle_loglikelihood .>= result.clones[!, Symbol(model, "_loglikelihood")] .- 1e-7)
    end
    defaultResult = fitCNABackgrounds(df)
    @test result.chromosomes.nb2_expected == defaultResult.chromosomes.nb2_expected
    @test isequal(result.chromosomes.nb2_dispersion_loo, defaultResult.chromosomes.nb2_dispersion_loo)
    selected = fitCNABackgrounds(df; models=:nb2_mle)
    @test selected.chromosomes.nb2_mle_expected == result.chromosomes.nb2_mle_expected
    @test !hasproperty(selected.chromosomes, :nb2_expected)
    @test !hasproperty(selected.chromosomes, :poisson_expected)
    refreshed = fitCNABackgrounds(result.chromosomes; models=:all)
    @test propertynames(refreshed.chromosomes) == propertynames(result.chromosomes)
    @test refreshed.chromosomes.nb2_mle_expected == result.chromosomes.nb2_mle_expected
    sparse = DataFrame(cell_line=fill(:sparse, 3), cell_population=fill(:B5, 3),
                       total=[1, 0, 0], chrom_size=fill(1e8, 3))
    sparseResult = fitCNABackgrounds(sparse; models=:nb2_mle)
    @test ismissing(sparseResult.chromosomes.nb2_mle_dispersion_loo[1])
    @test sparseResult.chromosomes.nb2_mle_CI[1] == (0, 0)
    @test sparseResult.chromosomes.nb2_mle_enrichment_score[1] == 0
    @test_throws ArgumentError fitCNABackgrounds(df; models=())
    @test_throws ArgumentError fitCNABackgrounds(df; models=:unknown)
    @test_throws ArgumentError fitCNABackgrounds(df; models=(:nb2, :nb2))
end

@testset "NB2 moments and robust fitting" begin
    # Independent PMF enumeration checks both exact clipping corrections.
    for μ in (0.001, 0.1, 1.0, 10.0, 100.0), dispersion in (0.0, 0.02, 0.5, 2.0), c in (0.1, 0.8, 1.345, 2.5, 5.0)
        d = nb2Distribution(μ, dispersion)
        upper = Int(quantile(d, 1 - 1e-13))
        moments = CNABackgrounds.RobustNB2.huberMoments(μ, dispersion, c)
        s = sqrt(μ + dispersion * μ^2)
        firstMoment = sum(clamp((k - μ) / s, -c, c) * pdf(d, k) for k in 0:upper)
        secondMoment = sum(min(((k - μ) / s)^2, c^2) * pdf(d, k) for k in 0:upper)
        @test moments.first ≈ firstMoment atol=2e-11
        @test moments.second ≈ secondMoment atol=2e-11
        @test mean(d) ≈ μ rtol=1e-10
        @test var(d) ≈ μ + dispersion * μ^2 rtol=1e-10
    end

    rng = MersenneTwister(41)
    chrSize_cid = collect(range(0.5, 2.5; length=300))
    nCNA_cid = [rand(rng, nb2Distribution(20 * size, 0.3)) for size in chrSize_cid]
    fit = fitRobustNB2(nCNA_cid, chrSize_cid)
    @test fit.converged
    @test fit.dispersion_status == :fitted
    @test fit.rate ≈ 20 rtol=0.12
    @test fit.dispersion ≈ 0.3 atol=0.1
    rescaled = fitRobustNB2(nCNA_cid, 1e8 .* chrSize_cid)
    @test rescaled.rate ≈ fit.rate / 1e8 rtol=1e-7
    @test rescaled.dispersion ≈ fit.dispersion rtol=1e-7

    # Extreme counts should have limited influence on both fitted parameters.
    contaminated_cid = copy(nCNA_cid)
    contaminated_cid[1:5] .= 10000
    contaminated = fitRobustNB2(contaminated_cid, chrSize_cid)
    @test contaminated.rate ≈ fit.rate rtol=0.12
    @test contaminated.dispersion ≈ fit.dispersion atol=0.1
    @test contaminated.rate < sum(contaminated_cid) / sum(chrSize_cid) / 3

    # The exact zero-dispersion boundary recovers the existing Poisson fit.
    boundary = fitRobustNB2(fill(10, 23), fill(1e8, 23))
    poissonFit = CNABackgrounds.RobustPoisson.fitRobustPoissonRate(fill(10, 23), fill(1e8, 23))
    @test boundary.dispersion == 0
    @test boundary.dispersion_status == :poisson_boundary
    @test boundary.rate ≈ poissonFit.rate rtol=1e-7
    @test fitRobustNB2([1, 0, 0, 0], ones(4)).rate > 0
    zeroFit = fitRobustNB2(zeros(Int, 4), ones(4))
    @test zeroFit.rate == 0
    @test ismissing(zeroFit.dispersion)
    @test zeroFit.dispersion_status == :unidentified
    @test nb2Distribution(0.0, missing) isa Poisson
    @test_throws ArgumentError fitRobustNB2([-1, 0], [1, 1])
    @test_throws ArgumentError fitRobustNB2([0, 1], [1, 0])
    @test_throws ArgumentError fitRobustNB2([0, 1], [1])
    @test_throws ArgumentError fitRobustNB2([1], [1])
    @test_throws ArgumentError fitRobustNB2([0, 1], [1, 1]; dispersionC=0)
    @test_throws ArgumentError nb2Distribution(1.0, -1.0)
end

@testset "Queryable parallel CNA backgrounds" begin
    # Interleaved clones make accidental regrouping or joining-order changes visible.
    df = DataFrame(
        cell_line=repeat([:example, :zero], 8), cell_population=fill(:B5, 16),
        chrom=repeat(Symbol.("chr" .* string.(1:8)), inner=2),
        total=[4, 0, 25, 0, 2, 0, 30, 0, 10, 0, 40, 0, 6, 0, 50, 0],
        chrom_size=repeat(collect(range(1e8, 2e8; length=8)), inner=2),
    )
    result = fitCNABackgrounds(df; q=0.02)
    @test nrow(result.clones) == 2
    @test result.chromosomes.chrom == df.chrom
    @test result.chromosomes.cell_line == df.cell_line
    @test !hasproperty(df, :nb2_expected)
    @test result.clones.nb2_dispersion[1] > 0
    for model in (:poisson, :nb2)
        @test hasproperty(result.clones, Symbol(model, "_rate"))
        @test eltype(result.chromosomes[!, Symbol(model, "_CI")]) == Tuple{Int, Int}
        @test eltype(result.chromosomes[!, Symbol(model, "_outlier")]) == Bool
        @test all(score -> 0 <= score <= 1, result.chromosomes[!, Symbol(model, "_two_sided_score")])
        zeroRows = subset(result.chromosomes, :cell_line => ByRow(==(:zero)))
        @test all(iszero, zeroRows[!, Symbol(model, "_expected")])
        @test all(isone, zeroRows[!, Symbol(model, "_two_sided_score")])
        @test all(==((0, 0)), zeroRows[!, Symbol(model, "_CI")])
        @test all(iszero, zeroRows[!, Symbol(model, "_rate_clip_count")])
        @test all(iszero, zeroRows[!, Symbol(model, "_rate_clip_count_loo")])
        @test all(iszero, zeroRows[!, Symbol(model, "_rate_clip_expected_fraction")])
        @test eltype(result.chromosomes[!, Symbol(model, "_rate_clipped")]) == Bool
    end

    for dfClone in groupby(result.chromosomes, [:cell_line, :cell_population])
        @test dfClone.nb2_rate_clip_count[1] == count(dfClone.nb2_rate_clipped)
        @test dfClone.nb2_dispersion_clip_count[1] == count(dfClone.nb2_dispersion_clipped)
        @test dfClone.nb2_dispersion_clip_fraction[1] == count(dfClone.nb2_dispersion_clipped) / nrow(dfClone)
        @test dfClone.poisson_rate_clip_count[1] == count(dfClone.poisson_rate_clipped)
        @test dfClone.nb2_dispersion_clip_expected_fraction[1] ≈ sum(dfClone.nb2_dispersion_clip_probability) / nrow(dfClone)
        @test all(dfClone.nb2_reference_count_loo .== nrow(dfClone) - 1)
        @test dfClone.nb2_dispersion_clip_fraction_loo == dfClone.nb2_dispersion_clip_count_loo ./ dfClone.nb2_reference_count_loo
    end

    # A target's reference clipping summary must match the fit to the other rows.
    reference = subset(df, :cell_line => ByRow(==(:example)))[2:end, :]
    referenceFit = fitRobustNB2(reference.total, reference.chrom_size)
    referenceResidual_cid = (reference.total .- referenceFit.rate .* reference.chrom_size) ./
        sqrt.(referenceFit.rate .* reference.chrom_size .+ referenceFit.dispersion .* (referenceFit.rate .* reference.chrom_size).^2)
    @test result.chromosomes.nb2_rate_clip_count_loo[1] == count(z -> abs(z) > 1.345, referenceResidual_cid)
    @test result.chromosomes.nb2_dispersion_clip_count_loo[1] == count(z -> abs(z) > 2.5, referenceResidual_cid)

    for row in eachrow(result.chromosomes)
        d = nb2Distribution(row.nb2_expected, row.nb2_dispersion_loo)
        @test row.nb2_variance ≈ var(d)
        @test row.nb2_enrichment_score ≈ ccdf(d, row.total - 1)
        @test row.nb2_depletion_score ≈ cdf(d, row.total)
        @test row.nb2_within_interval == (row.nb2_CI[1] <= row.total <= row.nb2_CI[2])
    end
    # Changing a target cannot change its own held-out rate OR dispersion.
    changed = copy(df)
    changed.total[1] = 10000
    changedResult = fitCNABackgrounds(changed)
    @test changedResult.chromosomes.nb2_rate_loo[1] == result.chromosomes.nb2_rate_loo[1]
    @test changedResult.chromosomes.nb2_dispersion_loo[1] == result.chromosomes.nb2_dispersion_loo[1]
    @test changedResult.chromosomes.poisson_rate_loo[1] == result.chromosomes.poisson_rate_loo[1]
    @test changedResult.chromosomes.nb2_rate_clip_count_loo[1] == result.chromosomes.nb2_rate_clip_count_loo[1]
    @test changedResult.chromosomes.nb2_dispersion_clip_fraction_loo[1] == result.chromosomes.nb2_dispersion_clip_fraction_loo[1]
    @test changedResult.chromosomes.nb2_dispersion_clip_expected_fraction_loo[1] == result.chromosomes.nb2_dispersion_clip_expected_fraction_loo[1]
    # All-zero references predict a point mass, even for a positive target.
    dfSparse = DataFrame(cell_line=fill(:sparse, 3), cell_population=fill(:B5, 3),
                         total=[1, 0, 0], chrom_size=fill(1e8, 3))
    sparseResult = fitCNABackgrounds(dfSparse)
    @test ismissing(sparseResult.chromosomes.nb2_dispersion_loo[1])
    @test sparseResult.chromosomes.nb2_enrichment_score[1] == 0
    @test sparseResult.chromosomes.nb2_CI[1] == (0, 0)
    # Rerunning on an annotated table refreshes fields rather than duplicating them.
    refreshed = fitCNABackgrounds(result.chromosomes)
    @test refreshed.chromosomes.nb2_expected == result.chromosomes.nb2_expected
    @test propertynames(refreshed.chromosomes) == propertynames(result.chromosomes)
    @test_throws ArgumentError fitCNABackgrounds(df; q=0)
end
