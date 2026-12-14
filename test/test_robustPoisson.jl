using Test
using Distributions
using DataFrames
include("../src/robustPoisson.jl")
using .RobustPoisson

@testset "Robust Poisson background" begin
    # Independently check the analytic clipping correction by summing the PMF.
    for μ in (0.001, 0.1, 1.0, 10.0, 100.0), c in (0.8, 1.345, 2.0)
        d = Poisson(μ)
        upper = Int(quantile(d, 1 - 1e-14))
        numerical = sum(clamp((k - μ) / sqrt(μ), -c, c) * pdf(d, k) for k in 0:upper)
        @test RobustPoisson.huberPoissonExpectation(μ, c) ≈ numerical atol=1e-12
    end

    chrSize_cid = [1e8, 2e8, 3e8, 4e8]
    nCNA_cid = [2, 7, 8, 14]
    # With effectively no clipping, the robust equation recovers Poisson MLE.
    mleFit = fitRobustPoissonRate(nCNA_cid, chrSize_cid; c=1e6)
    @test mleFit.rate ≈ sum(nCNA_cid) / sum(chrSize_cid) rtol=1e-9
    fit = fitRobustPoissonRate(nCNA_cid, chrSize_cid)
    rescaled = fitRobustPoissonRate(nCNA_cid, 10 .* chrSize_cid)
    @test rescaled.rate ≈ fit.rate / 10 rtol=1e-9
    @test fit.converged
    @test fitRobustPoissonRate(zeros(Int, 4), chrSize_cid).rate == 0
    @test fitRobustPoissonRate([1, 0, 0, 0], chrSize_cid).rate > 0
    @test_throws ArgumentError fitRobustPoissonRate([-1, 0], [1, 1])
    @test_throws ArgumentError fitRobustPoissonRate([0, 1], [1, 0])
    @test_throws ArgumentError fitRobustPoissonRate([0, 1], [1])

    # One extreme count should have limited influence on a common background.
    nCNA_cid = [fill(10, 22); 1000]
    chrSize_cid = fill(1e8, 23)
    contaminated = fitRobustPoissonRate(nCNA_cid, chrSize_cid)
    @test contaminated.rate < contaminated.ordinary_rate / 3
    @test contaminated.rate * 1e8 ≈ 10 atol=1

    df = DataFrame(cell_line=fill(:example, 23), cell_population=fill(:B5, 23),
                   chrom=Symbol.("chr" .* string.(1:23)), total=nCNA_cid, chrom_size=chrSize_cid)
    result = robustPoissonBackground(df)
    @test nrow(result.clones) == 1
    @test result.chromosomes.chrom == df.chrom
    @test !(:enrichment_score in propertynames(df)) # input remains untouched
    @test result.chromosomes.enrichment_score[end] < 1e-20
    @test all(p -> 0 <= p <= 1, result.chromosomes.two_sided_score)
    @test result.chromosomes.robust_rate_loo[end] ≈
          fitRobustPoissonRate(nCNA_cid[1:22], chrSize_cid[1:22]).rate
    # The target's leave-one-out background must not change with its own count.
    changed = copy(df)
    changed.total[end] = 2000
    @test robustPoissonBackground(changed).chromosomes.robust_rate_loo[end] ==
          result.chromosomes.robust_rate_loo[end]

    dfZero = DataFrame(cell_line=fill(:zero, 2), cell_population=fill(:B5, 2),
                        total=[0, 0], chrom_size=[1e8, 2e8])
    zeroResult = robustPoissonBackground(dfZero)
    @test all(iszero, zeroResult.chromosomes.robust_expected)
    @test all(isone, zeroResult.chromosomes.two_sided_score)
    # A positive target with an all-zero reference has zero upper-tail score.
    dfZero.total[1] = 1
    @test robustPoissonBackground(dfZero).chromosomes.enrichment_score[1] == 0
end
