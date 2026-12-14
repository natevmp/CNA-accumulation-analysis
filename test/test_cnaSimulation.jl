using Test
using DataFrames
using Distributions
using Random
using Statistics

include("../src/cnaBackgrounds.jl")
include("../src/cnaSimulation.jl")

@testset "LOO discrete quantile residuals" begin
    df = DataFrame(total=[0, 4, 20, 0, 1], nb2_expected=[0.1, 5.0, 8.0, 0.0, 0.0],
                   nb2_dispersion_loo=[0.0, 0.2, 0.5, missing, missing])
    uniform_rid = [0.3, 0.7, 0.2, 0.6, 0.5]
    z_rid = CNASimulation.looQuantileResiduals(df, :nb2, uniform_rid)
    for rid in 1:4
        d = CNABackgrounds.RobustNB2.nb2Distribution(df.nb2_expected[rid], df.nb2_dispersion_loo[rid])
        reference = quantile(Normal(), cdf(d, df.total[rid] - 1) + uniform_rid[rid] * pdf(d, df.total[rid]))
        @test z_rid[rid] ≈ reference atol=1e-12
    end
    @test z_rid[5] == Inf
    @test_throws ArgumentError CNASimulation.looQuantileResiduals(df, :nb2, [0.5])
    @test_throws ArgumentError CNASimulation.looQuantileResiduals(df, :nb2, zeros(5))
end

@testset "Bootstrap refitting, zero counts, and resumption" begin
    df = DataFrame(
        cell_line=repeat([:example, :zero], inner=8), cell_population=fill(:B5, 16),
        chrom=repeat(Symbol.("chr" .* string.(1:8)), 2),
        total=vcat([4, 25, 2, 30, 10, 40, 6, 50], zeros(Int, 8)),
        chrom_size=repeat(collect(range(0.5e8, 2.5e8; length=8)), 2),
    )
    original = copy(df)
    mktempdir() do directory
        checkpoint = joinpath(directory, "checkpoint.bin")
        pilot = CNASimulation.simulateCNABackgrounds(df; models=:nb2_mle, nSim=1,
                                                    checkpoint=checkpoint, progressEvery=0)
        resumed = CNASimulation.simulateCNABackgrounds(df; models=:nb2_mle, nSim=3,
                                                      checkpoint=checkpoint, progressEvery=0)
        fresh = CNASimulation.simulateCNABackgrounds(df; models=:nb2_mle, nSim=3, progressEvery=0)
        @test isequal(df, original)
        @test isequal(resumed.replicates, fresh.replicates)
        @test isequal(resumed.comparison, fresh.comparison)
        @test isequal(pilot.replicates, subset(fresh.replicates, :simulation => ByRow(==(1))))
        shortened = CNASimulation.simulateCNABackgrounds(df; models=:nb2_mle, nSim=1,
                                                         checkpoint=checkpoint, progressEvery=0)
        @test isequal(shortened.comparison, pilot.comparison)
        explicitDefaults = CNASimulation.simulateCNABackgrounds(df; models=:nb2_mle,
            nSim=3, fitOptions=(; c=1.345, dispersionC=2.5), checkpoint=checkpoint, progressEvery=0)
        @test isequal(explicitDefaults.comparison, fresh.comparison)
        @test all(row -> row.n_simulations == 3, eachrow(fresh.comparison))
        @test all(0 .< fresh.comparison.bootstrap_p .<= 1)
        @test all(fresh.replicates.outlier_count .== fresh.replicates.enriched_count .+ fresh.replicates.depleted_count)

        # Independently reconstruct the first generated dataset and rerun the
        # existing fitter, checking that summaries use simulated LOO predictions.
        observedFits = CNABackgrounds.fitCNABackgrounds(df; models=:nb2_mle, q=0.05)
        countRng = MersenneTwister(2026 + 100_000 * 6 + 1)
        dfDraw = copy(df)
        dfDraw.total = [rand(countRng, CNABackgrounds.RobustNB2.nb2Distribution(
            row.nb2_mle_rate * row.chrom_size, row.nb2_mle_dispersion))
            for row in eachrow(observedFits.chromosomes)]
        @test all(iszero, dfDraw.total[9:16])
        refitted = CNABackgrounds.fitCNABackgrounds(dfDraw; models=:nb2_mle, q=0.05).chromosomes
        observedUniform_rid = rand(MersenneTwister(2026), nrow(df))
        observedZ_rid = CNASimulation.looQuantileResiduals(observedFits.chromosomes, :nb2_mle, observedUniform_rid)
        globalObserved = only(eachrow(subset(fresh.observed, :scope => ByRow(==(:all)))))
        @test globalObserved.residual_median ≈ median(observedZ_rid)
        @test globalObserved.length_slope ≈ cov(df.chrom_size ./ 1e8, observedZ_rid) / var(df.chrom_size ./ 1e8)
        firstGlobal = only(eachrow(subset(pilot.replicates, :scope => ByRow(==(:all)))))
        @test firstGlobal.enriched_count == count(refitted.nb2_mle_outlier .& (refitted.nb2_mle_direction .== :enriched))
        @test firstGlobal.depleted_count == count(refitted.nb2_mle_outlier .& (refitted.nb2_mle_direction .== :depleted))
        for row in eachrow(fresh.comparison)
            draws_sid = collect(skipmissing(subset(fresh.replicates,
                :scope => ByRow(==(row.scope)), :group => ByRow(==(row.group)))[!, row.metric]))
            @test row.simulated_lower ≈ quantile(draws_sid, 0.025)
            @test row.simulated_upper ≈ quantile(draws_sid, 0.975)
            lower = (1 + sum(draws_sid .<= row.observed)) / 4
            upper = (1 + sum(draws_sid .>= row.observed)) / 4
            @test row.bootstrap_p ≈ (row.metric == :nonfinite_count ? upper : min(1.0, 2 * min(lower, upper)))
        end
        @test_throws ArgumentError CNASimulation.simulateCNABackgrounds(df; models=:nb2_mle, q=0.02, checkpoint=checkpoint)
        changed = copy(df)
        changed.total[1] += 1
        @test_throws ArgumentError CNASimulation.simulateCNABackgrounds(changed; models=:nb2_mle, checkpoint=checkpoint)
    end
    zeroResult = CNASimulation.simulateCNABackgrounds(subset(df, :cell_line => ByRow(==(:zero)));
                                                    models=:nb2, nSim=2, progressEvery=0)
    @test all(iszero, zeroResult.replicates.outlier_count)
    @test all(iszero, zeroResult.replicates.nonfinite_count)
    @test all(==(1.0), subset(zeroResult.comparison, :metric => ByRow(==(:outlier_count))).bootstrap_p)
    allModes = CNASimulation.simulateCNABackgrounds(subset(df, :cell_line => ByRow(==(:zero)));
                                                  models=:all, nSim=1, progressEvery=0)
    @test Set(allModes.observed.model) == Set(keys(CNABackgrounds.nb2Configurations))
    @test_throws ArgumentError CNASimulation.simulateCNABackgrounds(df; nSim=0)
    @test_throws ArgumentError CNASimulation.simulateCNABackgrounds(df; q=0)
    @test_throws ArgumentError CNASimulation.simulateCNABackgrounds(df; models=:poisson)
    @test_throws ArgumentError CNASimulation.simulateCNABackgrounds(df; models=[:nb2, :nb2])
    @test_throws ArgumentError CNASimulation.simulateCNABackgrounds(df; coverage=1)
    @test_throws ArgumentError CNASimulation.simulateCNABackgrounds(df; fitOptions=(; q=0.1))
end
