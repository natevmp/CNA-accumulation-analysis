using Test, DataFrames, Distributions, Random, Serialization, SHA
include("../src/cnaAnalysis.jl")

dfFixture = DataFrame(cell_line=repeat([:clone, :zero], inner=6),
    cell_population=fill(:B5, 12), cancer=fill(:PDAC, 12),
    display_name=repeat(["PDAC clone B5", "PDAC zero B5"], inner=6),
    chrom=repeat(Symbol.("chr" .* string.(1:6)), 2),
    chrom_size=repeat(collect(range(0.5e8, 2.5e8; length=6)), 2),
    total=vcat([0, 2, 8, 4, 11, 12], zeros(Int, 6)))

@testset "Selected models and exact legacy Poisson behavior" begin
    original = copy(dfFixture)
    for fitting in (:ols, :rate_clipped, :unclipped, :joint_mle)
        result = CNAAnalysis.analyseCNA(; df=dfFixture, model=:poisson, fitting,
                                        bootstrapped=false, q=0.01)
        @test nrow(result.clones) == 2
        @test result.chromosomes.chrom == dfFixture.chrom
        @test eltype(result.chromosomes.CI) == Tuple{Int, Int}
        for row in eachrow(result.chromosomes)
            d = Poisson(row.rate * row.chrom_size)
            @test row.CI == (Int(quantile(d, 0.005)), Int(quantile(d, 0.995)))
            @test row.outlier == (row.total < row.CI[1] || row.total > row.CI[2])
        end
        if fitting == :ols
            @test result.clones.rate[1] ≈ Float64.(dfFixture.chrom_size[1:6]) \ dfFixture.total[1:6]
        elseif fitting in (:unclipped, :joint_mle)
            @test result.clones.rate[1] ≈ sum(dfFixture.total[1:6]) / sum(dfFixture.chrom_size[1:6])
        end
    end
    for fitting in keys(CNAAnalysis.nb2Fits)
        configuration = CNAAnalysis.configurationFor(:nb2, fitting)
        result = CNAAnalysis.analyseCNA(; df=dfFixture, model=:nb2, fitting, bootstrapped=false)
        originalFit = CNABackgrounds.fitCNABackgrounds(dfFixture; models=configuration, q=0.05)
        @test result.chromosomes.expected == originalFit.chromosomes[!, Symbol(configuration, "_expected")]
        @test result.chromosomes.outlier == originalFit.chromosomes[!, Symbol(configuration, "_outlier")]
        @test result.clones.rate == originalFit.clones[!, Symbol(configuration, "_rate")]
        @test !any(column -> startswith(String(column), "nb2_"), propertynames(result.chromosomes))
    end
    @test isequal(dfFixture, original)
    @test_throws ArgumentError CNAAnalysis.configurationFor(:poisson, :dispersion_clipped)
    @test_throws ArgumentError CNAAnalysis.configurationFor(:nb2, :ols)
    @test_throws ArgumentError CNAAnalysis.configurationFor(:unknown, :unclipped)
end

# @h1 Sources and treatment identity =========================

@testset "Human and mouse chromosome inputs" begin
    for dataset in (:unique, :subclonal, :ancestral)
        human = CNAAnalysis.loadCNAData(dataset)
        mouse = CNAAnalysis.loadCNAData(dataset; source=:mouse)
        @test nrow(human) == 87 * 23
        @test only(unique(human.chrom_size[human.chrom .== :chr1])) == 248956422
        @test nrow(mouse) == 19 * 20
        @test only(unique(mouse.chrom_size[mouse.chrom .== :chr1])) == 195154279
        @test only(unique(mouse.chrom_size[mouse.chrom .== :chrX])) == 169476592
        @test length(groupby(mouse, [:cell_line, :treatment])) == 5
        @test allunique(select(mouse, :cell_line, :treatment, :cell_population, :chrom))
    end
    @test_throws ArgumentError CNAAnalysis.loadCNAData(:unique; source=:patient)
end

@testset "Treatment separates mouse fits, allocation tests and saved outputs" begin
    mouse = CNAAnalysis.loadCNAData(:unique; source=:mouse)
    line_rid = mouse.cell_line .== Symbol("60577_cell_line")
    parent_rid = line_rid .& (mouse.cell_population .== :parent)
    parents = mouse[parent_rid, :]
    @test nrow(CNABackgrounds.RobustPoisson.robustPoissonBackground(parents).clones) == 2
    @test nrow(CNABackgrounds.RobustNB2.robustNB2Background(parents).clones) == 2
    clone = CNAAnalysis.analyseCNA(; source=:mouse, model=:poisson, fitting=:joint_mle, bootstrapped=false)
    @test nrow(clone.clones) == 19
    @test all(==(20), clone.clones.n_chromosomes)
    @test clone.settings.assembly == :mm39
    @test clone.chromosomes.treatment == mouse.treatment
    pooled = CNAAnalysis.analyseCNA(; source=:mouse, background=:cell_line, fitting=:unclipped,
                                     bootstrapped=false)
    @test nrow(pooled.clones) == 5
    @test all(==(79), pooled.chromosomes.reference_count_loo[line_rid])
    @test allunique(pooled.clones.display_name)
    allocation = CNAAnalysis.analysePoissonAccumulation(parents; source=:mouse, dataset=:unique, nSim=3)
    @test allocation.clones.CNA_total == [201, 152]
    @test allocation.clones.treatment == unique(parents.treatment)
    @test_throws ArgumentError CNAAnalysis.analysePoissonAccumulation(parents[2:end, :];
        source=:mouse, dataset=:unique, nSim=3)
    @test_throws ArgumentError CNAAnalysis.analyseCNA(; df=parents, bootstrapped=false)
    mktempdir() do root
        paths_id = [CNAAnalysis.saveCNAResults(result; root) for result in (clone, pooled)]
        @test dirname(first(paths_id)) == joinpath(root, "Data", "Results", "mouse", "unique")
        @test nrow(CNAAnalysis.compareCNAResults(paths_id).clones) == 24
        selection = (; source=:mouse, model=:poisson, fitting=:joint_mle, background=:cell_line,
                      df=parents, nSim=2, root)
        run = CNAAnalysis.runCalibration(:unique; selection..., progressEvery=0)
        @test allunique(select(run.scores, :treatment, :chrom))
        calibrated = CNAAnalysis.analyseCNA(; selection...)
        @test calibrated.settings.calibrationPath == CNAAnalysis.checkpointPath(:unique, :poisson_mle;
            source=:mouse, background=:cell_line, root)
        @test !ispath(CNAAnalysis.checkpointPath(:unique, :poisson_mle; background=:cell_line, root))
        @test calibrated.chromosomes.expected == clone.chromosomes.expected[parent_rid]
        @test run.chromosomes.poisson_mle_expected == calibrated.chromosomes.expected
    end
end

# @h1 Pooled cell-line backgrounds ==========================
@testset "Native pooled fits preserve observation identities and rowwise LOO" begin
    dfPooled = vcat(dfFixture, dfFixture)
    dfPooled.cell_population[13:24] .= :B6
    dfPooled.display_name[13:24] .= "second population"
    dfPooled.total[13:18] .*= 2
    # Interleave backgrounds and populations to exercise native row preservation.
    row_id = vec(permutedims(reshape(1:24, 6, 4)))
    dfPooled = dfPooled[row_id, :]
    original = copy(dfPooled)
    identityColumn_id = [:cell_line, :cell_population, :chrom, :total, :chrom_size]
    @test CNABackgrounds.backgroundKeys(:clone) == [:cell_line, :cell_population]
    @test CNABackgrounds.backgroundKeys(:cell_line) == [:cell_line]
    @test_throws ArgumentError CNABackgrounds.backgroundKeys(:unknown)
    @test_throws ArgumentError CNAAnalysis.analyseCNA(; df=dfPooled, background=:unknown)
    @test_throws ArgumentError CNABackgrounds.fitCNABackgrounds(dfPooled; background=:unknown)

    for fitting in (:ols, :rate_clipped, :unclipped)
        result = CNAAnalysis.analyseCNA(; df=dfPooled, background=:cell_line,
            model=:poisson, fitting, bootstrapped=false)
        @test isequal(select(result.chromosomes, identityColumn_id), select(original, identityColumn_id))
        @test result.settings.background == :cell_line
        @test all(==(:cell_line), result.chromosomes.background)
        @test all(==(:cell_line), result.clones.background)
        @test nrow(result.clones) == 2
        @test :cell_population ∉ propertynames(result.clones)
        for summary in eachrow(result.clones)
            dfGroup = subset(original, :cell_line => ByRow(==(summary.cell_line)))
            @test summary.n_chromosomes == 12
            @test summary.CNA_total == sum(dfGroup.total)
            @test summary.display_name == string(summary.cell_line)
            if fitting == :ols
                @test summary.rate ≈ dfGroup.chrom_size \ dfGroup.total
            elseif fitting == :unclipped
                @test summary.rate ≈ sum(dfGroup.total) / sum(dfGroup.chrom_size)
            else
                fitted = CNABackgrounds.RobustPoisson.fitRobustPoissonRate(dfGroup.total, dfGroup.chrom_size)
                @test summary.rate ≈ fitted.rate
            end
        end
        for row in eachrow(result.chromosomes)
            @test row.expected == row.rate * row.chrom_size
            @test row.raw_outlier == (row.total < row.CI[1] || row.total > row.CI[2])
        end
    end

    result = CNAAnalysis.analyseCNA(; df=dfPooled, background=:cell_line,
        model=:nb2, fitting=:unclipped, bootstrapped=false)
    direct = CNABackgrounds.fitCNABackgrounds(dfPooled; background=:cell_line,
        models=(:poisson, :nb2_unclipped), q=0.05)
    @test isequal(select(result.chromosomes, identityColumn_id), select(original, identityColumn_id))
    @test result.chromosomes.expected == direct.chromosomes.nb2_unclipped_expected
    @test all(==(12), result.clones.n_chromosomes)
    @test all(==(11), result.chromosomes.reference_count_loo)
    @test all(==(11), direct.chromosomes.poisson_reference_count_loo)
    @test nrow(direct.clones) == 2
    @test :cell_population ∉ propertynames(direct.clones)
    for rid in 1:nrow(original)
        row = original[rid, :]
        reference_rid = (original.cell_line .== row.cell_line) .& ((1:nrow(original)) .!= rid)
        @test count(reference_rid .& (original.chrom .== row.chrom)) == 1
        fitted = CNABackgrounds.RobustNB2.fitRobustNB2(original.total[reference_rid],
            original.chrom_size[reference_rid]; c=Inf, dispersionC=Inf)
        @test result.chromosomes.expected[rid] ≈ fitted.rate * row.chrom_size
        @test isequal(result.chromosomes.dispersion_loo[rid], fitted.dispersion)
    end
    cloneResult = CNAAnalysis.analyseCNA(; df=dfPooled, model=:poisson,
        fitting=:unclipped, bootstrapped=false)
    @test cloneResult.settings.background == :clone
    @test nrow(cloneResult.clones) == 4
    @test all(==(6), cloneResult.clones.n_chromosomes)
    @test cloneResult.chromosomes.expected !=
        CNAAnalysis.analyseCNA(; df=dfPooled, background=:cell_line, model=:poisson,
            fitting=:unclipped, bootstrapped=false).chromosomes.expected
    @test isequal(dfPooled, original)

    mktempdir() do directory
        pooledResult = CNAAnalysis.analyseCNA(; df=reverse(dfPooled), background=:cell_line,
            model=:poisson, fitting=:unclipped, bootstrapped=false)
        cloneName = CNAAnalysis.resultName(cloneResult.settings)
        @test CNAAnalysis.resultName(pooledResult.settings) == cloneName * "_cell_line"
        historicalSettings = (; cloneResult.settings..., fitRevision=nothing)
        @test cloneName == "fit_v$(CNACalibration.fitRevision)_" * CNAAnalysis.resultName(historicalSettings)
        clonePath = CNAAnalysis.saveCNAResults(cloneResult; root=directory)
        pooledPath = CNAAnalysis.saveCNAResults(pooledResult; root=directory)
        @test clonePath != pooledPath
        @test endswith(pooledPath, "_cell_line.jld2")
        restored = CNAAnalysis.loadCNAResults(pooledPath)
        @test isequal(restored.clones, pooledResult.clones)
        @test isequal(restored.settings, pooledResult.settings)
        compared = CNAAnalysis.compareCNAResults([clonePath, pooledPath])
        @test nrow(compared.clones) == 6
        @test length(unique(compared.clones.selection)) == 2
        @test nrow(compared.outliers) ==
            count(cloneResult.chromosomes.outlier .| reverse(pooledResult.chromosomes.outlier))
    end
end

@testset "Pooled calibration paths and read-only scope isolation" begin
    dfPooled = vcat(dfFixture[1:3, :], dfFixture[1:3, :])
    dfPooled.cell_population[4:6] .= :B6
    dfPooled.total .= [2, 4, 6, 3, 5, 7]
    mktempdir() do directory
        legacyPath = joinpath(directory, "Figures", "human", "unique", "ChromosomeCalibration", "checkpoint.bin")
        pooledPath = joinpath(directory, "Figures", "human", "unique", "ChromosomeCalibration",
            "fit_v$(CNACalibration.fitRevision)", "cell_line", "nb2", "checkpoint.bin")
        @test CNAAnalysis.checkpointPath(:unique, :nb2; root=directory, background=:cell_line) == pooledPath
        @test CNAAnalysis.checkpointPath(:unique, :nb2; root=directory) ==
            joinpath(directory, "Figures", "human", "unique", "ChromosomeCalibration",
                     "fit_v$(CNACalibration.fitRevision)", "nb2", "checkpoint.bin")
        mkpath(dirname(legacyPath))
        historicalCSV = joinpath(dirname(legacyPath), "ChromosomeCalibration.csv")
        write(historicalCSV, "historical scores")
        CNAAnalysis.runCalibration(:unique; df=dfPooled, nSim=3, checkpoint=legacyPath, progressEvery=0)
        @test read(historicalCSV, String) == "historical scores"
        @test isfile(legacyPath * ".scores.csv")
        legacyHash = sha256(read(legacyPath))
        # A clone checkpoint is never a fallback for a missing pooled checkpoint.
        @test_throws ArgumentError CNAAnalysis.analyseCNA(; df=dfPooled, nSim=3,
            background=:cell_line, root=directory)
        @test !ispath(pooledPath)
        @test sha256(read(legacyPath)) == legacyHash
        @test_throws ArgumentError CNAAnalysis.analyseCNA(; df=dfPooled, nSim=3,
            background=:cell_line, checkpoint=legacyPath)
        CNAAnalysis.runCalibration(:unique; df=dfPooled, nSim=3, background=:cell_line,
            root=directory, progressEvery=0)
        pooledHash = sha256(read(pooledPath))
        result = CNAAnalysis.analyseCNA(; df=dfPooled, nSim=3, background=:cell_line, root=directory)
        @test result.settings.calibrationPath == pooledPath
        @test all(==(3), result.chromosomes.calibration_nsim)
        @test result.chromosomes.outlier == (result.chromosomes.pvalue .< 0.05)
        @test_throws ArgumentError CNAAnalysis.analyseCNA(; df=dfPooled, nSim=3, checkpoint=pooledPath)
        @test sha256(read(pooledPath)) == pooledHash
        @test sha256(read(legacyPath)) == legacyHash
        @test_throws ArgumentError CNAAnalysis.analyseCNA(; df=dfPooled, nSim=3, root=directory)
    end
end

@testset "Calibration loads one model without changing or extending checkpoints" begin
    mktempdir() do directory
        path = joinpath(directory, "checkpoint.bin")
        CNACalibration.calibrateCNAChromosomes(dfFixture; nSim=9, checkpoint=path, progressEvery=0)
        # The second fit is unfinished: selected-model reads must still work.
        cached = deserialize(path)
        cached.state.completed_rid_mid[1, 2] = 3
        cached.state.status_rid_mid[1, 2] = :partial
        serialize(path, cached)
        before = sha256(read(path))
        result = CNAAnalysis.analyseCNA(; df=dfFixture, checkpoint=path, nSim=9)
        @test result.chromosomes.outlier == (result.chromosomes.two_sided_calibrated_p .< 0.05)
        @test result.chromosomes.raw_outlier == (result.chromosomes.two_sided_score .< 0.05)
        @test all(==(9), result.chromosomes.calibration_nsim[1:6])
        @test sha256(read(path)) == before
        @test_throws ArgumentError CNAAnalysis.analyseCNA(; df=dfFixture, checkpoint=path,
                                                          fitting=:joint_mle, nSim=9)
        @test_throws ArgumentError CNAAnalysis.analyseCNA(; df=dfFixture,
            checkpoint=joinpath(directory, "absent.bin"), nSim=9)
        @test_throws ArgumentError CNAAnalysis.analyseCNA(; df=dfFixture, checkpoint=path,
                                                          nSim=9, fitOptions=(; c=2.0))
        @test sha256(read(path)) == before
        for fitting in (:rate_clipped, :dispersion_clipped, :unclipped)
            selectedPath = joinpath(directory, "$fitting.bin")
            CNAAnalysis.runCalibration(:unique; df=dfFixture, fitting=fitting, nSim=3,
                                      checkpoint=selectedPath, progressEvery=0)
            selected = CNAAnalysis.analyseCNA(; df=dfFixture, fitting=fitting, nSim=3,
                                              checkpoint=selectedPath)
            @test all(==(3), selected.chromosomes.calibration_nsim[1:6])
        end
    end
end

@testset "Poisson bootstrap repeats the full-fit assessment" begin
    mktempdir() do directory
        path = joinpath(directory, "poisson.bin")
        result = CNAAnalysis.runCalibration(:unique; df=dfFixture, model=:poisson,
            fitting=:ols, nSim=9, checkpoint=path, progressEvery=0)
        selected = CNAAnalysis.analyseCNA(; df=dfFixture, model=:poisson, fitting=:ols,
                                          nSim=9, checkpoint=path)
        @test selected.chromosomes.pvalue == selected.chromosomes.two_sided_calibrated_p
        @test selected.chromosomes.outlier == (selected.chromosomes.pvalue .< 0.05)
        rid = 2
        _reference = [1, 3, 4, 5, 6]
        rate = dfFixture.chrom_size[_reference] \ dfFixture.total[_reference]
        fullRate = dfFixture.chrom_size[1:6] \ dfFixture.total[1:6]
        observed = CNACalibration.logScores(dfFixture.total[rid], fullRate * dfFixture.chrom_size[rid], 0.0)[3]
        extremeCount = 0
        modelId = findfirst(==(:poisson_ols), CNACalibration.supportedCalibrationModels)
        for sid in 1:9
            rng = MersenneTwister(UInt32[2026, modelId, rid, sid])
            reference_cid = [rand(rng, Poisson(rate * x)) for x in dfFixture.chrom_size[_reference]]
            target = rand(rng, Poisson(rate * dfFixture.chrom_size[rid]))
            fittedRate = vcat(dfFixture.chrom_size[_reference], dfFixture.chrom_size[rid]) \ vcat(reference_cid, target)
            score = CNACalibration.logScores(target, fittedRate * dfFixture.chrom_size[rid], 0.0)[3]
            extremeCount += score <= observed
        end
        @test selected.chromosomes.two_sided_calibrated_p[rid] == (1 + extremeCount) / 10
    end
end

@testset "JLD2 round trips and identity-aligned comparisons" begin
    mktempdir() do directory
        firstResult = CNAAnalysis.analyseCNA(; df=dfFixture, bootstrapped=false)
        secondResult = CNAAnalysis.analyseCNA(; df=reverse(dfFixture), model=:poisson,
                                             fitting=:ols, bootstrapped=false)
        firstPath = CNAAnalysis.saveCNAResults(firstResult; path=joinpath(directory, "first.jld2"))
        secondPath = CNAAnalysis.saveCNAResults(secondResult; path=joinpath(directory, "second.jld2"))
        restored = CNAAnalysis.loadCNAResults(firstPath)
        @test isequal(restored.chromosomes, firstResult.chromosomes)
        @test isequal(restored.clones, firstResult.clones)
        @test isequal(restored.settings, firstResult.settings)
        compared = CNAAnalysis.compareCNAResults([firstPath, secondPath])
        @test nrow(compared.clones) == 4
        expectedFlags_rid = firstResult.chromosomes.outlier .| reverse(secondResult.chromosomes.outlier)
        @test nrow(compared.outliers) == count(expectedFlags_rid)
        changedResult = CNAAnalysis.analyseCNA(; df=dfFixture, bootstrapped=false, q=0.01)
        changedPath = CNAAnalysis.saveCNAResults(changedResult; path=joinpath(directory, "changed.jld2"))
        @test_throws ArgumentError CNAAnalysis.compareCNAResults([firstPath, changedPath])
        @test_throws ArgumentError CNAAnalysis.compareCNAResults([firstPath, firstPath])
    end
end

# @h1 Conditional Poisson accumulation ======================

@testset "Fixed-total allocation, inclusive tails and zero clones" begin
    df = DataFrame(cell_line=fill(:line, 6), cell_population=repeat([:A, :zero, :tie], 2),
        chrom=repeat([:chr1, :chr2], inner=3), chrom_size=[2, 2, 1, 1, 1, 1],
        total=[15, 0, 1, 15, 0, 0])
    result = CNAAnalysis.analysePoissonAccumulation(df; dataset=:example, nSim=99, seed=17)
    @test select(result.chromosomes, propertynames(df)) == df
    @test result.chromosomes.expected == [20, 0, 0.5, 10, 0, 0.5]
    @test result.settings.method === :conditional_poisson_chi2
    @test isequal(result.chromosomes.chi2_contribution, [1.25, missing, 0.5, 2.5, missing, 0.5])
    row, zeroRow, tieRow = eachrow(result.clones)
    @test (row.CNA_total, row.chi2) == (30, 3.75)
    # For this 2:1 example X² is 0.15*(Y₁-20)². Integer distance gives an
    # independent check of both inclusive tails without floating-point ties.
    rng = MersenneTwister(17)
    distance_sid = [abs(first(rand(rng, Multinomial(30, [2/3, 1/3]))) - 20) for sid in 1:99]
    @test row.p_lower == (1 + count(<=(5), distance_sid)) / 100
    @test row.p_upper == (1 + count(>=(5), distance_sid)) / 100
    @test row.pvalue == min(1, 2 * min(row.p_lower, row.p_upper))
    @test [row.simulated_lower, row.simulated_median, row.simulated_upper] ≈
          quantile(0.15 .* distance_sid.^2, [0.025, 0.5, 0.975])
    @test zeroRow.CNA_total == 0 && all(ismissing, (zeroRow.chi2, zeroRow.pvalue))
    @test (tieRow.chi2, tieRow.p_lower, tieRow.p_upper, tieRow.pvalue) == (1, 1, 1, 1)

    # 100*(7/25) rounds above 28. Counts 27 and 29 on chr1 must both tie.
    dfNear = df[[1, 4], :]
    dfNear.chrom_size .= [7, 18]
    dfNear.total .= [29, 71]
    near = only(eachrow(CNAAnalysis.analysePoissonAccumulation(dfNear; dataset=:example,
                                                              nSim=99, seed=17).clones))
    rng = MersenneTwister(17)
    distance_sid = [abs(first(rand(rng, Multinomial(100, [7/25, 18/25]))) - 28) for sid in 1:99]
    @test (near.p_lower, near.p_upper) ==
          ((1 + count(<=(1), distance_sid)) / 100, (1 + count(>=(1), distance_sid)) / 100)
end

@testset "Conditional allocation cache reuse and input identity" begin
    mktempdir() do root
        dataDir = mkpath(joinpath(root, "Data"))
        csv = joinpath(dataDir, CNAAnalysis.sourceConfig(:human).files.unique)
        sizes = joinpath(dataDir, "hg38_chrom_sizes.tsv")
        _chr = vcat(["chr$i" for i in 1:22], "chrX")
        write(csv, "cell_line,cell_population,chrom,total,display_name\n" *
                   join(("line,A,$chr,1,example\n" for chr in _chr)))
        write(sizes, join(("$chr\t$i\n" for (i, chr) in enumerate(_chr))))
        runTest(; nSim=9, seed=17) = CNAAnalysis.loadOrRunPoissonAccumulation(:unique; nSim, seed, root)
        firstRun = runTest()
        dfInput = CNAAnalysis.loadCNAData(:unique; dataDir)
        dfInput.total[end] = 0
        @test_throws ArgumentError CNAAnalysis.analysePoissonAccumulation(dfInput[1:end-1, :];
                                                                          dataset=:unique, nSim=9)
        directory = joinpath(dataDir, "Results", "human", "unique", "PoissonAccumulation")
        path = only(readdir(directory; join=true))
        before = stat(path)
        loaded = @test_logs (:info, "Loaded saved Poisson accumulation test") runTest()
        @test isequal(firstRun, loaded)
        @test stat(path).inode == before.inode && stat(path).mtime == before.mtime
        runTest(; nSim=10)
        runTest(; seed=18)
        write(csv, replace(read(csv, String), "chr1,1," => "chr1,2,"))
        changedCounts = runTest()
        @test only(changedCounts.clones.CNA_total) == 24
        write(sizes, replace(read(sizes, String), "chr1\t1\n" => "chr1\t30\n"))
        changedSizes = runTest()
        @test changedSizes.chromosomes.expected != changedCounts.chromosomes.expected
        @test length(readdir(directory)) == 5
        @test isequal(CNAAnalysis.loadCNAResults(path), firstRun)

        for path in CNAAnalysis.inputPaths(:mouse, :unique, joinpath(CNAAnalysis.projectRoot, "Data"))
            cp(path, joinpath(dataDir, basename(path)))
        end
        mouse = CNAAnalysis.loadOrRunPoissonAccumulation(:unique; source=:mouse, nSim=9, seed=17, root)
        @test mouse.settings.assembly == :mm39 && nrow(mouse.clones) == 19
        @test length(readdir(joinpath(dataDir, "Results", "mouse", "unique", "PoissonAccumulation"))) == 1
    end
end
