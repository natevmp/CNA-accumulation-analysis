using Test
using DataFrames
using Distributions
using Random
using Serialization

include("../src/cnaBackgrounds.jl")
include("../src/cnaCalibration.jl")

@testset "Log tails and Monte Carlo uncertainty" begin
    for n in (0, 1, 5, 20), μ in (0.1, 3.0, 10.0), dispersion in (0.0, 0.4)
        d = CNABackgrounds.RobustNB2.nb2Distribution(μ, dispersion)
        actual = exp.(CNACalibration.logScores(n, μ, dispersion))
        @test actual[1] ≈ ccdf(d, n - 1)
        @test actual[2] ≈ cdf(d, n)
        @test actual[3] ≈ min(1.0, 2 * min(actual[1], actual[2]))
    end
    # Underflowed ordinary tails must retain distinguishable log scores.
    @test CNACalibration.logScores(1000, 1.0, 0.0)[1] < CNACalibration.logScores(900, 1.0, 0.0)[1] < 0
    interval = CNACalibration.monteCarloInterval(0, 100, 0.95)
    @test interval[1] == 0
    @test interval[2] ≈ 1 - 0.025^(1 / 100)
    interval = CNACalibration.monteCarloInterval(100, 100, 0.95)
    @test interval[1] ≈ 0.025^(1 / 100)
    @test interval[2] == 1
end

@testset "Target-specific bootstrap and resumption" begin
    df = DataFrame(cell_line=repeat([:clone, :zero, :singleton], inner=6),
                   cell_population=fill(:B5, 18), chrom=repeat(Symbol.("chr" .* string.(1:6)), 3),
                   chrom_size=repeat(collect(range(0.5e8, 2.5e8; length=6)), 3),
                   total=vcat([0, 2, 8, 4, 11, 12], zeros(Int, 6), [0, 0, 0, 7, 0, 0]))
    original = copy(df)
    result = CNACalibration.calibrateCNAChromosomes(df; nSim=9, progressEvery=0)
    @test isequal(df, original)
    @test result.chromosomes.chrom == df.chrom
    @test nrow(result.scores) == 2nrow(df)
    for model in (:nb2, :nb2_mle)
        @test result.chromosomes[16, Symbol(model, "_calibration_status")] == :unidentified_background
        @test ismissing(result.chromosomes[16, Symbol(model, "_enrichment_calibrated_p")])
        @test ismissing(result.chromosomes[16, Symbol(model, "_calibrated_outlier")])
        @test all(==(:all_zero_reference), result.chromosomes[7:12, Symbol(model, "_calibration_status")])
        @test all(==(1.0), result.chromosomes[7:12, Symbol(model, "_two_sided_calibrated_p")])
        @test all(iszero, result.chromosomes[7:12, Symbol(model, "_calibration_nsim")])
        for row in eachrow(subset(result.scores, :model => ByRow(==(model)),
                                   :calibration_status => ByRow(==(:calibrated))))
            @test row.calibration_nsim == 9
            for tail in CNACalibration.tailNames
                @test row[Symbol(tail, "_calibrated_p")] == (1 + row[Symbol(tail, "_extreme_count")]) / 10
            end
        end

        # Independently draw the first target's null and fit each simulated
        # reference directly, then compare ordinary CDF scores with observation.
        rid = 2
        _reference = [1, 3, 4, 5, 6]
        fitFunction = model == :nb2 ? CNABackgrounds.RobustNB2.fitRobustNB2 : CNABackgrounds.RobustNB2.fitNB2MLE
        fitted = fitFunction(df.total[_reference], df.chrom_size[_reference])
        observedDistribution = CNABackgrounds.RobustNB2.nb2Distribution(fitted.rate * df.chrom_size[rid], fitted.dispersion)
        n = df.total[rid]
        observedScore_tid = [ccdf(observedDistribution, n - 1), cdf(observedDistribution, n)]
        push!(observedScore_tid, min(1.0, 2 * minimum(observedScore_tid)))
        extreme_tid = zeros(Int, 3)
        modelId = model == :nb2 ? 1 : 2
        for sid in 1:9
            rng = MersenneTwister(UInt32[2026, modelId, rid, sid])
            drawn_cid = [rand(rng, CNABackgrounds.RobustNB2.nb2Distribution(fitted.rate * x, fitted.dispersion))
                         for x in df.chrom_size[_reference]]
            target = rand(rng, observedDistribution)
            refitted = fitFunction(drawn_cid, df.chrom_size[_reference])
            d = CNABackgrounds.RobustNB2.nb2Distribution(refitted.rate * df.chrom_size[rid], refitted.dispersion)
            score_tid = [ccdf(d, target - 1), cdf(d, target)]
            push!(score_tid, min(1.0, 2 * minimum(score_tid)))
            extreme_tid .+= score_tid .<= observedScore_tid
        end
        actual = only(eachrow(subset(result.scores, :row_index => ByRow(==(rid)), :model => ByRow(==(model)))))
        @test [actual.enrichment_extreme_count, actual.depletion_extreme_count, actual.two_sided_extreme_count] == extreme_tid
        changed = copy(df)
        changed.total[rid] = 30
        changedResult = CNACalibration.calibrateCNAChromosomes(changed; models=model, targets=[rid], nSim=9, progressEvery=0)
        @test changedResult.scores.rate_loo[1] == actual.rate_loo
        @test isequal(changedResult.scores.dispersion_loo[1], actual.dispersion_loo)
        @test all(ismissing, changedResult.chromosomes[[1, 3, 4], Symbol(model, "_enrichment_calibrated_p")])
    end
    mktempdir() do directory
        checkpoint = joinpath(directory, "checkpoint.bin")
        pilot = CNACalibration.calibrateCNAChromosomes(df; targets=[2, 4], nSim=3,
            checkpoint=checkpoint, checkpointEvery=2, progressEvery=0)
        checkpointBytes = read(checkpoint)
        @test_throws ArgumentError CNACalibration.calibrateCNAChromosomes(df; targets=[2, 4],
            nSim=9, checkpoint=checkpoint, simulate=false, progressEvery=0)
        @test read(checkpoint) == checkpointBytes
        resumed = CNACalibration.calibrateCNAChromosomes(df; targets=[2, 4], nSim=9,
            checkpoint=checkpoint, checkpointEvery=2, progressEvery=0)
        fresh = CNACalibration.calibrateCNAChromosomes(df; targets=[2, 4], nSim=9, progressEvery=0)
        @test isequal(resumed.scores, fresh.scores)
        @test isequal(resumed.chromosomes, fresh.chromosomes)
        checkpointBytes = read(checkpoint)
        loaded = CNACalibration.calibrateCNAChromosomes(df; targets=[2, 4], nSim=9,
            checkpoint=checkpoint, simulate=false, progressEvery=0)
        @test isequal(loaded.chromosomes, resumed.chromosomes)
        @test read(checkpoint) == checkpointBytes
        @test_throws ArgumentError CNACalibration.calibrateCNAChromosomes(df;
            checkpoint=joinpath(directory, "absent.bin"), simulate=false)
        @test all(==(3), pilot.scores.calibration_nsim)
        # Emulate interruption within a target by saving a smaller completed
        # prefix, then verify remaining draws reproduce the uninterrupted run.
        firstCheckpoint = joinpath(directory, "partial.bin")
        prefix = CNACalibration.calibrateCNAChromosomes(df; targets=[2], nSim=3,
            checkpoint=firstCheckpoint, progressEvery=0)
        cached = deserialize(firstCheckpoint)
        cached.state.status_rid_mid[2, :] .= :partial
        serialize(firstCheckpoint, cached)
        partial = CNACalibration.calibrateCNAChromosomes(df; targets=[2], nSim=9,
            checkpoint=firstCheckpoint, progressEvery=0)
        @test isequal(partial.scores, subset(fresh.scores, :row_index => ByRow(==(2))))
        @test_throws ArgumentError CNACalibration.calibrateCNAChromosomes(df; targets=[2, 4], nSim=3, checkpoint=checkpoint)
        @test_throws ArgumentError CNACalibration.calibrateCNAChromosomes(df; targets=[2], checkpoint=checkpoint)
        @test_throws ArgumentError CNACalibration.calibrateCNAChromosomes(df; targets=[2, 4], fitOptions=(; c=2.0), checkpoint=checkpoint)
        @test_throws ArgumentError CNACalibration.calibrateCNAChromosomes(df; targets=[2, 4], seed=4, checkpoint=checkpoint)
    end
    annotated = CNABackgrounds.fitCNABackgrounds(df; models=(:nb2, :nb2_mle)).chromosomes
    selected = CNACalibration.calibrateCNAChromosomes(annotated; targets=[2], nSim=3, progressEvery=0)
    @test selected.chromosomes.nb2_expected[1] == annotated.nb2_expected[1]
    @test_throws ArgumentError CNACalibration.calibrateCNAChromosomes(df; models=:unknown)
    @test_throws ArgumentError CNACalibration.calibrateCNAChromosomes(df; targets=[2, 2])
    @test_throws ArgumentError CNACalibration.calibrateCNAChromosomes(df; nSim=0)
    @test_throws ArgumentError CNACalibration.calibrateCNAChromosomes(df; fitOptions=(; c=Inf))
end

@testset "Cell-line backgrounds retain observation-specific calibration" begin
    # Both cell lines and populations are interleaved in the input.
    df = DataFrame(cell_line=repeat([:A, :B], 6),
        cell_population=repeat([:p1, :p1, :p2, :p2], 3),
        chrom=repeat([:chr1, :chr2, :chr3], inner=4),
        chrom_size=repeat([1.0e8, 1.5e8, 2.0e8], inner=4),
        total=[1, 10, 9, 21, 4, 17, 8, 18, 3, 11, 12, 16])
    original = copy(df)
    rid = 3
    _group = [1, 3, 5, 7, 9, 11]
    _reference = [1, 5, 7, 9, 11] # Retains p1's chr1 at row 1.
    for (model, assessment) in ((:nb2, :loo), (:poisson_mle, :full))
        pooled = CNACalibration.calibrateCNAChromosomes(df; models=model,
            background=:cell_line, assessment, nSim=5, progressEvery=0)
        @test isequal(df, original)
        @test isequal(select(pooled.chromosomes, propertynames(df)), df)
        @test sort(pooled.scores.row_index) == collect(1:nrow(df))
        @test pooled.settings.background == :cell_line
        @test pooled.chromosomes[!, Symbol(model, "_calibrated_outlier")] ==
            (pooled.chromosomes[!, Symbol(model, "_two_sided_calibrated_p")] .< 0.05)

        # Direct pooled fits and independent draws at the original global row ID.
        fitDirect = model == :nb2 ? CNABackgrounds.RobustNB2.fitRobustNB2 :
            ((count_cid, length_cid) -> (rate=sum(count_cid) / sum(length_cid), dispersion=0.0))
        reference = fitDirect(df.total[_reference], df.chrom_size[_reference])
        assessed = assessment == :full ? fitDirect(df.total[_group], df.chrom_size[_group]) : reference
        observedLogScore_tid = CNACalibration.logScores(df.total[rid],
            assessed.rate * df.chrom_size[rid], assessed.dispersion)
        actual = only(eachrow(subset(pooled.scores, :row_index => ByRow(==(rid)))))
        @test actual.rate_loo ≈ reference.rate
        @test actual.dispersion_loo ≈ reference.dispersion
        @test actual.expected ≈ assessed.rate * df.chrom_size[rid]
        extreme_tid = zeros(Int, 3)
        modelId = findfirst(==(model), CNACalibration.supportedCalibrationModels)
        for sid in 1:5
            rng = MersenneTwister(UInt32[2026, modelId, rid, sid])
            drawn_cid = [rand(rng, CNABackgrounds.RobustNB2.nb2Distribution(
                reference.rate * x, reference.dispersion)) for x in df.chrom_size[_reference]]
            target = rand(rng, CNABackgrounds.RobustNB2.nb2Distribution(
                reference.rate * df.chrom_size[rid], reference.dispersion))
            refitted = assessment == :full ?
                fitDirect(vcat(drawn_cid, target), vcat(df.chrom_size[_reference], df.chrom_size[rid])) :
                fitDirect(drawn_cid, df.chrom_size[_reference])
            simulatedLogScore_tid = CNACalibration.logScores(target,
                refitted.rate * df.chrom_size[rid], refitted.dispersion)
            extreme_tid .+= simulatedLogScore_tid .<= observedLogScore_tid
        end
        @test [actual.enrichment_extreme_count, actual.depletion_extreme_count,
               actual.two_sided_extreme_count] == extreme_tid

        changed = copy(df)
        changed.total[2:2:end] .*= 10
        separate = CNACalibration.calibrateCNAChromosomes(changed; models=model,
            background=:cell_line, assessment, targets=[rid], nSim=5, progressEvery=0)
        @test isequal(separate.scores, subset(pooled.scores, :row_index => ByRow(==(rid))))
        changed = copy(df)
        changed.total[rid] += 20
        excluded = CNACalibration.calibrateCNAChromosomes(changed; models=model,
            background=:cell_line, assessment, targets=[rid], nSim=1, progressEvery=0)
        @test excluded.scores.rate_loo[1] == actual.rate_loo
        @test excluded.scores.dispersion_loo[1] == actual.dispersion_loo

        mktempdir() do directory
            clonePath = joinpath(directory, "clone.bin")
            pooledPath = joinpath(directory, "pooled.bin")
            CNACalibration.calibrateCNAChromosomes(df; models=model, assessment,
                targets=[rid], nSim=3, checkpoint=clonePath, progressEvery=0)
            cached = deserialize(clonePath)
            currentSettings = (version=1, fitRevision=2, models=(model,), seed=2026,
                fitOptions=CNACalibration.defaultFitOptions, targets=(rid,))
            assessment == :full && (currentSettings = merge(currentSettings, (; version=2, assessment=:full)))
            @test cached.settings == currentSettings
            @test isequal(cached.input, select(df, :cell_line, :cell_population, :chrom, :total, :chrom_size))
            CNACalibration.calibrateCNAChromosomes(df; models=model, assessment,
                background=:cell_line, targets=[rid], nSim=3, checkpoint=pooledPath, progressEvery=0)
            @test deserialize(pooledPath).settings == merge(currentSettings, (; background=:cell_line))
            for (path, background) in ((clonePath, :cell_line), (pooledPath, :clone)), simulate in (true, false)
                checkpointBytes = read(path)
                @test_throws ArgumentError CNACalibration.calibrateCNAChromosomes(df; models=model,
                    assessment, background, targets=[rid], nSim=3, checkpoint=path, simulate, progressEvery=0)
                @test read(path) == checkpointBytes
            end
            resumed = CNACalibration.calibrateCNAChromosomes(df; models=model, assessment,
                background=:cell_line, targets=[rid], nSim=5, checkpoint=pooledPath, progressEvery=0)
            @test isequal(resumed.scores, subset(pooled.scores, :row_index => ByRow(==(rid))))
            loaded = CNACalibration.calibrateCNAChromosomes(df; models=model, assessment,
                background=:cell_line, targets=[rid], nSim=5, checkpoint=pooledPath,
                simulate=false, progressEvery=0)
            @test isequal(loaded.chromosomes, resumed.chromosomes)
            loadedClone = CNACalibration.calibrateCNAChromosomes(df; models=model, assessment,
                targets=[rid], nSim=3, checkpoint=clonePath, simulate=false, progressEvery=0)
            @test loadedClone.settings.version == currentSettings.version
            # Old clone and pooled checkpoints are never mixed with current raw
            # scores, even for completed, read-only requests.
            for (path, background) in ((clonePath, :clone), (pooledPath, :cell_line))
                stored = deserialize(path)
                historicalSettings = (; (key => value for (key, value) in pairs(stored.settings)
                    if key != :fitRevision)...)
                for settings in (historicalSettings, merge(stored.settings, (; fitRevision=1)))
                    serialize(path, merge(stored, (; settings)))
                    checkpointBytes = read(path)
                    for simulate in (false, true)
                        exception = try
                            CNACalibration.calibrateCNAChromosomes(df; models=model, assessment,
                                background, targets=[rid], nSim=3, checkpoint=path, simulate, progressEvery=0)
                            nothing
                        catch caught
                            caught
                        end
                        @test exception isa ArgumentError
                        @test occursin("fitRevision", sprint(showerror, exception))
                        @test read(path) == checkpointBytes
                    end
                end
            end
        end
    end
    small = df[[1, 3, 5], :]
    pooledSmall = CNACalibration.calibrateCNAChromosomes(small; models=:poisson_mle,
        background=:cell_line, assessment=:full, nSim=1, progressEvery=0)
    @test nrow(pooledSmall.scores) == 3
    @test_throws ArgumentError CNACalibration.calibrateCNAChromosomes(small; progressEvery=0)
    @test_throws ArgumentError CNACalibration.calibrateCNAChromosomes(small[1:2, :];
        background=:cell_line, progressEvery=0)
    @test_throws ArgumentError CNACalibration.calibrateCNAChromosomes(vcat(df, df[3:3, :]);
        background=:cell_line, progressEvery=0)
    repeated = copy(df)
    repeated.chrom[5] = repeated.chrom[1]
    @test_throws ArgumentError CNACalibration.calibrateCNAChromosomes(repeated; progressEvery=0)
    @test_throws ArgumentError CNACalibration.calibrateCNAChromosomes(df; background=:unknown, progressEvery=0)
end

@testset "Deterministic bounded worker batches" begin
    df = DataFrame(cell_line=fill(:A, 6), cell_population=fill(:p1, 6),
        chrom=Symbol.("chr" .* string.(1:6)),
        chrom_size=[0.5e8, 0.8e8, 1.1e8, 1.4e8, 1.8e8, 2.5e8],
        total=[0, 2, 8, 4, 11, 12])
    for (model, assessment) in ((:nb2, :loo), (:nb2_mle, :loo),
                               (:poisson, :full), (:poisson_mle, :full),
                               (:poisson_mle, :loo), (:poisson_ols, :full))
        serial = CNACalibration.calibrateCNAChromosomes(df; models=model, assessment,
            targets=[2, 4], nSim=11, workers=1, batchSize=3, checkpointEvery=5, progressEvery=0)
        parallel = CNACalibration.calibrateCNAChromosomes(df; models=model, assessment,
            targets=[2, 4], nSim=11, workers=Threads.nthreads(), batchSize=4,
            checkpointEvery=7, progressEvery=0)
        @test isequal(serial.scores, parallel.scores)
        @test isequal(serial.chromosomes, parallel.chromosomes)
        @test serial.settings == parallel.settings
        mktempdir() do directory
            checkpoint = joinpath(directory, "prefix.bin")
            CNACalibration.calibrateCNAChromosomes(df; models=model, assessment,
                targets=[2, 4], nSim=3, workers=1, batchSize=2, checkpoint,
                progressEvery=0)
            stored = deserialize(checkpoint)
            stored.state.status_rid_mid[[2, 4], :] .= :partial
            serialize(checkpoint, stored)
            resumed = CNACalibration.calibrateCNAChromosomes(df; models=model, assessment,
                targets=[2, 4], nSim=11, workers=Threads.nthreads(), batchSize=4,
                checkpointEvery=5, checkpoint, progressEvery=0)
            @test isequal(resumed.scores, serial.scores)
            @test isequal(resumed.chromosomes, serial.chromosomes)
        end
    end
    # Every worker must finish before a failing batch returns to the coordinator;
    # no partial batch reduction may be committed. The same prefix can be retried.
    for workers in unique([1, Threads.nthreads()])
        completed = Threads.Atomic{Int}(0)
        runWorker = function(firstSim, lastSim)
            try
                firstSim <= 6 <= lastSim && error("synthetic replicate failure")
                return (lastSim - firstSim + 1, sum(firstSim:lastSim), 0)
            finally
                Threads.atomic_add!(completed, 1)
            end
        end
        prefix = CNACalibration.replicateBatch(runWorker, 1, 3, workers)
        original = prefix
        completed[] = 0
        @test_throws Exception prefix = prefix .+ CNACalibration.replicateBatch(runWorker, 4, 9, workers)
        @test prefix == original
        @test completed[] == min(workers, 6)
        retryWorker = (firstSim, lastSim) -> (lastSim - firstSim + 1, sum(firstSim:lastSim), 0)
        prefix = prefix .+ CNACalibration.replicateBatch(retryWorker, 4, 9, workers)
        @test prefix == (9, sum(1:9), 0)
    end
    @test_throws ArgumentError CNACalibration.calibrateCNAChromosomes(df; workers=0)
    @test_throws ArgumentError CNACalibration.calibrateCNAChromosomes(df; batchSize=0)
end

@testset "Coordinator cancellation drains launched workers" begin
    # Isolate scheduler/cancellation regressions so a broken drain cannot hang
    # the main suite. Only inject into our own sticky coordinator after its
    # workers are barrier-blocked and it has yielded at @sync's task wait.
    script = """
        using Test
        include($(repr(joinpath(@__DIR__, "..", "src", "cnaBackgrounds.jl"))))
        include($(repr(joinpath(@__DIR__, "..", "src", "cnaCalibration.jl"))))
        @testset "Barrier-controlled coordinator cancellation" begin
            for failWorker in (false, true)
                started = Channel{Task}(2)
                release = Channel{Nothing}(2)
                completed = Threads.Atomic{Int}(0)
                committed = Ref((3, 6, 0))
                cancelled = InterruptException()
                runWorker = function(firstSim, lastSim)
                    put!(started, current_task())
                    try
                        take!(release)
                        failWorker && firstSim == 4 && error("worker failed while draining")
                        return (lastSim - firstSim + 1, sum(firstSim:lastSim), 0)
                    finally
                        Threads.atomic_add!(completed, 1)
                    end
                end
                coordinator = @async try
                    delta = CNACalibration.replicateBatch(runWorker, 4, 9, 2)
                    committed[] = committed[] .+ delta
                catch exception
                    exception
                end
                _worker = [take!(started), take!(started)]
                # Main and coordinator are sticky on this thread; main cannot
                # resume from take! until the coordinator yields at its wait. No arbitrary
                # scheduling of a running/nonwaiting task, or blocking throwto.
                schedule(coordinator, cancelled; error=true)
                yield()
                @test !istaskdone(coordinator)
                @test completed[] == 0
                put!(release, nothing)
                put!(release, nothing)
                @test fetch(coordinator) === cancelled
                @test all(istaskdone, _worker)
                @test completed[] == 2
                @test committed[] == (3, 6, 0)
            end
        end
        """
    command = `$(Base.julia_cmd()) --threads=2 --project=$(dirname(@__DIR__)) --startup-file=no -e $script`
    mktemp() do path, io
        process = run(pipeline(command; stdout=io, stderr=io); wait=false)
        status = timedwait(() -> process_exited(process), 60.0)
        status == :timed_out && kill(process, Base.SIGKILL)
        wait(process)
        @test status == :ok
        success(process) || print(read(path, String))
        @test success(process)
    end
end

@testset "Calibrated decisions preserve raw scores" begin
    df = DataFrame(nb2_two_sided_score=[0.01, 0.04, 0.9, 0.001],
                   nb2_two_sided_calibrated_p=Union{Missing, Float64}[0.1, 0.02, 0.03, missing])
    rawScore_rid = copy(df.nb2_two_sided_score)
    CNACalibration.applyCalibratedOutliers!(df, :nb2; q=0.05)
    @test isequal(df.nb2_outlier, [false, true, true, missing])
    @test df.nb2_raw_outlier == [true, true, false, true]
    @test isequal(df.nb2_outlier, df.nb2_calibrated_outlier)
    CNACalibration.applyCalibratedOutliers!(df, :nb2; q=0.025)
    @test isequal(df.nb2_outlier, [false, true, false, missing])
    @test df.nb2_two_sided_score == rawScore_rid
    @test_throws ArgumentError CNACalibration.applyCalibratedOutliers!(df, :nb2; q=0)
end
