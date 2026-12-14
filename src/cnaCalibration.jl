module CNACalibration

using DataFrames
using Distributions
using Random
using Serialization
using ..CNABackgrounds

export calibrateCNAChromosomes, applyCalibratedOutliers!

const calibrationModels = (:nb2, :nb2_mle)
# Keep model identifiers/seeds stable across scheduling and checkpoint boundaries.
const supportedCalibrationModels = (:nb2, :nb2_mle, :nb2_rate_only,
    :nb2_dispersion_only, :nb2_unclipped, :poisson, :poisson_mle, :poisson_ols)
const fitRevision = 2
const tailNames = (:enrichment, :depletion, :two_sided)
const defaultFitOptions = (; c=1.345, dispersionC=2.5, tol=1e-8,
                           dispersionTol=1e-6, maxiter=200,
                           mleTol=1e-10, mleMaxiter=2000)

# Log tails distinguish extremely small scores that round to zero in ordinary
# probability arithmetic. The two-sided statistic is calibrated directly.
function logScores(n, μ, dispersion)
    d = CNABackgrounds.RobustNB2.nb2Distribution(μ, dispersion)
    enrichment = logccdf(d, n - 1)
    depletion = logcdf(d, n)
    return (enrichment, depletion, min(0.0, log(2.0) + min(enrichment, depletion)))
end

function fitReference(nCNA_cid, chrSize_cid, model, options)
    if model in (:poisson, :poisson_mle, :poisson_ols)
        counts_cid, sizes_cid = CNABackgrounds.RobustPoisson.checkedData(nCNA_cid, chrSize_cid)
        rate = if model == :poisson
            CNABackgrounds.RobustPoisson.fitRobustPoissonRate(counts_cid, sizes_cid;
                c=options.c, tol=options.tol, maxiter=options.maxiter).rate
        elseif model == :poisson_ols
            sizes_cid \ counts_cid
        else
            sum(counts_cid) / sum(sizes_cid)
        end
        return (rate=rate, dispersion=0.0, dispersion_status=:poisson, converged=true)
    end
    configuration = getproperty(CNABackgrounds.nb2Configurations, model)
    fit = model == :nb2_mle ?
        CNABackgrounds.RobustNB2.fitNB2MLE(nCNA_cid, chrSize_cid;
            tol=options.mleTol, maxiter=options.mleMaxiter) :
        CNABackgrounds.RobustNB2.fitRobustNB2(nCNA_cid, chrSize_cid;
            c=configuration.rateClipping ? options.c : Inf,
            dispersionC=configuration.dispersionClipping ? options.dispersionC : Inf,
            tol=options.tol, dispersionTol=options.dispersionTol, maxiter=options.maxiter)
    fit.converged || error("$model reference fit did not converge; failed fits are not discarded")
    return fit
end

# Clopper–Pearson interval for the simulation exceedance probability. This is
# Monte Carlo uncertainty, not a count prediction interval or parameter CI.
function monteCarloInterval(k, b, coverage)
    tail = (1 - coverage) / 2
    lower = k == 0 ? 0.0 : quantile(Beta(k, b - k + 1), tail)
    upper = k == b ? 1.0 : quantile(Beta(k + 1, b - k), 1 - tail)
    return (lower, upper)
end

function emptyState(nRows, nModels)
    return (
        completed_rid_mid=zeros(Int, nRows, nModels),
        extreme_rid_mid_tid=zeros(Int, nRows, nModels, length(tailNames)),
        status_rid_mid=fill(:pending, nRows, nModels),
    )
end

# @h1 Independent bootstrap batches ==========================

# Workers own all mutable simulation data. A failed/interrupted batch contributes
# nothing: the coordinator can safely redo it from the last committed prefix.
function replicateBatch(runWorker, firstSim, lastSim, workers)
    nWorkers = min(workers, lastSim - firstSim + 1)
    nWorkers == 1 && return runWorker(firstSim, lastSim)
    extreme_wid = Vector{NTuple{3, Int}}(undef, nWorkers)
    task_wid = Task[]
    # Drain this bounded batch before delivering Ctrl-C to the coordinator.
    Base.disable_sigint() do
        try
            @sync for wid in 1:nWorkers
                firstWorker = firstSim + fld((wid - 1) * (lastSim - firstSim + 1), nWorkers)
                lastWorker = firstSim + fld(wid * (lastSim - firstSim + 1), nWorkers) - 1
                push!(task_wid, Threads.@spawn extreme_wid[wid] = runWorker(firstWorker, lastWorker))
            end
        finally
            # @sync itself can be interrupted at its wait. Drain launched workers
            # before propagating that exception; worker failures must not mask it.
            # As with ordinary Julia cleanup, repeated forced interruption of this
            # finally block (or process termination) is outside the guarantee.
            for task in task_wid
                wait(task; throw=false)
            end
        end
    end
    return ntuple(tid -> sum(extreme[tid] for extreme in extreme_wid), 3)
end

function bootstrapWorker(firstSim, lastSim, referenceDistribution_cid,
                         targetDistribution, fitLength_cid, targetLength,
                         model, options, assessment, observedLogScores,
                         seed, modelId, rid, poissonExposure)
    simulatedCount_cid = zeros(Int, length(fitLength_cid))
    rng = MersenneTwister(0)
    extreme = (0, 0, 0)
    for sid in firstSim:lastSim
        Random.seed!(rng, UInt32[seed, modelId, rid, sid])
        for cid in eachindex(referenceDistribution_cid)
            simulatedCount_cid[cid] = rand(rng, referenceDistribution_cid[cid])
        end
        simulatedTarget = rand(rng, targetDistribution)
        if assessment == :full
            simulatedCount_cid[end] = simulatedTarget
        end
        # Validated lengths are fixed, and generated counts are already integers.
        # In full mode both buffers retain the original reference-then-target order.
        refitted = model == :poisson_mle ?
            (rate=sum(simulatedCount_cid) / poissonExposure, dispersion=0.0) :
            fitReference(simulatedCount_cid, fitLength_cid, model, options)
        simulatedLogScores = logScores(simulatedTarget, refitted.rate * targetLength, refitted.dispersion)
        extreme = ntuple(tid -> extreme[tid] + (simulatedLogScores[tid] <= observedLogScores[tid]), 3)
    end
    return extreme
end

# @h1 Chromosome-specific calibration ========================

"""
    calibrateCNAChromosomes(df; models=(:nb2, :nb2_mle), nSim=1999,
                           seed=2026, q=0.05, fitOptions=(;), targets=nothing,
                           checkpoint=nothing, checkpointEvery=100,
                           progressEvery=20, mcCoverage=0.95, simulate=true,
                           assessment=:loo, background=:clone,
                           workers=Threads.nthreads(), batchSize=16) -> NamedTuple

Calibrate chromosome-specific enrichment, depletion and two-sided NB2 scores
with a target-specific parametric bootstrap. `:nb2` clips both rate and
dispersion estimating equations; `:nb2_mle` is joint MLE. Additional NB2
clipping modes and :poisson, :poisson_mle, :poisson_ols are supported.
Input counts and clone IDs
are retained, input is unchanged, and output row order is preserved.

By default, each clone has its own background (`background=:clone`).
With `background=:cell_line`, pool the clone×chromosome observations within
each cell line without aggregating counts or dropping repeated chromosomes
from different populations. Both scopes separate treatments when present.
Each observation retains its own assessment.
For each target, fit its background's OTHER observations to obtain generating rate
and dispersion. Independently draw reference and target counts at their
observed lengths, refit only the simulated reference, and score the simulated
target. Refit with the same method, clipping constants and numerical settings
as the observed reference. Only the target row is excluded, not observations
of the same chromosome in other populations. This is equivalent to generating
a complete background group and repeating the target's LOO assessment, without
computing unused fits.
No simulation holds the total CNA count fixed or uses the observed target to
fit its own null. Log scores are compared using inclusive ties.

With assessment=:full, score the observed target using its full-background fit,
and include the simulated target when refitting each replicate. Generating
parameters still exclude the observed target. This mode reproduces the
full-fit Poisson assessment; its checkpoints use a separate settings version.

Each calibrated p-value is `(1 + number of simulated scores <= observed) /
(B + 1)`. The two-sided score is its own statistic: do not double its calibrated
p-value again. These are approximate plug-in bootstrap comparisons, not exact
tests, and assume independent NB2 counts. They do not integrate uncertainty
in generating parameters or account for dependence/multiple testing.

Returns `(chromosomes, scores, settings)`: annotated input and a long table
with one row per target/model. DataFrame columns form a documented schema:
`*_enrichment_calibrated_p`, `*_depletion_calibrated_p`,
`*_two_sided_calibrated_p`, corresponding `*_mc_interval` tuples,
`*_calibration_nsim`, `*_calibration_status`, `*_calibration_min_p`, and
`*_calibrated_outlier` (two-sided p < q). Individual one-sided comparisons
remain available without choosing a biological direction or adjusting tests.
Raw tail scores and LOO predictions are recomputed with the requested settings.
`scores` additionally contains extreme-simulation counts and observed log
scores. Read Monte Carlo intervals when deciding whether more simulations
are needed; k=0 does not imply zero Monte Carlo uncertainty. Intervals estimate
the bootstrap exceedance probability, whereas calibrated p-values use +1.

`targets` optionally selects input row indices; default is every row. Unselected
targets have missing calibrated scores and status `:not_selected`. A positive
target with an all-zero reference has status `:unidentified_background` and
missing calibrated scores: simulating from rate zero cannot capture reference
uncertainty. An all-zero reference and zero target trivially have scores one,
status `:all_zero_reference`, and no simulations are needed.

The checkpoint validates the exact input, model order, seed, background scope,
fit revision and fitting settings. It saves partial extreme counts every
`checkpointEvery` replicates and at completed targets, with writes throttled to
once per five seconds.
Final completion and failures always flush progress, supporting resumption and increasing
`nSim`. Use the same selected targets on resume. Decreasing nSim is rejected
because individual simulated scores are not retained. Successful simulations
are never selectively discarded; numerical failures stop the run and save
progress. Seeds are fixed by model, input row and replicate, independent of
loop order, worker count or checkpoint boundaries. Independent replicates run in
deterministic contiguous batches of at most `batchSize`, using up to `workers`
Julia threads (capped by available threads). One worker uses the same kernel.
Only the coordinator commits complete successful batches, logs progress and saves;
an interrupted/failed batch is redone on resume, never selectively discarded.
Launched workers are drained before a coordinator exception escapes a batch,
including a one-shot task exception at a cooperative wait. Repeated forced
interruption of cleanup and process termination are not supported cancellation.
Checkpoint boundaries also bound batches, permitting regular progress checks.
Only task-owned count vectors and summary counters are retained, keeping memory
bounded. Worker/batch settings may change on resume. No diagnostic figures run.

Set `simulate=false` to load a completed checkpoint without drawing new counts
or writing the checkpoint. A selected subset of stored models can be loaded
without waiting for other models in that checkpoint. Missing/incomplete checkpoints are rejected before
fitting, so inspecting results cannot accidentally start a long calibration.
Checkpoints without the current `fitRevision` are rejected in both modes: old
calibration must not be combined with raw scores recomputed by changed fitting
algorithms. Use a new path to recalibrate; historical artifacts are not overwritten.
"""
function calibrateCNAChromosomes(df::AbstractDataFrame; models=calibrationModels,
                                 nSim=1999, seed=2026, q=0.05, fitOptions=(;),
                                 targets=nothing, checkpoint=nothing,
                                  checkpointEvery=100, progressEvery=20, mcCoverage=0.95,
                                  simulate::Bool=true, assessment::Symbol=:loo,
                                  background::Symbol=:clone,
                                  workers=Threads.nthreads(), batchSize=16)
    nSim isa Integer && 0 < nSim <= typemax(UInt32) || throw(ArgumentError("nSim must be a positive UInt32-sized integer"))
    seed isa Integer && 0 <= seed <= typemax(UInt32) || throw(ArgumentError("seed must be a nonnegative UInt32-sized integer"))
    isfinite(q) && 0 < q < 1 || throw(ArgumentError("q must be between zero and one"))
    isfinite(mcCoverage) && 0 < mcCoverage < 1 || throw(ArgumentError("mcCoverage must be between zero and one"))
    checkpointEvery isa Integer && checkpointEvery > 0 || throw(ArgumentError("checkpointEvery must be positive"))
    progressEvery isa Integer && progressEvery >= 0 || throw(ArgumentError("progressEvery must be nonnegative"))
    workers isa Integer && workers > 0 || throw(ArgumentError("workers must be positive"))
    batchSize isa Integer && batchSize > 0 || throw(ArgumentError("batchSize must be positive"))
    nWorkers = min(workers, Threads.nthreads())
    fitOptions isa NamedTuple && all(key -> key in keys(defaultFitOptions), keys(fitOptions)) ||
        throw(ArgumentError("fitOptions must contain only $(keys(defaultFitOptions))"))
    options = merge(defaultFitOptions, fitOptions)
    isfinite(options.c) && options.c > 0 && isfinite(options.dispersionC) && options.dispersionC > 0 ||
        throw(ArgumentError("clipped fitting requires positive finite c and dispersionC"))
    model_id = models isa Symbol ? [models] : collect(models)
    !isempty(model_id) && allunique(model_id) && all(model -> model in supportedCalibrationModels, model_id) ||
        throw(ArgumentError("models must select from $supportedCalibrationModels"))
    assessment in (:loo, :full) || throw(ArgumentError("assessment must be :loo or :full"))
    key_id = CNABackgrounds.backgroundKeys(background, df)
    cloneKey_id = CNABackgrounds.backgroundKeys(:clone, df)
    dfInput = select(df, cloneKey_id..., :chrom, :total, :chrom_size)
    nRows = nrow(dfInput)
    nRows > 0 || throw(ArgumentError("input must contain chromosomes"))
    nRows <= typemax(UInt32) || throw(ArgumentError("too many rows for deterministic seeds"))
    CNABackgrounds.RobustNB2.checkedData(dfInput.total, dfInput.chrom_size)
    selected_rid = falses(nRows)
    _target = targets === nothing ? collect(1:nRows) : collect(targets)
    all(rid -> rid isa Integer && !(rid isa Bool) && 1 <= rid <= nRows, _target) && allunique(_target) ||
        throw(ArgumentError("targets must contain distinct valid input row indices"))
    selected_rid[_target] .= true
    backgroundGroups = groupby(dfInput, key_id; sort=false)
    if background == :clone
        all(dfGroup -> nrow(dfGroup) >= 3 && allunique(dfGroup.chrom), backgroundGroups) ||
            throw(ArgumentError("each clone must contain at least three distinct chromosomes"))
    else
        allunique(select(dfInput, cloneKey_id..., :chrom)) ||
            throw(ArgumentError("each clone×chromosome identity must be unique"))
        all(dfGroup -> nrow(dfGroup) >= 3, backgroundGroups) ||
            throw(ArgumentError("each cell line must contain at least three observations"))
    end
    # Fixed input row coordinates also retain interleaved populations and lines.
    row_rid_Gid = [collect(parentindices(dfGroup)[1]) for dfGroup in backgroundGroups]
    settings = (version=1, fitRevision=fitRevision, models=Tuple(model_id), seed=seed,
                fitOptions=options, targets=Tuple(_target))
    assessment == :full && (settings = merge(settings, (; version=2, assessment=:full)))
    background == :cell_line && (settings = merge(settings, (; background=:cell_line)))
    state = emptyState(nRows, length(model_id))
    !simulate && (checkpoint === nothing || !isfile(checkpoint)) &&
        throw(ArgumentError("no completed calibration checkpoint at $(repr(checkpoint)); run calibration for this fit revision, background, and model first"))
    if checkpoint !== nothing && isfile(checkpoint)
        cached = deserialize(checkpoint)
        get(cached.settings, :fitRevision, nothing) == fitRevision ||
            throw(ArgumentError("checkpoint fitRevision is historical/incompatible; raw scores cannot safely be recomputed with the current fitting algorithms. Use a new checkpoint path to recalibrate; existing checkpoint was not changed"))
        compatibleSettings = simulate ? isequal(cached.settings, settings) :
            isequal(merge(cached.settings, (; models=Tuple(model_id))), settings) &&
            all(model -> model in cached.settings.models, model_id)
        compatibleSettings && isequal(cached.input, dfInput) ||
            throw(ArgumentError("checkpoint input/settings differ; use a new checkpoint path"))
        state = cached.state
        if !simulate
            _model = Int[findfirst(==(model), cached.settings.models) for model in model_id]
            state = (completed_rid_mid=state.completed_rid_mid[:, _model],
                     extreme_rid_mid_tid=state.extreme_rid_mid_tid[:, _model, :],
                     status_rid_mid=state.status_rid_mid[:, _model])
        end
        maximum(state.completed_rid_mid) <= nSim ||
            throw(ArgumentError("cannot decrease nSim below completed checkpoint replicates"))
    end
    if !simulate
        for mid in eachindex(model_id), rid in _target
            completed = state.completed_rid_mid[rid, mid] == nSim ||
                state.status_rid_mid[rid, mid] in (:all_zero_reference, :unidentified_background)
            completed || throw(ArgumentError("checkpoint is incomplete for $(model_id[mid]) row $rid; use simulate=true to continue"))
        end
    end
    lastCheckpoint = 0.0
    function saveCheckpoint(; force=false)
        (!simulate || checkpoint === nothing) && return
        !force && time() - lastCheckpoint < 5 && return
        mkpath(dirname(abspath(checkpoint)))
        temporaryPath = checkpoint * ".tmp"
        serialize(temporaryPath, (settings=settings, input=dfInput, state=state))
        mv(temporaryPath, checkpoint; force=true)
        lastCheckpoint = time()
    end
    chromosomes = DataFrame(df)
    scores = DataFrame()
    completedTargets = 0
    lastProgress = time()
    if progressEvery > 0
        @info "Calibration started/resumed" models=model_id targets=count(selected_rid) replicates_per_target=nSim completed_replicates=sum(state.completed_rid_mid)
        flush(stdout)
        flush(stderr)
    end
    for (mid, model) in enumerate(model_id)
        for field in (:enrichment_calibrated_p, :depletion_calibrated_p,
                      :two_sided_calibrated_p, :calibration_min_p)
            chromosomes[!, Symbol(model, "_", field)] = Vector{Union{Missing, Float64}}(missing, nRows)
        end
        for tail in tailNames
            chromosomes[!, Symbol(model, "_", tail, "_mc_interval")] =
                Vector{Union{Missing, Tuple{Float64, Float64}}}(missing, nRows)
        end
        chromosomes[!, Symbol(model, "_calibration_nsim")] = zeros(Int, nRows)
        chromosomes[!, Symbol(model, "_calibration_status")] = fill(:not_selected, nRows)
        chromosomes[!, Symbol(model, "_calibrated_outlier")] = Vector{Union{Missing, Bool}}(missing, nRows)
        # Refresh only fields that belong to the target-specific reference.
        for field in (:rate_loo, :expected, :variance, :enrichment_score,
                      :depletion_score, :two_sided_score, :count_difference)
            column = Symbol(model, "_", field)
            hasproperty(chromosomes, column) || (chromosomes[!, column] = fill(NaN, nRows))
        end
        for (field, initial_rid) in (
            (:dispersion_loo, Vector{Union{Missing, Float64}}(missing, nRows)),
            (:dispersion_status_loo, fill(:not_selected, nRows)),
            (:converged_loo, falses(nRows)), (:direction, fill(:not_selected, nRows)),
            (:CI, Vector{Union{Missing, Tuple{Int, Int}}}(missing, nRows)),
            (:within_interval, Vector{Union{Missing, Bool}}(missing, nRows)),
            (:outlier, Vector{Union{Missing, Bool}}(missing, nRows)),
        )
            column = Symbol(model, "_", field)
            hasproperty(chromosomes, column) || (chromosomes[!, column] = initial_rid)
        end
        for _groupRid in row_rid_Gid
            fullFit = nothing
            for rid in _groupRid
                selected_rid[rid] || continue
                _reference = filter(!=(rid), _groupRid)
                count_cid = dfInput.total[_reference]
                length_cid = dfInput.chrom_size[_reference]
                targetLength = dfInput.chrom_size[rid]
                observedLogScores = (NaN, NaN, NaN)
                try
                    observed = fitReference(count_cid, length_cid, model, options)
                    if assessment == :full && fullFit === nothing
                        fullFit = fitReference(dfInput.total[_groupRid], dfInput.chrom_size[_groupRid], model, options)
                    end
                    assessed = assessment == :full ? fullFit : observed
                    μ = assessed.rate * targetLength
                    observedLogScores = logScores(dfInput.total[rid], μ, assessed.dispersion)
                    chromosomes[rid, Symbol(model, "_rate_loo")] = observed.rate
                    chromosomes[rid, Symbol(model, "_dispersion_loo")] = observed.dispersion
                    chromosomes[rid, Symbol(model, "_dispersion_status_loo")] = observed.dispersion_status
                    chromosomes[rid, Symbol(model, "_converged_loo")] = true
                    chromosomes[rid, Symbol(model, "_expected")] = μ
                    chromosomes[rid, Symbol(model, "_variance")] = μ == 0 ? 0.0 : μ + assessed.dispersion * μ^2
                    chromosomes[rid, Symbol(model, "_count_difference")] = dfInput.total[rid] - μ
                    observedDistribution = CNABackgrounds.RobustNB2.nb2Distribution(μ, assessed.dispersion)
                    interval = (Int(quantile(observedDistribution, q / 2)), Int(quantile(observedDistribution, 1 - q / 2)))
                    chromosomes[rid, Symbol(model, "_CI")] = interval
                    chromosomes[rid, Symbol(model, "_within_interval")] = interval[1] <= dfInput.total[rid] <= interval[2]
                    chromosomes[rid, Symbol(model, "_outlier")] = exp(observedLogScores[3]) < q
                    chromosomes[rid, Symbol(model, "_direction")] = dfInput.total[rid] > μ ? :enriched :
                        dfInput.total[rid] < μ ? :depleted : :expected
                    for (tid, tail) in enumerate(tailNames)
                        chromosomes[rid, Symbol(model, "_", tail, "_score")] = exp(observedLogScores[tid])
                    end
                    if observed.rate == 0
                        state.status_rid_mid[rid, mid] = dfInput.total[rid] == 0 ?
                            :all_zero_reference : :unidentified_background
                    else
                        referenceDistribution_cid = [CNABackgrounds.RobustNB2.nb2Distribution(
                            observed.rate * x, observed.dispersion) for x in length_cid]
                        targetDistribution = CNABackgrounds.RobustNB2.nb2Distribution(observed.rate * targetLength, observed.dispersion)
                        fitLength_cid = Float64.(assessment == :full ? vcat(length_cid, targetLength) : length_cid)
                        poissonExposure = model == :poisson_mle ? sum(fitLength_cid) : 0.0
                        modelId = findfirst(==(model), supportedCalibrationModels)
                        runWorker = (firstSim, lastSim) -> bootstrapWorker(firstSim, lastSim,
                            referenceDistribution_cid, targetDistribution, fitLength_cid,
                            targetLength, model, options, assessment, observedLogScores,
                            seed, modelId, rid, poissonExposure)
                        while state.completed_rid_mid[rid, mid] < nSim
                            firstSim = state.completed_rid_mid[rid, mid] + 1
                            sid = min(nSim, firstSim + batchSize - 1,
                                (fld(firstSim - 1, checkpointEvery) + 1) * checkpointEvery)
                            extreme = replicateBatch(runWorker, firstSim, sid, nWorkers)
                            # No worker can access state, including during serialization.
                            # Defer Ctrl-C until counters and their prefix agree.
                            Base.disable_sigint() do
                                for tid in eachindex(tailNames)
                                    state.extreme_rid_mid_tid[rid, mid, tid] += extreme[tid]
                                end
                                state.completed_rid_mid[rid, mid] = sid
                                state.status_rid_mid[rid, mid] = :partial
                            end
                            sid % checkpointEvery == 0 && saveCheckpoint()
                            if progressEvery > 0 && time() - lastProgress >= 30
                                @info "Chromosome calibration" model row=rid chrom=dfInput.chrom[rid] simulation=sid total=nSim
                                flush(stdout)
                                flush(stderr)
                                lastProgress = time()
                            end
                        end
                        state.status_rid_mid[rid, mid] = :calibrated
                    end
                catch exception
                    saveCheckpoint(; force=true)
                    exception isa InterruptException && rethrow()
                    clone = join((dfInput[rid, key] for key in cloneKey_id), " ")
                    error("Calibration failed for $model, $clone, $(dfInput.chrom[rid]); checkpoint retained. Cause: $(sprint(showerror, exception))")
                end
                b = state.completed_rid_mid[rid, mid]
                status = state.status_rid_mid[rid, mid]
                p_tid = Union{Missing, Float64}[
                    status == :all_zero_reference ? 1.0 : status == :unidentified_background ? missing :
                        (1 + state.extreme_rid_mid_tid[rid, mid, tid]) / (b + 1)
                    for tid in eachindex(tailNames)
                ]
                interval_tid = [status == :all_zero_reference ? (1.0, 1.0) :
                    status == :unidentified_background ? missing :
                    monteCarloInterval(state.extreme_rid_mid_tid[rid, mid, tid], b, mcCoverage)
                    for tid in eachindex(tailNames)]
                for (tid, tail) in enumerate(tailNames)
                    chromosomes[rid, Symbol(model, "_", tail, "_calibrated_p")] = p_tid[tid]
                    chromosomes[rid, Symbol(model, "_", tail, "_mc_interval")] = interval_tid[tid]
                end
                chromosomes[rid, Symbol(model, "_calibration_nsim")] = b
                chromosomes[rid, Symbol(model, "_calibration_status")] = status
                chromosomes[rid, Symbol(model, "_calibration_min_p")] = b > 0 ? inv(b + 1) : missing
                chromosomes[rid, Symbol(model, "_calibrated_outlier")] = ismissing(p_tid[3]) ? missing : p_tid[3] < q
                row = dfInput[rid, :]
                push!(scores, (;
                    row_index=rid, model=model, (key => row[key] for key in cloneKey_id)...,
                    chrom=row.chrom, total=row.total,
                    expected=chromosomes[rid, Symbol(model, "_expected")],
                    rate_loo=chromosomes[rid, Symbol(model, "_rate_loo")],
                    dispersion_loo=chromosomes[rid, Symbol(model, "_dispersion_loo")],
                    enrichment_score=chromosomes[rid, Symbol(model, "_enrichment_score")],
                    depletion_score=chromosomes[rid, Symbol(model, "_depletion_score")],
                    two_sided_score=chromosomes[rid, Symbol(model, "_two_sided_score")],
                    enrichment_logscore=observedLogScores[1], depletion_logscore=observedLogScores[2],
                    two_sided_logscore=observedLogScores[3],
                    enrichment_calibrated_p=p_tid[1], depletion_calibrated_p=p_tid[2],
                    two_sided_calibrated_p=p_tid[3],
                    enrichment_mc_interval=interval_tid[1], depletion_mc_interval=interval_tid[2],
                    two_sided_mc_interval=interval_tid[3],
                    enrichment_extreme_count=state.extreme_rid_mid_tid[rid, mid, 1],
                    depletion_extreme_count=state.extreme_rid_mid_tid[rid, mid, 2],
                    two_sided_extreme_count=state.extreme_rid_mid_tid[rid, mid, 3],
                    calibration_nsim=b, calibration_status=status,
                    calibrated_outlier=ismissing(p_tid[3]) ? missing : p_tid[3] < q,
                ); cols=:union)
                saveCheckpoint()
                completedTargets += 1
                if progressEvery > 0 && completedTargets % progressEvery == 0
                    @info "Chromosome calibration" model completed_targets=completedTargets total_targets=count(selected_rid)*length(model_id)
                    flush(stdout)
                    flush(stderr)
                    lastProgress = time()
                end
            end
        end
    end
    saveCheckpoint(; force=true)
    return (chromosomes=chromosomes, scores=scores,
            settings=(; settings..., nSim=nSim, q=q, mcCoverage=mcCoverage))
end

"""
    applyCalibratedOutliers!(df, models=(:nb2, :nb2_mle); q=0.05)

Make calibrated TWO-SIDED p < q the analysis outlier decision. Recompute
`*_calibrated_outlier` and set `*_outlier` to the same decision; preserve the
raw-score decision separately as `*_raw_outlier`. Missing/unavailable decisions
remain missing. This is an unadjusted threshold, not a multiple-testing rule.
Both raw and calibrated scores remain intact, and changing q requires no new
simulation. DataFrame field names are the documented analysis schema.
"""
function applyCalibratedOutliers!(df::AbstractDataFrame, models=calibrationModels; q=0.05)
    isfinite(q) && 0 < q < 1 || throw(ArgumentError("q must be between zero and one"))
    model_id = models isa Symbol ? [models] : collect(models)
    for model in model_id
        rawColumn = Symbol(model, "_two_sided_score")
        calibratedColumn = Symbol(model, "_two_sided_calibrated_p")
        hasproperty(df, rawColumn) && hasproperty(df, calibratedColumn) ||
            throw(ArgumentError("load raw and calibrated $model scores before determining outliers"))
        for (column, scoreColumn) in ((Symbol(model, "_raw_outlier"), rawColumn),
                                      (Symbol(model, "_calibrated_outlier"), calibratedColumn))
            score_rid = df[!, scoreColumn]
            all(p -> ismissing(p) || isnan(p) || (isfinite(p) && 0 <= p <= 1), score_rid) ||
                throw(ArgumentError("$scoreColumn must contain probabilities or missing values"))
            df[!, column] = Union{Missing, Bool}[
                ismissing(p) || isnan(p) ? missing : p < q for p in score_rid
            ]
        end
        df[!, Symbol(model, "_outlier")] = copy(df[!, Symbol(model, "_calibrated_outlier")])
    end
    return df
end

end # module
