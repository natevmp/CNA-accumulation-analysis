# Archived side-by-side diagnostics; active plots are in user-facing/CNA-chrSize_correlation.jl.
# Included only when runDiagnostics=true; the active fits are clipped NB2 and MLE.
using CairoMakie
using Distributions
using Random
include(joinpath(@__DIR__, "..", "src", "cnaSimulation.jl"))
include(joinpath(@__DIR__, "cnaSimulationPlots.jl"))

# Refresh decisions at the current threshold without rerunning simulations.
CNACalibration.applyCalibratedOutliers!(dfCNA, fitModel_id; q=fitQ)

## @h2 Clipping diagnostics --------------------------------

# Final-fit clipping counts/fractions per clone, with the expected fraction
# under each fitted model. Clipping can also affect ordinary model draws.
# The same summaries are repeated in dfCNA; *_clip_*_loo counts only the
# reference chromosomes of each held-out fit, excluding its target.
sort(
    select(dfClones, :cell_line, :cell_population, :nb2_n_chromosomes,
           :nb2_rate_clip_count, :nb2_rate_clip_fraction,
           :nb2_rate_clip_expected_fraction,
           :nb2_dispersion_clip_count, :nb2_dispersion_clip_fraction,
           :nb2_dispersion_clip_expected_fraction),
    :nb2_dispersion_clip_fraction; rev=true,
)

# Inspect which chromosomes have capped contributions to NB2 dispersion.
subset(dfCNA, :nb2_dispersion_clipped)[!,
    [:display_name, :chrom, :total, :nb2_residual,
     :nb2_rate_clipped, :nb2_dispersion_clipped]]

## @h1 Plots ===============================================
# ==========================================================

## @h2 Poisson and NB2 rate fits ----------------------------

# The line and prediction band use the full-clone background fit. Red points
# use calibrated two-sided p-values from the leave-one-out analysis.
function plotCNABackgroundFits(df::AbstractDataFrame, model::Symbol; q=0.05)
    model in CNABackgrounds.backgroundModels || throw(ArgumentError("unknown background configuration: $model"))
    hasproperty(df, Symbol(model, "_rate")) || throw(ArgumentError("$model has not been fitted in this DataFrame"))
    model == :poisson || hasproperty(df, Symbol(model, "_dispersion")) || throw(ArgumentError("$model full-fit dispersion is missing from this DataFrame"))
    hasproperty(df, Symbol(model, "_two_sided_calibrated_p")) || throw(ArgumentError("$model calibrated p-values are missing from this DataFrame"))
    nCols = 5
    figures = Dict{Symbol, Figure}()
    modelName = CNABackgrounds.backgroundModelLabel(model)

    for dfCancer in groupby(df, :cancer; sort=true)
        cancerType = dfCancer.cancer[1]
        cloneGroups = groupby(dfCancer, [:cell_line, :cell_population]; sort=true)
        nRows = cld(length(cloneGroups), nCols)
        fig = Figure(size=(310 * nCols, 260 * nRows + 100), fontsize=13)
        Label(fig[0, 1:nCols], "$(cancerType): $(modelName)", fontsize=20)

        for (cid, dfClone) in enumerate(cloneGroups)
            row = cld(cid, nCols)
            col = mod1(cid, nCols)
            ax = Axis(
                fig[row, col],
                title="$(dfClone.cell_line[1]) $(dfClone.cell_population[1])",
                xlabel="Chromosome size (bp)",
                ylabel="Number of CNAs",
                xticks=([0, 1e8, 2e8], ["0", "1e8", "2e8"]),
            )
            rate = dfClone[1, Symbol(model, "_rate")]
            dispersion = model == :poisson ? 0.0 : dfClone[1, Symbol(model, "_dispersion")]
            xMax = maximum(dfClone.chrom_size)
            _x = collect(range(0.0, Float64(xMax); length=101))
            nCNA_x = rate .* _x
            interval_x = [
                let distribution = CNABackgrounds.RobustNB2.nb2Distribution(μ, dispersion)
                    (quantile(distribution, q / 2), quantile(distribution, 1 - q / 2))
                end
                for μ in nCNA_x
            ]
            band!(ax, _x, first.(interval_x), last.(interval_x), color=(:dodgerblue, 0.15))
            scatter!(ax, dfClone.chrom_size, dfClone.total, color=:black, markersize=7)
            outlier_cid = coalesce.(dfClone[!, Symbol(model, "_two_sided_calibrated_p")] .< q, false)
            scatter!(ax, dfClone.chrom_size[outlier_cid], dfClone.total[outlier_cid], color=:red, markersize=7)
            lines!(ax, _x, nCNA_x, color=:dodgerblue, linewidth=2)
            xlims!(ax, 0, 1.05 * xMax)
            ylims!(ax, 0, max(1.0, 1.1 * max(maximum(dfClone.total), maximum(last.(interval_x)), maximum(nCNA_x))))
        end

        Legend(
            fig[nRows + 1, 1:nCols],
            [MarkerElement(color=:black, marker=:circle, markersize=7),
             MarkerElement(color=:red, marker=:circle, markersize=7),
             LineElement(color=:dodgerblue, linewidth=2),
             PolyElement(color=(:dodgerblue, 0.15))],
            ["Observed CNAs", "Calibrated two-sided p < $(q)", "Full-clone fitted mean",
             "$(round(Int, 100 * (1 - q)))% full-clone prediction interval"],
            orientation=:horizontal,
            tellwidth=false,
        )
        figures[cancerType] = fig
    end
    return figures
end

figBackgroundFits = Dict(model => plotCNABackgroundFits(dfCNA, model; q=fitQ) for model in fitModel_id)
figNB2Fits = figBackgroundFits[:nb2]
for model in fitModel_id
    figures = figBackgroundFits[model]
    fitFigDir = joinpath(analysisFigDir, "$(model)RateFits")
    mkpath(fitFigDir)
    for (cancerType, fig) in sort(collect(figures); by=first)
        save(joinpath(fitFigDir, "$(model)RateFits_$(cancerType).pdf"), fig)
        save(joinpath(fitFigDir, "$(model)RateFits_$(cancerType).png"), fig)
        display(fig)
    end
end

## @h2 Outlier counts per chromosome -----------------------

# Count flagged clone/chromosome rows across all cancer types. Configuration
# columns and `any_nb2` are a documented summary schema; the union counts each
# row once even when several fits flag it. Include chromosomes with zero flags.
chromLabel_cid = vcat(string.(1:22), ["X"])
_chrom = Symbol.("chr" .* chromLabel_cid)
dfNB2OutlierCounts = DataFrame(chrom=_chrom)
anyOutlier_rid = falses(nrow(dfCNA))
for model in nb2Model_id
    outlier_rid = coalesce.(dfCNA[!, Symbol(model, "_calibrated_outlier")], false)
    anyOutlier_rid .|= outlier_rid
    dfNB2OutlierCounts[!, model] = [
        count(rid -> dfCNA.chrom[rid] == chrom && outlier_rid[rid], eachindex(outlier_rid))
        for chrom in _chrom
    ]
end
dfNB2OutlierCounts[!, :any_nb2] = [
    count(rid -> dfCNA.chrom[rid] == chrom && anyOutlier_rid[rid], eachindex(anyOutlier_rid))
    for chrom in _chrom
]

outlierModel_id = vcat(nb2Model_id, [:any_nb2])
maxOutlierCount = maximum(dfNB2OutlierCounts.any_nb2)
figNB2OutlierCounts = Figure(size=(1500, 300 * cld(length(outlierModel_id), 2) + 60), fontsize=13)
Label(figNB2OutlierCounts[0, 1:2], "Calibrated outlier counts per chromosome across all clones", fontsize=20)
for (mid, model) in enumerate(outlierModel_id)
    ax = Axis(
        figNB2OutlierCounts[cld(mid, 2), mod1(mid, 2)],
        title=model == :any_nb2 ? "Any NB2 fit (each clone/chromosome counted once)" :
            CNABackgrounds.backgroundModelLabel(model),
        xlabel="Chromosome",
        ylabel="Number of outlier clone/chromosome observations",
        xticks=(1:length(_chrom), chromLabel_cid),
        yticks=0:max(1, cld(maxOutlierCount, 5)):maxOutlierCount,
    )
    barplot!(ax, 1:length(_chrom), dfNB2OutlierCounts[!, model], color=:dodgerblue)
    xlims!(ax, 0.5, length(_chrom) + 0.5)
    ylims!(ax, 0, max(1.0, 1.1 * maxOutlierCount))
end
outlierFigDir = analysisFigDir
mkpath(outlierFigDir)
save(joinpath(outlierFigDir, "NB2OutliersPerChromosome.pdf"), figNB2OutlierCounts)
save(joinpath(outlierFigDir, "NB2OutliersPerChromosome.png"), figNB2OutlierCounts)
display(figNB2OutlierCounts)

## @h2 Outlier counts ordered by chromosome length ---------

# Reorder the same counts by hg38 length, preserving their chromosome identity.
# Tick labels give the chromosome and its length in Mb; X follows its length.
dfNB2OutlierCountsByLength = copy(dfNB2OutlierCounts)
dfNB2OutlierCountsByLength[!, :chrom_size] = [chromSizeLookup[chrom] for chrom in dfNB2OutlierCountsByLength.chrom]
sort!(dfNB2OutlierCountsByLength, :chrom_size)
# Direction comes from each configuration's leave-one-out prediction. The
# combined panel counts a row once per direction; disagreements between fits
# can therefore place the same row in both combined bars.
anyEnriched_rid = falses(nrow(dfCNA))
anyDepleted_rid = falses(nrow(dfCNA))
for model in nb2Model_id
    outlier_rid = coalesce.(dfCNA[!, Symbol(model, "_calibrated_outlier")], false)
    direction_rid = dfCNA[!, Symbol(model, "_direction")]
    enriched_rid = outlier_rid .& (direction_rid .== :enriched)
    depleted_rid = outlier_rid .& (direction_rid .== :depleted)
    anyEnriched_rid .|= enriched_rid
    anyDepleted_rid .|= depleted_rid
    for (direction, flag_rid) in ((:enriched, enriched_rid), (:depleted, depleted_rid))
        dfNB2OutlierCountsByLength[!, Symbol(model, "_", direction)] = [
            count(rid -> dfCNA.chrom[rid] == chrom && flag_rid[rid], eachindex(flag_rid))
            for chrom in dfNB2OutlierCountsByLength.chrom
        ]
    end
end
for (direction, flag_rid) in ((:enriched, anyEnriched_rid), (:depleted, anyDepleted_rid))
    dfNB2OutlierCountsByLength[!, Symbol("any_nb2_", direction)] = [
        count(rid -> dfCNA.chrom[rid] == chrom && flag_rid[rid], eachindex(flag_rid))
        for chrom in dfNB2OutlierCountsByLength.chrom
    ]
end
chromLengthLabel_cid = [
    "$(replace(String(chrom), "chr" => ""))\n$(round(size / 1e6; digits=1))"
    for (chrom, size) in zip(dfNB2OutlierCountsByLength.chrom, dfNB2OutlierCountsByLength.chrom_size)
]
figNB2OutlierCountsByLength = Figure(size=(1500, 300 * cld(length(outlierModel_id), 2) + 110), fontsize=13)
Label(figNB2OutlierCountsByLength[0, 1:2], "Calibrated outlier counts ordered by chromosome length across all clones", fontsize=20)
for (mid, model) in enumerate(outlierModel_id)
    ax = Axis(
        figNB2OutlierCountsByLength[cld(mid, 2), mod1(mid, 2)],
        title=model == :any_nb2 ? "Any NB2 fit (each clone/chromosome counted once per direction)" :
            CNABackgrounds.backgroundModelLabel(model),
        xlabel="Chromosome (length in Mb), shortest → longest",
        ylabel="Outlier count",
        xticks=(1:nrow(dfNB2OutlierCountsByLength), chromLengthLabel_cid),
        xticklabelsize=9,
        yticks=0:max(1, cld(maxOutlierCount, 5)):maxOutlierCount,
    )
    chrBin_cid = collect(1:nrow(dfNB2OutlierCountsByLength))
    barplot!(ax, chrBin_cid .- 0.2, dfNB2OutlierCountsByLength[!, Symbol(model, "_enriched")],
             width=0.38, color=:darkorange)
    barplot!(ax, chrBin_cid .+ 0.2, dfNB2OutlierCountsByLength[!, Symbol(model, "_depleted")],
             width=0.38, color=:steelblue)
    xlims!(ax, 0.5, nrow(dfNB2OutlierCountsByLength) + 0.5)
    ylims!(ax, 0, max(1.0, 1.1 * maxOutlierCount))
end
Legend(
    figNB2OutlierCountsByLength[cld(length(outlierModel_id), 2) + 1, 1:2],
    [PolyElement(color=:darkorange), PolyElement(color=:steelblue)],
    ["Enrichment (more CNAs than predicted)", "Depletion (fewer CNAs than predicted)"],
    orientation=:horizontal, tellwidth=false,
)
save(joinpath(outlierFigDir, "NB2OutliersPerChromosomeByLength.pdf"), figNB2OutlierCountsByLength)
save(joinpath(outlierFigDir, "NB2OutliersPerChromosomeByLength.png"), figNB2OutlierCountsByLength)
display(figNB2OutlierCountsByLength)

## @h2 Leave-one-out residuals across length ---------------

# Pearson residuals standardize count deviations by the predicted SD. Quantile
# residuals use the complete predicted count distribution (Dunn & Smyth, 1996).
# Compare their centre and spread across length; neither is a calibrated test
# after estimating parameters. The same seeded random draws serve every fit.
# New *_pearson_residual_loo and *_quantile_residual_loo columns are a documented
# dfCNA schema. Impossible observations have infinite residuals and are counted
# in panel titles but excluded from scatter coordinates.
residualUniform_rid = rand(MersenneTwister(2026), nrow(dfCNA))
chrLengthMb_rid = dfCNA.chrom_size ./ 1e6
figNB2ResidualsByLength = Figure(size=(1500, 300 * length(nb2Model_id) + 110), fontsize=13)
Label(figNB2ResidualsByLength[0, 1:2], "Leave-one-out residuals across chromosome length", fontsize=20)
for (mid, model) in enumerate(nb2Model_id)
    μ_rid = dfCNA[!, Symbol(model, "_expected")]
    variance_rid = dfCNA[!, Symbol(model, "_variance")]
    pearsonResidual_rid = [
        variance > 0 ? (count - μ) / sqrt(variance) : count == μ ? 0.0 : sign(count - μ) * Inf
        for (count, μ, variance) in zip(dfCNA.total, μ_rid, variance_rid)
    ]
    quantileResidual_rid = CNASimulation.looQuantileResiduals(dfCNA, model, residualUniform_rid)
    dfCNA[!, Symbol(model, "_pearson_residual_loo")] = pearsonResidual_rid
    dfCNA[!, Symbol(model, "_quantile_residual_loo")] = quantileResidual_rid
    outlier_rid = coalesce.(dfCNA[!, Symbol(model, "_calibrated_outlier")], false)
    direction_rid = dfCNA[!, Symbol(model, "_direction")]
    for (col, residual_rid, label) in ((1, pearsonResidual_rid, "Standardized count residual"),
                                      (2, quantileResidual_rid, "Randomized quantile residual"))
        finite_rid = isfinite.(residual_rid)
        omittedCount = count(!, finite_rid)
        modelName = CNABackgrounds.backgroundModelLabel(model)
        ax = Axis(
            figNB2ResidualsByLength[mid, col],
            title=modelName * (omittedCount == 0 ? "" : " ($omittedCount nonfinite residuals omitted)"),
            xlabel="Chromosome length (Mb)", ylabel=label,
        )
        hlines!(ax, [0.0], color=:black, linestyle=:dash, linewidth=1)
        ordinary_rid = finite_rid .& .!outlier_rid
        scatter!(ax, chrLengthMb_rid[ordinary_rid], residual_rid[ordinary_rid],
                 color=(:gray, 0.35), markersize=4)
        for (direction, color) in ((:enriched, :darkorange), (:depleted, :steelblue))
            flagged_rid = finite_rid .& outlier_rid .& (direction_rid .== direction)
            scatter!(ax, chrLengthMb_rid[flagged_rid], residual_rid[flagged_rid], color=color, markersize=5)
        end
        xlims!(ax, 0, 1.05 * maximum(chrLengthMb_rid))
    end
end
Legend(
    figNB2ResidualsByLength[length(nb2Model_id) + 1, 1:2],
    [MarkerElement(color=:gray, marker=:circle), MarkerElement(color=:darkorange, marker=:circle),
     MarkerElement(color=:steelblue, marker=:circle)],
    ["Unflagged observations", "Calibrated enrichment outliers", "Calibrated depletion outliers"],
    orientation=:horizontal, tellwidth=false,
)
save(joinpath(outlierFigDir, "NB2ResidualsByChromosomeLength.pdf"), figNB2ResidualsByLength)
save(joinpath(outlierFigDir, "NB2ResidualsByChromosomeLength.png"), figNB2ResidualsByLength)
display(figNB2ResidualsByLength)

## @h2 Simulation: Evaluate NB2 background adequacy --------

# Enable separately when aggregate diagnostics are needed.
runAggregateSimulation = false
if runAggregateSimulation
    # Each configuration generates from its own full-clone background, then refits
    # that configuration and every LOO background on each simulated dataset.
    # Counts are independent under this null; totals are not held fixed. Compare
    # observed residual/flag patterns with those the entire fitting pipeline creates.
    # Start with robust NB2 and joint MLE; select any of the five NB2 configurations.
    # Checkpoints resume identical runs and support increasing simulationCount.
    simulationCount = 199
    simulationModel_id = [:nb2, :nb2_mle]
    simulationDir = joinpath(outlierFigDir, "NB2Simulation")
    mkpath(simulationDir)
    @time nb2Simulation = CNASimulation.simulateCNABackgrounds(
        dfCNA; models=simulationModel_id, nSim=simulationCount, q=fitQ,
        seed=2026, fitOptions=backgroundFitOptions,
        checkpoint=joinpath(simulationDir, "checkpoint.bin"),
    )
    dfNB2Simulation = nb2Simulation.comparison
    dfNB2SimulationReplicates = nb2Simulation.replicates
    # Global slope is in residual units per 100 Mb; length groups are short (<100
    # Mb), medium (100–175 Mb), long (≥175 Mb). Comparisons include nonfinite counts.
    # bootstrap_p is an approximate aggregate goodness-of-fit comparison, with no
    # multiple-testing correction; it does not update individual outlier flags.
    subset(dfNB2Simulation, :scope => ByRow(==(:all)))
    subset(dfNB2Simulation, :scope => ByRow(==(:length_bin)))
    CSV.write(joinpath(simulationDir, "NB2SimulationComparison.csv"), dfNB2Simulation)
    CSV.write(joinpath(simulationDir, "NB2SimulationReplicates.csv"), dfNB2SimulationReplicates)
    CSV.write(joinpath(simulationDir, "NB2SimulationObserved.csv"), nb2Simulation.observed)
    figNB2Simulation = plotCNASimulation(nb2Simulation)
    save(joinpath(simulationDir, "NB2SimulationDiagnostics.pdf"), figNB2Simulation)
    save(joinpath(simulationDir, "NB2SimulationDiagnostics.png"), figNB2Simulation)
    display(figNB2Simulation)

end

## @h2 Legacy OLS Poisson intervals ------------------------

runLegacyPlots = false
if runLegacyPlots
    # Assign each chromosome the origin-constrained fitted slope of its clone.
    leftjoin!(
        dfCNA,
        select(dfClones, [:cell_line, :cell_population, :r0]),
        on = [:cell_line, :cell_population],
    )
    # Central (1 - q) Poisson intervals for the chromosome-specific rate r0 * x.
    # A negative fitted rate does not define a Poisson distribution, so those rows
    # receive missing values.
    q = 0.01
    dfCNA[!, :ols_poisson_mean] = dfCNA.r0 .* dfCNA.chrom_size
    dfCNA[!, :ols_poisson_CI] = Union{Missing, Tuple{Int, Int}}[
        rate < 0 ? missing : (
            Int(quantile(Poisson(rate), q / 2)),
            Int(quantile(Poisson(rate), 1 - q / 2)),
        )
        for rate in dfCNA.ols_poisson_mean
    ]
    dfCNA[!, :ols_poisson_outlier] = Union{Missing, Bool}[
        ismissing(interval) ? missing :  total<interval[1] || total>interval[2]
        for (interval, total) in zip(dfCNA.ols_poisson_CI, dfCNA.total)
    ]

    subset(
        dfCNA,
        :ols_poisson_outlier;
        skipmissing=true,
    )[!, [:display_name, :chrom, :total, :ols_poisson_CI]]

    subset(
        dfCNA,
        :display_name => x->x.== "PDAC PDAC021T B5"
    )[!, [:display_name, :chrom, :total, :ols_poisson_CI]]


    rDiff_cid = (dfClones.r - dfClones.r0) ./ dfClones.r
    sort(rDiff_cid, rev=true)
    hist(filter(isfinite, rDiff_cid))

    sort(dfClones.r)


    dfCloneThresh = subset(
        dfClones,
        :CNA_total => x->x.>30
    )

    rDiff_cid = (dfCloneThresh.r - dfCloneThresh.r0) ./ dfCloneThresh.r
    sort(rDiff_cid, rev=true)
    hist(filter(isfinite, rDiff_cid))
end
