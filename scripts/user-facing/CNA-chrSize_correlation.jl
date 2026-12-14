## @h1 Load dependencies ====================================

# Run the ## cells you need in the IDE, or run the whole script to produce all outputs.
# Refresh the fit/calibration modules when rerunning this file in an IDE REPL.
include(joinpath(@__DIR__, "..", "..", "src", "cnaBackgrounds.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "cnaCalibration.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "cnaAnalysis.jl"))
using .CNAAnalysis
using CairoMakie
using DataFrames
using Distributions: quantile
using HypothesisTests: CorrelationTest, pvalue

## @h1 Select analysis =======================================

cnaDataset = :ancestral               # :unique, :subclonal, :ancestral
cnaModel = :poisson                    # :poisson, :nb2
cnaBackground = :clone                # :clone or :cell_line (pool populations within each cell line)
# cnaFitting = :rate_dispersion_clipped
cnaFitting = :joint_mle
# cnaFitting = :rate_clipped
# NB2: :rate_clipped, :rate_dispersion_clipped, :dispersion_clipped,
#      :unclipped, :joint_mle
# Poisson: :ols (legacy slope), :rate_clipped, :unclipped, :joint_mle

bootstrapPvalues = true            # Select calibrated results; use false for raw outliers.
fitQ = 0.05                       # Tail cutoff and full-fit prediction-band coverage.
calibrationCount = 1999
calibrationSeed = 2026
backgroundFitOptions = (; c=1.345, dispersionC=2.5)

## @h1 Reuse saved analyses before fitting ===================

savedResultPath(settings) = joinpath(CNAAnalysis.projectRoot, "Data", "Results",
    String(settings.dataset), CNAAnalysis.resultName(settings) * ".jld2")

function loadOrAnalyse(dataset, model, fitting)
    selection = (; dataset, model, fitting, background=cnaBackground, bootstrapped=bootstrapPvalues,
        q=fitQ, nSim=bootstrapPvalues ? calibrationCount : 0, seed=calibrationSeed,
        fitOptions=merge(CNACalibration.defaultFitOptions, backgroundFitOptions))
    for fitRevision in (CNACalibration.fitRevision, nothing)
        wanted = (; selection..., fitRevision)
        path = savedResultPath(wanted)
        isfile(path) || continue
        result = CNAAnalysis.loadCNAResults(path)
        # Historical results predate pooled backgrounds and revision tags.
        settings = (; background=:clone, fitRevision=nothing, result.settings...)
        all(key -> get(settings, key, nothing) == wanted[key], keys(wanted)) || continue
        @info "Loaded saved CNA analysis" path
        return (; result..., settings), path
    end
    return CNAAnalysis.analyseCNA(; selection...), nothing
end

fitRevisionLabel(settings) = isnothing(settings.fitRevision) ? "historical" : "fit_v$(settings.fitRevision)"

## @h1 Load or fit the selected model ========================

@time (cnaResults, loadedResultsPath) = loadOrAnalyse(cnaDataset, cnaModel, cnaFitting)
# Filenames omit some options (e.g. the seed). Preserve a nonmatching result and its figures.
resultPathConflict = isnothing(loadedResultsPath) && isfile(savedResultPath(cnaResults.settings))
if resultPathConflict
    @warn "Saved settings differ: displaying diagnostics without replacing the saved result or its figures." path=savedResultPath(cnaResults.settings)
end
dfCNA = cnaResults.chromosomes
dfClones = cnaResults.clones
dfOutliers = subset(dfCNA, :outlier; skipmissing=true)

# NB2 leaves out one observation; uncalibrated Poisson flags counts outside full-fit
# intervals, exactly as in the former legacy section. Raw decisions remain
# available as :raw_outlier when calibrated p-values are selected.
select(dfOutliers, :display_name, :chrom, :total, :expected, :CI, :pvalue)

## @h1 Save analysis results =================================

# Only write a newly fitted result with an available filename.
resultsPath = if isnothing(loadedResultsPath) && !resultPathConflict
    CNAAnalysis.saveCNAResults(cnaResults)
else
    loadedResultsPath
end

## @h1 Shared plot helpers ===================================

function plotCNACounts!(ax, dfGroup, q)
    # Use the stored full-background fit, even if displaying only one population of a pooled fit.
    rate, dispersion = first(dfGroup.rate), first(dfGroup.dispersion)
    xMax = maximum(dfGroup.chrom_size)
    _x = range(0.0, Float64(xMax); length=101)
    mean_x = rate .* _x
    interval_x = map(mean_x) do μ
        distribution = CNABackgrounds.RobustNB2.nb2Distribution(μ, dispersion)
        (quantile(distribution, q / 2), quantile(distribution, 1 - q / 2))
    end
    band!(ax, _x, first.(interval_x), last.(interval_x); color=(:dodgerblue, 0.15),
          label="$(round(Int, 100 * (1 - q)))% prediction interval")
    scatter!(ax, dfGroup.chrom_size, dfGroup.total; color=:black, markersize=7, label="Observed CNAs")
    flag_rid = coalesce.(dfGroup.outlier, false)
    scatter!(ax, dfGroup.chrom_size[flag_rid], dfGroup.total[flag_rid];
             color=:red, markersize=7, label="Flagged outliers")
    lines!(ax, _x, mean_x; color=:dodgerblue, linewidth=2, label="Fitted mean")
    xlims!(ax, 0, 1.05 * xMax)
    ylims!(ax, 0, max(1.0, 1.1 * max(maximum(dfGroup.total), maximum(last.(interval_x)))))
end

function chromosomeOutlierCounts(df)
    # Keep the established chromosome ordering, including bins with no outliers.
    _chrom = Symbol.("chr" .* vcat(string.(1:22), ["X"]))
    sizeLookup = Dict(df.chrom .=> df.chrom_size)
    _chrom = filter(chrom -> haskey(sizeLookup, chrom), _chrom)
    flag_rid = coalesce.(df.outlier, false)
    dfCounts = DataFrame(chrom=_chrom, chrom_size=[sizeLookup[chrom] for chrom in _chrom])
    for (column, selected_rid) in (
        (:outlier_count, flag_rid),
        (:enriched, flag_rid .& (df.direction .== :enriched)),
        (:depleted, flag_rid .& (df.direction .== :depleted)),
    )
        dfCounts[!, column] = [count(rid -> df.chrom[rid] == chrom && selected_rid[rid], 1:nrow(df))
                               for chrom in _chrom]
    end
    return dfCounts
end

function chromosomeLengthLabels(dfCounts; wholeMb=false)
    return ["$(chop(String(chrom); head=3, tail=0))\n$(wholeMb ? round(Int, size / 1e6) : round(size / 1e6; digits=1))"
            for (chrom, size) in zip(dfCounts.chrom, dfCounts.chrom_size)]
end

function plotCNAOutlierDirections!(ax, dfCounts)
    _cid = 1:nrow(dfCounts)
    barplot!(ax, _cid .- 0.2, dfCounts.enriched, width=0.38, color=:darkorange)
    barplot!(ax, _cid .+ 0.2, dfCounts.depleted, width=0.38, color=:steelblue)
end

function cnaOutlierDirectionLegend(position)
    return Legend(position, [PolyElement(color=:darkorange), PolyElement(color=:steelblue)],
                  ["Enrichment", "Depletion"], orientation=:horizontal, tellwidth=false)
end

## @h1 Plot diagnostics for the selected analysis ============

# Run after loading or fitting the selected model and loading the shared plot helpers.
analysisFigDir = joinpath(CNAAnalysis.projectRoot, "Figures",
                          String(cnaResults.settings.dataset),
                          isnothing(cnaResults.settings.fitRevision) ? "historical" : "",
                          CNAAnalysis.resultName(cnaResults.settings))
figCNA = let
    settings = cnaResults.settings
    backgroundLabel = settings.background == :clone ? "Per clone" : "Pooled by cell line"
    selectionLabel = "$(uppercase(String(settings.model))) / $(replace(String(settings.fitting), "_" => " "))" *
        " / $backgroundLabel" * (settings.bootstrapped ? " / calibrated" : " / uncalibrated") *
        " / $(fitRevisionLabel(settings))"
    figures = Dict{String, Figure}()

    # @h2 Background rate fits and prediction bands -------
    groupColumns = CNABackgrounds.backgroundKeys(settings.background)
    fitLabel = settings.background == :clone ? "Full-clone" : "Pooled cell-line"
    nCols = 5
    for dfCancer in groupby(dfCNA, :cancer; sort=true)
        cancerType = dfCancer.cancer[1]
        backgroundGroups = groupby(dfCancer, groupColumns; sort=true)
        nRows = cld(length(backgroundGroups), nCols)
        fig = Figure(size=(310 * nCols, 260 * nRows + 100), fontsize=13)
        Label(fig[0, 1:nCols], "$cancerType: $selectionLabel", fontsize=20)
        for (cid, dfGroup) in enumerate(backgroundGroups)
            ax = Axis(fig[cld(cid, nCols), mod1(cid, nCols)],
                title=join((first(dfGroup[!, column]) for column in groupColumns), " "),
                xlabel="Chromosome size (bp)", ylabel="Number of CNAs",
                xticks=([0, 1e8, 2e8], ["0", "1e8", "2e8"]))
            plotCNACounts!(ax, dfGroup, settings.q)
        end
        decisionLabel = settings.bootstrapped ? "Calibrated two-sided p < $(settings.q)" :
            settings.model == :poisson ? "Outside full-fit prediction interval" : "Raw two-sided score < $(settings.q)"
        Legend(fig[nRows + 1, 1:nCols],
            [MarkerElement(color=:black, marker=:circle), MarkerElement(color=:red, marker=:circle),
             LineElement(color=:dodgerblue, linewidth=2), PolyElement(color=(:dodgerblue, 0.15))],
            ["Observed CNAs", decisionLabel, "$fitLabel fitted mean",
             "$(round(Int, 100 * (1 - settings.q)))% prediction interval ($fitLabel)"],
            orientation=:horizontal, tellwidth=false)
        figures["RateFits_$cancerType"] = fig
    end

    # @h2 Outlier counts by chromosome and length ---------
    dfCounts = chromosomeOutlierCounts(dfCNA)
    for byLength in (false, true)
        byLength && sort!(dfCounts, :chrom_size)
        label_cid = byLength ? chromosomeLengthLabels(dfCounts) :
            [chop(String(chrom); head=3, tail=0) for chrom in dfCounts.chrom]
        fig = Figure(size=(1500, 480), fontsize=13)
        ax = Axis(fig[1, 1], title=selectionLabel,
            xlabel=byLength ? "Chromosome (length in Mb), shortest → longest" : "Chromosome",
            ylabel="Outlier clone/chromosome observations", xticks=(1:nrow(dfCounts), label_cid))
        if byLength
            plotCNAOutlierDirections!(ax, dfCounts)
            cnaOutlierDirectionLegend(fig[2, 1])
        else
            barplot!(ax, 1:nrow(dfCounts), dfCounts.outlier_count, color=:dodgerblue)
        end
        xlims!(ax, 0.5, nrow(dfCounts) + 0.5)
        ylims!(ax, 0, max(1.0, 1.1 * maximum(dfCounts.outlier_count)))
        name = byLength ? "OutliersPerChromosomeByLength" : "OutliersPerChromosome"
        figures[name] = fig
    end

    # @h2 Standardized residuals by chromosome length -----
    residual_rid = [variance > 0 ? (n - μ) / sqrt(variance) : n == μ ? 0.0 : Inf
                    for (n, μ, variance) in zip(dfCNA.total, dfCNA.expected, dfCNA.variance)]
    flag_rid = coalesce.(dfCNA.outlier, false)
    finite_rid = isfinite.(residual_rid)
    lengthMb_rid = dfCNA.chrom_size ./ 1e6
    fig = Figure(size=(1000, 450), fontsize=13)
    ax = Axis(fig[1, 1], title=selectionLabel,
              xlabel="Chromosome length (Mb)", ylabel="Standardized count residual")
    hlines!(ax, [0.0], color=:black, linestyle=:dash)
    ordinary_rid = finite_rid .& .!flag_rid
    scatter!(ax, lengthMb_rid[ordinary_rid], residual_rid[ordinary_rid],
             color=(:gray, 0.35), markersize=4)
    for (direction, color) in ((:enriched, :darkorange), (:depleted, :steelblue))
        selected_rid = finite_rid .& flag_rid .& (dfCNA.direction .== direction)
        scatter!(ax, lengthMb_rid[selected_rid], residual_rid[selected_rid],
                 color=color, markersize=5)
    end
    figures["ResidualsByChromosomeLength"] = fig

    # @h2 Save and display diagnostics --------------------
    if !resultPathConflict
        mkpath(analysisFigDir)
        for (name, fig) in figures
            save(joinpath(analysisFigDir, "$name.pdf"), fig)
            save(joinpath(analysisFigDir, "$name.png"), fig)
        end
    end
    foreach(display, values(figures))
    figures
end

## @h1 Compare rate-clipped Poisson outliers across datasets =

# Run after Load dependencies and Shared plot helpers. Use the saved per-clone fits
# from the original comparison, independently of the selected analysis above.
figPoissonRateClipped = let
    _dataset = (:unique, :subclonal, :ancestral)
    label_dataset = ("Unique", "Subclonal", "Ancestral small")
    filename = "poisson_rate_clipped_calibrated_q0.05_c1.345_B1999.jld2"
    counts_dataset = map(_dataset) do dataset
        path = joinpath(CNAAnalysis.projectRoot, "Data", "Results", String(dataset), filename)
        result = CNAAnalysis.loadCNAResults(path)
        sort!(chromosomeOutlierCounts(result.chromosomes), :chrom_size)
    end
    maxCount = maximum(df -> max(maximum(df.enriched), maximum(df.depleted)), counts_dataset)
    fig = Figure(size=(1680, 430), fontsize=15)
    Label(fig[0, 1:3], "Rate-clipped Poisson · Per clone · Calibrated two-sided p < 0.05"; fontsize=22)
    for (did, dfCounts) in enumerate(counts_dataset)
        ax = Axis(fig[1, did]; title=label_dataset[did],
                  ylabel=did == 1 ? "Outlier populations" : "", yticklabelsvisible=did == 1,
                  xticks=(1:nrow(dfCounts), chromosomeLengthLabels(dfCounts; wholeMb=true)),
                  xticklabelsize=11, xgridvisible=false)
        plotCNAOutlierDirections!(ax, dfCounts)
        xlims!(ax, 0.5, nrow(dfCounts) + 0.5)
        ylims!(ax, 0, max(1.0, 1.1 * maxCount))
    end
    Label(fig[2, 1:3], "Chromosome and hg38 length (Mb), shortest → longest")
    cnaOutlierDirectionLegend(fig[3, 1:3])
    fig
end

poissonPlotPath = joinpath(CNAAnalysis.projectRoot, "Figures", "OutliersPerChromosomeByLength_PoissonRateClipped")
for ext in (".pdf", ".png")
    save(poissonPlotPath * ext, figPoissonRateClipped)
end
display(figPoissonRateClipped)

## @h1 Compare outliers across datasets =====================

# Each calibrated selection needs either a saved result or a current calibration checkpoint.
_dataset = (:unique, :subclonal, :ancestral)
label_dataset = ("Unique", "Subclonal", "Ancestral small")
_fit = ((:poisson, :joint_mle), (:poisson, :rate_clipped),
        (:nb2, :joint_mle), (:nb2, :rate_dispersion_clipped))
label_fit = ("Poisson — MLE", "Poisson — rate clipped", "NB2 — MLE",
             "NB2 — rate + dispersion clipped")
comparison_dataset_fit = [first(loadOrAnalyse(dataset, model, fitting))
                          for dataset in _dataset, (model, fitting) in _fit]
revision_dataset_fit = map(result -> fitRevisionLabel(result.settings), comparison_dataset_fit)

figCNAComparison = let
    counts_dataset_fit = map(comparison_dataset_fit) do result
        sort!(chromosomeOutlierCounts(result.chromosomes), :chrom_size)
    end
    maxCount = maximum(df -> max(maximum(df.enriched), maximum(df.depleted)), counts_dataset_fit)
    nDatasets, nFits = size(counts_dataset_fit)
    settings = first(comparison_dataset_fit).settings
    backgroundLabel = settings.background == :clone ? "Per clone" : "Pooled by cell line"
    decisionLabel = settings.bootstrapped ? "calibrated two-sided p < $(settings.q)" :
                    "uncalibrated · cutoff $(settings.q)"
    fig = Figure(size=(500 * nFits + 80, 245 * nDatasets + 150), fontsize=14)
    Label(fig[0, 1:nFits], "CNA outliers by chromosome length · $backgroundLabel · $decisionLabel";
          fontsize=23)
    Label(fig[1:nDatasets, -1], "Outlier populations", rotation=π / 2)
    for did in 1:nDatasets
        rowsize!(fig.layout, did, Fixed(205))
        Label(fig[did, 0], label_dataset[did]; rotation=π / 2, font=:bold)
        for fid in 1:nFits
            dfCounts = counts_dataset_fit[did, fid]
            ax = Axis(fig[did, fid]; title="$(label_fit[fid]) · $(revision_dataset_fit[did, fid])",
                xticks=(1:nrow(dfCounts), chromosomeLengthLabels(dfCounts; wholeMb=true)),
                xticklabelsize=10, xticklabelsvisible=did == nDatasets,
                yticklabelsvisible=fid == 1, xgridvisible=false)
            plotCNAOutlierDirections!(ax, dfCounts)
            xlims!(ax, 0.5, nrow(dfCounts) + 0.5)
            ylims!(ax, 0, max(1.0, 1.1 * maxCount))
        end
    end
    Label(fig[nDatasets + 1, 1:nFits], "Chromosome and hg38 length (Mb), shortest → longest")
    cnaOutlierDirectionLegend(fig[nDatasets + 2, 1:nFits])
    fig
end

comparisonSettings = first(comparison_dataset_fit).settings
scopeSuffix = comparisonSettings.background == :clone ? "" : "_cell_line"
scoreSuffix = comparisonSettings.bootstrapped ? "" : "_raw"
revisionLabel = join(sort(unique(vec(revision_dataset_fit))), "_")
comparisonPath = joinpath(CNAAnalysis.projectRoot, "Figures",
                          "OutliersPerChromosomeByLengthComparison_$revisionLabel$scopeSuffix$scoreSuffix")
for ext in (".pdf", ".png")
    save(comparisonPath * ext, figCNAComparison)
end
display(figCNAComparison)

# Simulations are explicitly separate from this workflow. For example:
# CNAAnalysis.runCalibration(:unique; model=:poisson, fitting=:ols, nSim=1999)
# Calibration CLI: runCNACalibration.jl DATASET MODEL FITTING [NSIM] [BACKGROUND].
# The short DATASET [NSIM] form runs the two per-clone NB2 fits in sequence.

## @h1 Define the single-population count plot ===============

"""
    populationCountFigure(dfPop, settings) -> Figure

Plot one population's chromosome counts against size with the fitted background,
outliers, and the Pearson correlation across all chromosomes, including flagged ones.
"""
function populationCountFigure(dfPop, settings)
    scope = settings.background == :clone ? "clone background" : "pooled cell-line background"
    flags = settings.bootstrapped ? "calibrated outliers" : "raw outliers"
    fig = Figure(size=(700, 480), fontsize=15)
    ax = Axis(fig[1, 1]; title="$(settings.dataset) · $(first(dfPop.cell_line)) / $(first(dfPop.cell_population))",
              subtitle="$(settings.model) / $(settings.fitting) · $scope · $flags",
              xlabel="Chromosome size (bp)", ylabel="Number of CNAs")
    plotCNACounts!(ax, dfPop, settings.q)

    annotation = if allequal(dfPop.total)
        "Pearson r = undefined\nTwo-sided p = undefined"
    else
        test = CorrelationTest(dfPop.chrom_size, dfPop.total)
        "Pearson r = $(round(test.r; sigdigits=3))\nTwo-sided p = $(round(pvalue(test; tail=:both); sigdigits=3))"
    end
    text!(ax, 0.03, 0.97; text=annotation, space=:relative, align=(:left, :top))
    Legend(fig[2, 1], ax; orientation=:horizontal, nbanks=2, tellwidth=false)
    return fig
end

## @h1 Preview one population ===============================

# Choose a population from the dataset loaded in cnaResults.
countSelection = (cell_line=:HCC1569, cell_population=:parent)
dfPopulation = groupby(cnaResults.chromosomes, [:cell_line, :cell_population])[countSelection]
figPopulationCounts = populationCountFigure(dfPopulation, cnaResults.settings)
display(figPopulationCounts)

## @h1 Save a count plot for every population ===============

figDir = mkpath(joinpath(CNAAnalysis.projectRoot, "Figures", "PoissonClone_CNA-size", string(cnaFitting), string(cnaDataset)))
for (key, dfPop) in pairs(groupby(cnaResults.chromosomes, [:cell_line, :cell_population]; sort=true))
    filename = "$(cnaResults.settings.dataset)_$(key.cell_line)_$(key.cell_population)_CNA-size.pdf"
    save(joinpath(figDir, filename), populationCountFigure(dfPop, cnaResults.settings))
end
