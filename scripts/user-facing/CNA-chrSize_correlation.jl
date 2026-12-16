## @h1 Load dependencies ====================================

# Run the ## cells you need in the IDE, or run the whole script to produce all outputs.
if !isdefined(@__MODULE__, :CNAAnalysis)
    include(joinpath(@__DIR__, "..", "..", "src", "cnaAnalysis.jl"))
end
using CairoMakie
using DataFrames
using Distributions: quantile
using HypothesisTests: CorrelationTest, pvalue

## @h1 Select analysis =======================================

cnaSource = :human                    # :human or :mouse
cnaDataset = :ancestral               # :unique, :subclonal, :ancestral
cnaModel = :poisson                    # :poisson, :nb2
cnaBackground = :clone                # :clone or :cell_line (mouse pools within line and treatment)
# cnaFitting = :rate_dispersion_clipped
cnaFitting = :joint_mle
# cnaFitting = :rate_clipped
# NB2: :rate_clipped, :rate_dispersion_clipped, :dispersion_clipped,
#      :unclipped, :joint_mle
# Poisson: :ols (legacy slope), :rate_clipped, :unclipped, :joint_mle

bootstrapPvalues = false          # Use true only with matching completed calibration or a saved fit.
fitQ = 0.05                       # Tail cutoff and full-fit prediction-band coverage.
calibrationCount = 1999
calibrationSeed = 2026
backgroundFitOptions = (; c=1.345, dispersionC=2.5)

## @h1 Reuse saved analyses before fitting ===================

function loadOrAnalyse(dataset, model, fitting)
    selection = (; dataset, model, fitting, background=cnaBackground, bootstrapped=bootstrapPvalues,
        q=fitQ, nSim=bootstrapPvalues ? calibrationCount : 0, seed=calibrationSeed,
        fitOptions=merge(CNACalibration.defaultFitOptions, backgroundFitOptions))
    wanted = (; selection..., source=cnaSource, assembly=CNAAnalysis.sourceConfig(cnaSource).assembly,
              fitRevision=CNACalibration.fitRevision)
    path = CNAAnalysis.resultPath(wanted)
    if isfile(path)
        result = CNAAnalysis.loadCNAResults(path)
        if all(key -> get(result.settings, key, nothing) == wanted[key], keys(wanted))
            @info "Loaded saved CNA analysis" path
            return result, path
        end
    end
    return CNAAnalysis.analyseCNA(; source=cnaSource, selection...), nothing
end

fitRevisionLabel(settings) = "fit_v$(settings.fitRevision)"
backgroundScopeLabel(settings) = settings.background == :clone ? "Per clone" :
    settings.source == :mouse ? "Pooled by cell line and treatment" : "Pooled by cell line"

## @h1 Load or fit the selected model ========================

@time (cnaResults, loadedResultsPath) = loadOrAnalyse(cnaDataset, cnaModel, cnaFitting)
# Filenames omit some options (e.g. the seed). Preserve a nonmatching result and its figures.
selectedResultPath = CNAAnalysis.resultPath(cnaResults.settings)
resultPathConflict = isnothing(loadedResultsPath) && isfile(selectedResultPath)
if resultPathConflict
    @warn "Saved settings differ: displaying diagnostics without replacing the saved result or its figures." path=selectedResultPath
end
dfCNA = cnaResults.chromosomes
dfClones = cnaResults.clones
dfOutliers = subset(dfCNA, :outlier; skipmissing=true)

# NB2 leaves out one observation; uncalibrated Poisson flags counts outside full-fit
# intervals, exactly as in the former legacy section. Raw decisions remain
# available as :raw_outlier when calibrated p-values are selected.
select(dfOutliers, CNABackgrounds.backgroundKeys(:clone, dfOutliers)...,
       :chrom, :total, :expected, :CI, :pvalue)

## @h1 Save analysis results =================================

# Only write a newly fitted result with an available filename.
resultsPath = if isnothing(loadedResultsPath) && !resultPathConflict
    CNAAnalysis.saveCNAResults(cnaResults; path=selectedResultPath)
else
    loadedResultsPath
end

## @h1 Shared plot helpers ===================================

function chromosomeOutlierCounts(df, source)
    # Use the source's chromosome ordering, including bins with no outliers.
    _chrom = CNAAnalysis.sourceConfig(source).chromosomes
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

function saveOutlierComparison(fig, settings, suffix="")
    comparisonDir = mkpath(joinpath(CNAAnalysis.projectRoot, "Figures", string(settings.source), "Comparisons"))
    comparisonName = CNAAnalysis.resultName(settings)
    seedSuffix = settings.bootstrapped ? "_seed$(settings.seed)" : ""
    for ext in (".pdf", ".svg")
        save(joinpath(comparisonDir, "OutliersPerChromosomeByLength$(suffix)_$comparisonName$seedSuffix$ext"), fig)
    end
end

function groupedOutlierComparison(result_dataset, label_dataset, by)
    settings = first(result_dataset).settings
    human = settings.source == :human
    identityColumn_id = human ? [:cancer, :cell_line] : [:cell_line, :treatment]
    df = vcat((select(result.chromosomes, identityColumn_id..., :dataset, :chrom, :chrom_size,
                      :outlier, :direction) for result in result_dataset)...)
    if human
        sort!(df, [order(:cancer; by=cancer -> (cancer != :Normal, cancer)), :cell_line])
    else
        sort!(df, identityColumn_id)
    end
    rowColumn_id = by == :cancer ? [:cancer] : CNABackgrounds.backgroundKeys(:cell_line, df)
    rows = groupby(df, rowColumn_id; sort=false)
    nRows = length(rows)
    fig = Figure(size=(1840, 160 * nRows + 150), fontsize=15)
    Label(fig[1:nRows, -1], "Outlier CNA counts"; rotation=π / 2, tellheight=false)
    for (rid, dfRow) in enumerate(rows)
        rowLabel = if by == :cancer
            string(first(dfRow.cancer))
        elseif human
            "$(first(dfRow.cell_line))\n($(first(dfRow.cancer)))"
        else
            "$(first(dfRow.cell_line))\n$(first(dfRow.treatment))"
        end
        Label(fig[rid, 0], rowLabel; font=:bold, tellheight=false)

        # Count the existing flags, keeping zero-count chromosomes and a common scale across each row.
        panels = groupby(dfRow, :dataset)
        counts_dataset = map(result_dataset) do result
            dfPanel = panels[(result.settings.dataset,)]
            sort!(chromosomeOutlierCounts(dfPanel, settings.source), :chrom_size)
        end
        maxCount = max(1, maximum(counts -> max(maximum(counts.enriched), maximum(counts.depleted)), counts_dataset))
        for (did, dfCounts) in enumerate(counts_dataset)
            ax = Axis(fig[rid, did]; title=rid == 1 ? label_dataset[did] : "",
                      yticks=0:cld(maxCount, 4):maxCount, yticklabelsvisible=did == 1,
                      xticks=(1:nrow(dfCounts), chromosomeLengthLabels(dfCounts; wholeMb=true)),
                      xticklabelsvisible=rid == nRows, xticklabelsize=11, xgridvisible=false)
            plotCNAOutlierDirections!(ax, dfCounts)
            xlims!(ax, 0.5, nrow(dfCounts) + 0.5)
            ylims!(ax, 0, 1.1 * maxCount)
        end
    end
    Label(fig[nRows + 1, 1:3], "Chromosome and $(settings.assembly) length (Mb)")
    cnaOutlierDirectionLegend(fig[nRows + 2, 1:3])
    return fig
end

## @h1 Outliers with chr length barplot ====================
# ==========================================================

# Reuse these same chromosome flags when subdividing the plots, regardless of fit scope.
comparisonResult_dataset = map((:unique, :subclonal, :ancestral)) do dataset
    first(loadOrAnalyse(dataset, cnaModel, cnaFitting))
end;
comparisonSettings = first(comparisonResult_dataset).settings
label_comparisonDataset = ("Unique", "Subclonal", comparisonSettings.source == :human ? "Ancestral small" : "Ancestral")

## @h2 Outliers per dataset --------------------------------

figSelectedFitComparison = let
    settings = comparisonSettings
    counts_dataset = map(comparisonResult_dataset) do result
        sort!(chromosomeOutlierCounts(result.chromosomes, result.settings.source), :chrom_size)
    end
    maxCount = maximum(df -> max(maximum(df.enriched), maximum(df.depleted)), counts_dataset)
    fig = Figure(size=(1680, 430), fontsize=15)
    # decisionLabel = settings.bootstrapped ? "calibrated two-sided p < $(settings.q)" :
    #     settings.model == :poisson ? "raw full-fit prediction interval (q = $(settings.q))" :
    #     "raw two-sided score < $(settings.q)"
    # Label(fig[0, 1:3], "$(settings.source) · $(settings.model) / $(settings.fitting) · " *
    #       "$(backgroundScopeLabel(settings)) · $decisionLabel"; fontsize=20)
    for (did, dfCounts) in enumerate(counts_dataset)
        ax = Axis(fig[1, did]; title=label_comparisonDataset[did],
                  ylabel=did == 1 ? "Outlier CNA counts" : "", yticklabelsvisible=did == 1,
                  xticks=(1:nrow(dfCounts), chromosomeLengthLabels(dfCounts; wholeMb=true)),
                  xticklabelsize=11, xgridvisible=false)
        plotCNAOutlierDirections!(ax, dfCounts)
        xlims!(ax, 0.5, nrow(dfCounts) + 0.5)
        ylims!(ax, 0, max(1.0, 1.1 * maxCount))
    end
    Label(fig[2, 1:3], "Chromosome and $(settings.assembly) length (Mb)")
    cnaOutlierDirectionLegend(fig[3, 1:3])
    saveOutlierComparison(fig, settings)
    fig
end
display(figSelectedFitComparison)

## @h2 Outliers per cancer type ----------------------------

figOutliersByCancer = if comparisonSettings.source == :human
    groupedOutlierComparison(comparisonResult_dataset, label_comparisonDataset, :cancer)
end
if !isnothing(figOutliersByCancer)
    saveOutlierComparison(figOutliersByCancer, comparisonSettings, "ByCancer")
    display(figOutliersByCancer)
end

## @h2 Outliers per cell line ------------------------------

figOutliersByLine = groupedOutlierComparison(comparisonResult_dataset, label_comparisonDataset, :cell_line)
saveOutlierComparison(figOutliersByLine, comparisonSettings, "ByCellLine")
display(figOutliersByLine)

## @h1 Single clone plots ==================================
# ==========================================================

## @h2 Helper function -------------------------------------

using Printf: @sprintf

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
    _xMb = _x ./ 1e6
    sizeMb_rid = dfGroup.chrom_size ./ 1e6
    band!(ax, _xMb, first.(interval_x), last.(interval_x); color=(:dodgerblue, 0.15),
          label="$(round(Int, 100 * (1 - q)))% prediction interval")
    scatter!(ax, sizeMb_rid, dfGroup.total; color=:black, markersize=7, label="Observed CNAs")
    flag_rid = coalesce.(dfGroup.outlier, false)
    scatter!(ax, sizeMb_rid[flag_rid], dfGroup.total[flag_rid];
             color=:red, markersize=7, label="Flagged outliers")
    lines!(ax, _xMb, mean_x; color=:dodgerblue, linewidth=2, label="Poisson mean")
    xlims!(ax, 0, 1.05 * last(_xMb))
    ylims!(ax, 0, max(1.0, 1.1 * max(maximum(dfGroup.total), maximum(last.(interval_x)))))
end

"""
    populationCountFigure(dfPop, settings) -> Figure

Plot one population's chromosome counts against size with the fitted background,
outliers, and the Pearson correlation across all chromosomes, including flagged ones.
"""
function populationCountFigure(dfPop, settings)
    flags = settings.bootstrapped ? "calibrated outliers" : "raw outliers"
    populationLabel = join((first(dfPop[!, column]) for column in CNABackgrounds.backgroundKeys(:clone, dfPop)), " / ")
    fig = Figure(size=(440, 370), fontsize=15)
    ax = Axis(
        fig[1, 1];
        title="$(settings.source) / $(settings.dataset) · $populationLabel",
        # subtitle="$(settings.model) / $(settings.fitting) · $(backgroundScopeLabel(settings)) · $flags",
        xlabel="Chromosome size (Mb)", ylabel="Number of CNAs"
    )
    plotCNACounts!(ax, dfPop, settings.q)

    correlationLabel = if allequal(dfPop.total)
        "Pearson r = undefined (p = undefined)"
    else
        test = CorrelationTest(dfPop.chrom_size, dfPop.total)
        p = pvalue(test; tail=:both)
        pLabel = 0 < p < 1e-4 ? @sprintf("%.2e", p) : @sprintf("%.4f", p)
        @sprintf("Pearson r = %.2f (p = %s)", test.r, pLabel)
    end
    modelLabel = settings.model == :poisson ? "Poisson" : "NB2"
    rateLabel = @sprintf("%s rate = %.3g CNAs/Mb", modelLabel, first(dfPop.rate) * 1e6)
    annotation = "$correlationLabel\n$rateLabel"
    text!(ax, 0.03, 0.97; text=annotation, space=:relative, align=(:left, :top))
    # Legend(fig[2, 1], ax; orientation=:horizontal, nbanks=2, tellwidth=false)
    return fig
end

## @h2 Run single population -------------------------------

# Replace countSelection with a key from keys(populationGroups) to browse other populations.
populationGroups = groupby(dfCNA, CNABackgrounds.backgroundKeys(:clone, dfCNA); sort=true)
countSelection = keys(populationGroups)[5]
dfPopulation = populationGroups[countSelection]
figPopulationCounts = populationCountFigure(dfPopulation, cnaResults.settings)
display(figPopulationCounts)

joinpath(figDir, "example.svg")
save(joinpath(figDir, "example.svg"), figPopulationCounts)

## @h2 Save all populations --------------------------------

figDir = joinpath(CNAAnalysis.projectRoot, "Figures",
    string(cnaResults.settings.source),
    "CNA-size_Clones",
    string(cnaResults.settings.dataset),
    CNAAnalysis.resultName(cnaResults.settings)
)
mkpath(figDir)

if !resultPathConflict
    populationColumn_id = CNABackgrounds.backgroundKeys(:clone, dfCNA)
    for dfPop in groupby(dfCNA, populationColumn_id; sort=true)
        filename = "$(join((first(dfPop[!, column]) for column in populationColumn_id), "_"))_CNA-size.pdf"
        save(joinpath(figDir, filename), populationCountFigure(dfPop, cnaResults.settings))
    end
end

## @h1 Plot diagnostics for the selected analysis ============

# Run after loading or fitting the selected model and loading the shared plot helpers.
figCNA = let
    settings = cnaResults.settings
    selectionLabel = "$(settings.source) ($(settings.assembly)) / " *
        "$(uppercase(String(settings.model))) / $(replace(String(settings.fitting), "_" => " "))" *
        " / $(backgroundScopeLabel(settings))" * (settings.bootstrapped ? " / calibrated" : " / raw") *
        " / $(fitRevisionLabel(settings))"
    figures = Dict{String, Figure}()

    # @h2 Background rate fits and prediction bands -------
    groupColumn_id = CNABackgrounds.backgroundKeys(settings.background, dfCNA)
    facetColumn_id = settings.source == :mouse ? CNABackgrounds.backgroundKeys(:cell_line, dfCNA) : [:cancer]
    fitLabel = settings.background == :clone ? "Full-clone" : "Pooled"
    nCols = 5
    for dfFacet in groupby(dfCNA, facetColumn_id; sort=true)
        facetLabel = join((first(dfFacet[!, column]) for column in facetColumn_id), " / ")
        facetName = join((first(dfFacet[!, column]) for column in facetColumn_id), "_")
        backgroundGroups = groupby(dfFacet, groupColumn_id; sort=true)
        nRows = cld(length(backgroundGroups), nCols)
        fig = Figure(size=(310 * nCols, 260 * nRows + 100), fontsize=13)
        Label(fig[0, 1:nCols], "$facetLabel: $selectionLabel", fontsize=20)
        for (cid, dfGroup) in enumerate(backgroundGroups)
            ax = Axis(fig[cld(cid, nCols), mod1(cid, nCols)],
                title=join((first(dfGroup[!, column]) for column in groupColumn_id), " / "),
                xlabel="Chromosome size (Mb)", ylabel="Number of CNAs",
                xticks=[0, 100, 200])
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
        figures["RateFits_$facetName"] = fig
    end

    # @h2 Outlier counts by chromosome and length ---------
    dfCounts = chromosomeOutlierCounts(dfCNA, settings.source)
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
