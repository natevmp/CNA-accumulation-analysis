## @h1 Load dependencies ====================================

if !isdefined(@__MODULE__, :CNAAnalysis)
    include(joinpath(@__DIR__, "..", "..", "src", "cnaAnalysis.jl"))
end
using CairoMakie
using DataFrames
using Distributions: quantile

## @h1 Select the distribution and fit ======================

cnaSource = :human                  # :human or :mouse
cnaModel = :poisson                # :poisson or :nb2
modelFit = :clipped                # :clipped or :mle
cellLineBootstrapped = false        # Use true only with matching completed calibration.
cellLineQ = 0.05                   # Tail cutoff and full-fit prediction-band coverage.

## @h1 Assess all three datasets ============================

# Use the same pooled fit for all datasets, within cell line (human) or cell line and
# treatment (mouse). Calibrated mode reads matching completed calibration; never simulate here.
cnaFitting = if modelFit == :clipped
    cnaModel == :nb2 ? :rate_dispersion_clipped : :rate_clipped
elseif modelFit == :mle
    :joint_mle
else
    throw(ArgumentError("modelFit must be :clipped or :mle"))
end
_outlierDataset = (:unique, :subclonal, :ancestral)
label_outlierDataset = ("Unique", "Subclonal", cnaSource == :human ? "Ancestral small" : "Ancestral")
cellLineResults_outlierDataset = [
    CNAAnalysis.analyseCNA(; source=cnaSource, dataset, model=cnaModel, fitting=cnaFitting,
                          background=:cell_line, bootstrapped=cellLineBootstrapped, q=cellLineQ)
    for dataset in _outlierDataset
];

## @h1 Count outlier populations by chromosome ===============

# Group all observations, not just outliers, so zero-count chromosomes remain.
lineColumn_id = CNABackgrounds.backgroundKeys(:cell_line, first(cellLineResults_outlierDataset).chromosomes)
dfCellLineChromosomes = vcat(
    (select(result.chromosomes, lineColumn_id..., :cell_population, :source, :dataset, :chrom, :chrom_size,
            :total, :rate, :dispersion, :outlier, :direction)
     for result in cellLineResults_outlierDataset)...,
)
dfCellLineOutliers = combine(groupby(dfCellLineChromosomes, [lineColumn_id; :source; :dataset; :chrom; :chrom_size])) do dfChrom
    flag_rid = coalesce.(dfChrom.outlier, false)
    (; enriched=count(flag_rid .& (dfChrom.direction .== :enriched)),
       depleted=count(flag_rid .& (dfChrom.direction .== :depleted)))
end
sort!(dfCellLineOutliers, [lineColumn_id; :dataset; :chrom_size]);

## @h1 Build chromosome plots for each cell line =============

function plotCellLineCounts!(ax, dfPanel, position_rid, length_chrom, q)
    # Use the pooled full fit for predictions, not the observation-specific NB2 LOO intervals.
    mean_chrom = first(dfPanel.rate) .* length_chrom
    dispersion = first(dfPanel.dispersion)
    interval_chrom = map(mean_chrom) do μ
        d = CNABackgrounds.RobustNB2.nb2Distribution(μ, dispersion)
        (quantile(d, q / 2), quantile(d, 1 - q / 2))
    end
    _cid = eachindex(length_chrom)
    band!(ax, _cid, first.(interval_chrom), last.(interval_chrom), color=(:dodgerblue, 0.18))
    lines!(ax, _cid, mean_chrom, color=:dodgerblue, linewidth=2)

    # Give each population a small horizontal offset so identical integer counts remain visible.
    _pop = sort(unique(dfPanel.cell_population))
    offsetByPop = Dict(pop => 0.65 * (pid - (length(_pop) + 1) / 2) / length(_pop)
                       for (pid, pop) in enumerate(_pop))
    x_rid = position_rid .+ [offsetByPop[pop] for pop in dfPanel.cell_population]
    scatter!(ax, x_rid, dfPanel.total; color=ifelse.(coalesce.(dfPanel.outlier, false), :red, :black),
             markersize=7)
    yMax = max(1.0, 1.1 * max(maximum(dfPanel.total), maximum(last.(interval_chrom))))
    ylims!(ax, -0.025 * yMax, yMax)
end

function cellLineChromosomeFigures(df, settings; observedCounts)
    dfLengths = sort!(unique(select(df, :chrom, :chrom_size)), :chrom_size)
    _chrom = dfLengths.chrom
    positionByChrom = Dict(chrom => cid for (cid, chrom) in enumerate(_chrom))
    tickLabel_chrom = ["$(String(chrom)[4:end])\n$(round(Int, bp / 1e6))"
                       for (chrom, bp) in zip(_chrom, dfLengths.chrom_size)]
    fitLabel = settings.fitting == :joint_mle ? "MLE" :
               settings.model == :poisson ? "Rate clipped" : "Rate + dispersion clipped"
    modelLabel = settings.model == :poisson ? "Poisson" : "NB2"
    decisionLabel = settings.bootstrapped ? "calibrated two-sided p < $(settings.q)" :
        settings.model == :poisson ? "raw full-fit prediction interval (q = $(settings.q))" :
        "raw two-sided score < $(settings.q)"
    groupColumn_id = CNABackgrounds.backgroundKeys(settings.background, df)
    figures = Dict{NamedTuple, Figure}()
    for dfLine in groupby(df, groupColumn_id; sort=true)
        identity = NamedTuple{Tuple(groupColumn_id)}(Tuple(first(dfLine[!, column]) for column in groupColumn_id))
        lineLabel = join(values(identity), " / ")
        maxFlags = observedCounts ? nothing : max(maximum(dfLine.enriched), maximum(dfLine.depleted))
        nDatasets = length(_outlierDataset)
        fig = Figure(size=(1500, 710), fontsize=14)
        Label(fig[0, 1], "$lineLabel · $(settings.source) · $modelLabel / $fitLabel · $decisionLabel";
              fontsize=20, tellwidth=false)
        Label(fig[1:nDatasets, 0], observedCounts ? "CNA count per population" : "Flagged populations", rotation=π / 2)
        for (did, (dataset, label)) in enumerate(zip(_outlierDataset, label_outlierDataset))
            dfPanel = subset(dfLine, :dataset => ByRow(==(dataset)))
            position_rid = [positionByChrom[chrom] for chrom in dfPanel.chrom]
            ax = Axis(fig[did, 1]; title=label,
                xticks=(eachindex(_chrom), tickLabel_chrom), xticklabelsvisible=did == nDatasets,
                xgridvisible=false)
            xlims!(ax, 0.5, length(_chrom) + 0.5)
            isempty(dfPanel) && continue
            if observedCounts
                plotCellLineCounts!(ax, dfPanel, position_rid, dfLengths.chrom_size, settings.q)
            else
                ax.yticks = 0:max(1, cld(maxFlags, 4)):maxFlags
                barplot!(ax, position_rid .- 0.2, dfPanel.enriched, width=0.38, color=:darkorange)
                barplot!(ax, position_rid .+ 0.2, dfPanel.depleted, width=0.38, color=:steelblue)
                ylims!(ax, 0, max(1.0, 1.1 * maxFlags))
            end
        end
        Label(fig[nDatasets + 1, 1], "Chromosome and $(settings.assembly) length (Mb), shortest → longest"; tellwidth=false)
        if observedCounts
            Legend(fig[nDatasets + 2, 1],
                   [MarkerElement(color=:black, marker=:circle), MarkerElement(color=:red, marker=:circle),
                    LineElement(color=:dodgerblue), PolyElement(color=(:dodgerblue, 0.18))],
                   ["Observed count", settings.bootstrapped ? "Calibrated outlier" : "Raw outlier", "Pooled fitted mean",
                    "$(round(Int, 100 * (1 - settings.q)))% prediction interval"],
                   orientation=:horizontal, tellwidth=false)
        else
            Legend(fig[nDatasets + 2, 1],
                   [PolyElement(color=:darkorange), PolyElement(color=:steelblue)],
                   ["Enrichment", "Depletion"], orientation=:horizontal, tellwidth=false)
        end
        figures[identity] = fig
    end
    return figures
end

## @h1 Plot outliers by chromosome length ====================

figOutliersByCellLine = cellLineChromosomeFigures(
    dfCellLineOutliers, first(cellLineResults_outlierDataset).settings; observedCounts=false)
# Use keys(figOutliersByCellLine) to select a single cell line (and treatment for mouse).
for identity in sort!(collect(keys(figOutliersByCellLine)); by=values)
    display(figOutliersByCellLine[identity])
end

## @h1 Plot all CNA counts and pooled prediction bands =======

figCountsByCellLine = cellLineChromosomeFigures(
    dfCellLineChromosomes, first(cellLineResults_outlierDataset).settings; observedCounts=true)
for identity in sort!(collect(keys(figCountsByCellLine)); by=values)
    display(figCountsByCellLine[identity])
end
