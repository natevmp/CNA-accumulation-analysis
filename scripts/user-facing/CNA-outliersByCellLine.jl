## @h1 Load dependencies ====================================

if !isdefined(@__MODULE__, :CNAAnalysis)
    include(joinpath(@__DIR__, "..", "..", "src", "cnaAnalysis.jl"))
end
using CairoMakie
using DataFrames
using Distributions: quantile

## @h1 Select the distribution and fit ======================

cnaModel = :poisson              # :poisson or :nb2
modelFit = :clipped                # :clipped or :mle
cellLineQ = 0.05                      # Two-sided calibrated p-value cutoff (unadjusted).

## @h1 Assess all three datasets ============================

# Use the same distribution and fit for all datasets. Read completed calibration
# with the standard settings (1999 replicates, seed 2026); never simulate here.
cnaFitting = if modelFit == :clipped
    cnaModel == :nb2 ? :rate_dispersion_clipped : :rate_clipped
elseif modelFit == :mle
    :joint_mle
else
    throw(ArgumentError("cellLineFit must be :clipped or :mle"))
end
_outlierDataset = (:unique, :subclonal, :ancestral)
label_outlierDataset = ("Unique", "Subclonal", "Ancestral small")
cellLineResults_outlierDataset = [
    # CNAAnalysis.analyseCNA(; dataset, model=cellLineModel, fitting=cellLineFitting,
    #                       bootstrapped=true, q=cellLineQ)
    CNAAnalysis.analyseCNA(; dataset, model=cnaModel, fitting=cnaFitting,
                       background=:cell_line, bootstrapped=true, q=cellLineQ)
    for dataset in _outlierDataset
];

## @h1 Count outlier populations by chromosome ===============

# Group all observations, not just outliers, so zero-count chromosomes remain.
dfCellLineChromosomes = vcat(
    (select(result.chromosomes, :cell_line, :cell_population, :dataset, :chrom, :chrom_size,
            :total, :rate, :dispersion, :outlier, :direction)
     for result in cellLineResults_outlierDataset)...,
)
dfCellLineOutliers = combine(groupby(dfCellLineChromosomes, [:cell_line, :dataset, :chrom, :chrom_size])) do dfChrom
    flag_rid = coalesce.(dfChrom.outlier, false)
    (; enriched=count(flag_rid .& (dfChrom.direction .== :enriched)),
       depleted=count(flag_rid .& (dfChrom.direction .== :depleted)))
end
sort!(dfCellLineOutliers, [:cell_line, :dataset, :chrom_size]);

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
    figures = Dict{Symbol, Figure}()
    for dfLine in groupby(df, :cell_line; sort=true)
        cellLine = first(dfLine.cell_line)
        maxFlags = observedCounts ? nothing : max(maximum(dfLine.enriched), maximum(dfLine.depleted))
        nDatasets = length(_outlierDataset)
        fig = Figure(size=(1500, 710), fontsize=14)
        Label(fig[0, 1], "$cellLine · $modelLabel / $fitLabel · calibrated two-sided p < $(settings.q)";
              fontsize=20, tellwidth=false)
        Label(fig[1:nDatasets, 0], observedCounts ? "CNA count per population" : "Flagged populations", rotation=π / 2)
        for (did, (dataset, label)) in enumerate(zip(_outlierDataset, label_outlierDataset))
            dfPanel = subset(dfLine, :dataset => ByRow(==(dataset)))
            position_rid = [positionByChrom[chrom] for chrom in dfPanel.chrom]
            ax = Axis(fig[did, 1]; title=label,
                xticks=(eachindex(_chrom), tickLabel_chrom), xticklabelsvisible=did == nDatasets,
                xgridvisible=false)
            xlims!(ax, 0.5, length(_chrom) + 0.5)
            if observedCounts
                isempty(dfPanel) || plotCellLineCounts!(ax, dfPanel, position_rid, dfLengths.chrom_size, settings.q)
            else
                ax.yticks = 0:max(1, cld(maxFlags, 4)):maxFlags
                barplot!(ax, position_rid .- 0.2, dfPanel.enriched, width=0.38, color=:darkorange)
                barplot!(ax, position_rid .+ 0.2, dfPanel.depleted, width=0.38, color=:steelblue)
                ylims!(ax, 0, max(1.0, 1.1 * maxFlags))
            end
        end
        Label(fig[nDatasets + 1, 1], "Chromosome and hg38 length (Mb), shortest → longest"; tellwidth=false)
        if observedCounts
            Legend(fig[nDatasets + 2, 1],
                   [MarkerElement(color=:black, marker=:circle), MarkerElement(color=:red, marker=:circle),
                    LineElement(color=:dodgerblue), PolyElement(color=(:dodgerblue, 0.18))],
                   ["Observed count", "Calibrated outlier", "Pooled fitted mean",
                    "$(round(Int, 100 * (1 - settings.q)))% prediction interval"],
                   orientation=:horizontal, tellwidth=false)
        else
            Legend(fig[nDatasets + 2, 1],
                   [PolyElement(color=:darkorange), PolyElement(color=:steelblue)],
                   ["Enrichment", "Depletion"], orientation=:horizontal, tellwidth=false)
        end
        figures[cellLine] = fig
    end
    return figures
end

## @h1 Plot outliers by chromosome length ====================

figOutliersByCellLine = cellLineChromosomeFigures(
    dfCellLineOutliers, first(cellLineResults_outlierDataset).settings; observedCounts=false)
# To view just one figure in the REPL: display(figOutliersByCellLine[:T47D])
for cellLine in sort!(collect(keys(figOutliersByCellLine)))
    display(figOutliersByCellLine[cellLine])
end

## @h1 Plot all CNA counts and pooled prediction bands =======

figCountsByCellLine = cellLineChromosomeFigures(
    dfCellLineChromosomes, first(cellLineResults_outlierDataset).settings; observedCounts=true)
for cellLine in sort!(collect(keys(figCountsByCellLine)))
    display(figCountsByCellLine[cellLine])
end
