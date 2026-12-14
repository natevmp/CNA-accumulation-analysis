## @h1 Load dependencies ====================================

if !isdefined(@__MODULE__, :CNAAnalysis)
    include(joinpath(@__DIR__, "..", "..", "src", "cnaAnalysis.jl"))
end
using CairoMakie
using CairoMakie.Makie: pseudolog10
import CSV
using DataFrames

## @h1 Specify the analysis =================================

_accumulationDataset = (:unique, :subclonal, :ancestral)
# accumulationNSim = 9_999
accumulationNSim = 99_999 # this might take ~5mins
accumulationSeed = 2026

## @h1 Load or run the conditional tests =====================

# The API logs the cache path and whether it was reused.
@time accumulationResult_dataset = [
    CNAAnalysis.loadOrRunPoissonAccumulation(dataset; nSim=accumulationNSim, seed=accumulationSeed)
    for dataset in _accumulationDataset
]
dfAccumulationClones = vcat((result.clones for result in accumulationResult_dataset)...)
dfAccumulationChromosomes = vcat((result.chromosomes for result in accumulationResult_dataset)...);

## @h2 Summarise clone p-values ------------------------------

# Include the population in the label: each p-value belongs to a clone, not a whole cell line.

dfAccumulationPValues = select(dfAccumulationClones, :dataset, :cell_line, :cell_population, :pvalue)

# Save clone p-values as CSV
summaryPath = joinpath(CNAAnalysis.projectRoot, "Data", "Results", "PoissonAccumulationSummaries.csv")
CSV.write(summaryPath, dfAccumulationPValues)

# @h1 Plot results ==========================================

## @h2 1. Compare clone p-values across cell lines --------------

# Cached test results omit cancer type; use the source metadata without rerunning the tests.
dfLineTypes = unique(vcat((select(CNAAnalysis.loadCNAData(dataset), :cell_line, :cancer)
                           for dataset in _accumulationDataset)...))
allunique(dfLineTypes.cell_line) || error("Conflicting cancer types for a cell line in the selected datasets")
cancerByLine = Dict(dfLineTypes.cell_line .=> dfLineTypes.cancer)
figAccumulationPValues = let
    df = subset(dfAccumulationClones, :dataset => ByRow(in(_accumulationDataset)))
    # Normal lines first, then alphabetical by cancer type and cell line.
    # Keep clone positions fixed even when a clone was not tested in one dataset.
    dfLayout = unique(select(df, :cell_line, :cell_population))
    sort!(dfLayout, [order(:cell_line; by=line -> (cancerByLine[line] != :Normal, cancerByLine[line], line)),
                     :cell_population])
    _line = unique(dfLayout.cell_line)
    label_line = ["$line ($(cancerByLine[line]))" for line in _line]
    palette_id = Makie.wong_colors()
    colorByLine = Dict(line => palette_id[mod1(lid, length(palette_id))] for (lid, line) in enumerate(_line))
    dfLayout[!, :position] = zeros(nrow(dfLayout))
    for (lid, group) in enumerate(groupby(dfLayout, :cell_line; sort=false))
        n = nrow(group)
        group.position .= lid .+ (0.5 / max(n - 1, 1)) .* ((1:n) .- (n + 1) / 2)
    end
    leftjoin!(df, dfLayout; on=[:cell_line, :cell_population])

    reference = 0.05
    minPower = floor(Int, log10(minimum(skipmissing(df.pvalue); init=reference)))
    nPanels = length(_accumulationDataset)
    fig = Figure(size=(max(590, 100 + 350 * nPanels), 100 + 56 * length(_line)), fontsize=14)
    for (did, dataset) in enumerate(_accumulationDataset)
        dfPanel = subset(df, :dataset => ByRow(==(dataset)))
        dfTested = dropmissing(dfPanel, :pvalue)
        ax = Axis(fig[1, did]; title=uppercasefirst(string(dataset)),
                  xscale=log10, xticks=Makie.LogTicks(minPower:0),
                  yticks=(eachindex(_line), label_line),
                  yticklabelsvisible=did == 1, ylabel=did == 1 ? "Cell line (cancer type)" : "")
        xlims!(ax, exp10(minPower) / 1.15, 1.15)
        ylims!(ax, length(_line) + 0.5, 0.5)
        vlines!(ax, reference; color=:gray40, linestyle=:dash)
        scatter!(ax, dfTested.pvalue, dfTested.position;
                 color=[(colorByLine[line], 0.75) for line in dfTested.cell_line], markersize=8)
    end
    Label(fig[2, 1:nPanels], "Two-sided p-value")
    fig
end
display(figAccumulationPValues)

figName = "poissonModel_Pvalues.pdf"
figDir = "Figures"
# save(joinpath(figDir, figName), figAccumulationPValues)

## @h2 2. Compare clone p-value distributions by dataset -----

figAccumulationBoxplot = let
    _dataset = filter(in(_accumulationDataset), [:unique, :subclonal, :ancestral])
    fig = Figure(size=(600, 400), fontsize=20)
    ax = Axis(
        fig[1, 1];
        # xlabel="Dataset",
        ylabel="p-value",
        xticks=(eachindex(_dataset), uppercasefirst.(string.(_dataset))),
        xgridvisible=false,
        ygridvisible=false,
        yscale=log10
    )
    hlines!(ax, 0.05; color=:gray40, linestyle=:dash, linewidth=2)
    for (did, dataset) in enumerate(_dataset)
        dfPanel = subset(dfAccumulationClones, :dataset => ByRow(==(dataset)))
        p_cid = collect(skipmissing(dfPanel.pvalue))
        isempty(p_cid) && continue
        color = Makie.wong_colors()[did]
        boxplot!(
            ax, fill(did, length(p_cid)), p_cid; width=0.8, color=(color, 0.25),
            strokewidth=1, show_outliers=false
        )
        x_cid = did .+ 0.62 .* (rand(length(p_cid)) .- 0.5)
        scatter!(
            ax, x_cid, p_cid; color=(color, 0.75), markersize=8
        )
    end
    xlims!(ax, 0.5, length(_dataset) + 0.5)
    fig
end
display(figAccumulationBoxplot)
figName = "poissonModel_PvaluesDataset"
figDir = "Figures"
# save(joinpath(figDir, figName*".pdf"), figAccumulationBoxplot)
# save(joinpath(figDir, figName*".svg"), figAccumulationBoxplot)

## @h2 3. Compare clones within a cell line ---------------------

# Change accumulationOverviewLine and rerun this cell to browse other cell lines.
accumulationOverviewLine = :RPE1
_accumulationLine = sort(unique(dfAccumulationClones.cell_line))
figAccumulationOverview = let
    dfLine = subset(dfAccumulationClones, :cell_line => ByRow(==(accumulationOverviewLine)))
    isempty(dfLine) && throw(ArgumentError("No accumulation results for cell line $accumulationOverviewLine"))
    dfTested = subset(dfLine, :CNA_total => ByRow(>(0)))
    upper = 1.15 * max(maximum(dfTested.chi2; init=0.0),
                       maximum(dfTested.simulated_upper; init=40.0))
    nPanels = length(_accumulationDataset)
    maxClones = maximum(nrow, groupby(dfLine, :dataset))
    fig = Figure(size=(max(680, 400 * nPanels), 200 + 28 * maxClones), fontsize=14)
    Label(fig[0, 1:nPanels], "$accumulationOverviewLine · Chromosome CNA allocation"; fontsize=20, tellwidth=false)

    for (did, dataset) in enumerate(_accumulationDataset)
        dfPanel = sort!(subset(dfLine, :dataset => ByRow(==(dataset))), :cell_population)
        _pop = 1:nrow(dfPanel)
        label_pop = string.(dfPanel.cell_population)
        ax = Axis(fig[1, did]; title=uppercasefirst(string(dataset)),
                  yticks=(_pop, label_pop), yreversed=true, ygridvisible=false,
                  xscale=pseudolog10, xticks=[0, 10, 20, 40, 100, 400, 1000, 4000])
        xlims!(ax, 0, upper)
        ylims!(ax, 0.5, maxClones + 0.5)

        for (pid, clone) in enumerate(eachrow(dfPanel))
            if clone.CNA_total == 0
                text!(ax, 2, pid; text="Not tested (0 CNAs)", align=(:left, :center), color=:gray40)
                continue
            end
            rangebars!(ax, [pid + 0.13], [clone.simulated_lower], [clone.simulated_upper];
                       direction=:x, color=:steelblue, linewidth=2, whiskerwidth=7)
            scatter!(ax, clone.simulated_median, pid + 0.13;
                     color=:steelblue, marker=:diamond, markersize=8)
            scatter!(ax, clone.chi2, pid - 0.13; color=:black, markersize=9)
        end
    end

    Label(fig[2, 1:nPanels], "χ² statistic (log₁₀(1 + χ²) spacing)"; tellwidth=false)
    Legend(fig[3, 1:nPanels],
           [MarkerElement(color=:black, marker=:circle),
            MarkerElement(color=:steelblue, marker=:diamond),
            LineElement(color=:steelblue, linewidth=2)],
           ["Observed", "Simulated median", "Central 95% null interval"];
           orientation=:horizontal, tellwidth=false)
    fig
end
display(figAccumulationOverview)

## @h2 4. Inspect one clone's chromosome counts -----------------

dfAccumulationPValues[
    dfAccumulationPValues.dataset.==:ancestral .&&
    dfAccumulationPValues.cell_line.==:RPE1
,:]
subset(dfAccumulationClones, :cell_line => ByRow(==(:HCC1806)))
accumulationDetail = (dataset=:ancestral, cellLine=:RPE1, cellPopulation=:B6)
figAccumulationDetail = let selection = accumulationDetail
    filters = (:dataset => ByRow(==(selection.dataset)),
               :cell_line => ByRow(==(selection.cellLine)),
               :cell_population => ByRow(==(selection.cellPopulation)))
    dfClone = subset(dfAccumulationClones, filters...)
    isempty(dfClone) && throw(ArgumentError("No accumulation results for $selection"))
    clone = only(eachrow(dfClone))
    dfDetail = subset(dfAccumulationChromosomes, filters...)
    sort!(dfDetail, order(:chrom; by=chrom -> string(chrom) == "chrX" ? 23 : parse(Int, string(chrom)[4:end])))
    _chrom = 1:nrow(dfDetail)

    testLabel = clone.CNA_total == 0 ? "not tested (zero total)" :
                "two-sided p = $(round(clone.pvalue; sigdigits=3))"
    datasetLabel = uppercasefirst(string(clone.dataset))
    fig = Figure(size=(1160, 420), fontsize=14)
    ax = Axis(fig[1, 1]; title="$datasetLabel · $(clone.cell_line) / $(clone.cell_population)",
              subtitle="Total CNAs = $(clone.CNA_total) · $testLabel",
              xlabel="Chromosome", ylabel="CNA count",
              xticks=(_chrom, string.(dfDetail.chrom)), xgridvisible=false)
    barplot!(ax, _chrom .- 0.19, dfDetail.total; width=0.36, color=:steelblue, label="Observed")
    barplot!(ax, _chrom .+ 0.19, dfDetail.expected; width=0.36, color=:darkorange, label="Length-based expectation")
    xlims!(ax, 0.5, nrow(dfDetail) + 0.5)
    ylims!(ax, 0, max(1.0, 1.08 * max(maximum(dfDetail.total), maximum(dfDetail.expected))))
    Legend(fig[2, 1], ax; orientation=:horizontal, tellwidth=false)
    fig
end
display(figAccumulationDetail)
