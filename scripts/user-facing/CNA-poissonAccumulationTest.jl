## @h1 Load dependencies ====================================

if !isdefined(@__MODULE__, :CNAAnalysis)
    include(joinpath(@__DIR__, "..", "..", "src", "cnaAnalysis.jl"))
end
using CairoMakie
using CairoMakie.Makie: pseudolog10
import CSV
using DataFrames

## @h1 Specify the analysis =================================

cnaSource = :human                  # :human or :mouse
_accumulationDataset = (:unique, :subclonal, :ancestral)
accumulationNSim = 99_999          # Lower for a quicker exploratory run.
accumulationSeed = 2026

## @h1 Load or run the conditional tests =====================

# The API logs the cache path and whether it was reused.
@time accumulationResult_dataset = [
    CNAAnalysis.loadOrRunPoissonAccumulation(dataset; source=cnaSource, nSim=accumulationNSim, seed=accumulationSeed)
    for dataset in _accumulationDataset
]
dfAccumulationClones = vcat((result.clones for result in accumulationResult_dataset)...)
dfAccumulationChromosomes = vcat((result.chromosomes for result in accumulationResult_dataset)...);
accumulationLineColumn_id = CNABackgrounds.backgroundKeys(:cell_line, dfAccumulationClones)
accumulationCloneColumn_id = CNABackgrounds.backgroundKeys(:clone, dfAccumulationClones)
accumulationFigDir = joinpath(CNAAnalysis.projectRoot, "Figures", string(cnaSource), "PoissonAccumulation")

## @h2 Summarise clone p-values ------------------------------

# Each p-value belongs to a clone, not a whole cell line or treatment group.
dfAccumulationPValues = select(dfAccumulationClones, :source, :dataset, accumulationCloneColumn_id..., :pvalue)

# Save clone p-values as CSV
summaryDir = mkpath(joinpath(CNAAnalysis.projectRoot, "Data", "Results", string(cnaSource)))
summaryPath = joinpath(summaryDir, "PoissonAccumulationSummaries.csv")
CSV.write(summaryPath, dfAccumulationPValues)

# @h1 Plot results ==========================================

## @h2 1. Compare clone p-values across cell lines --------------

figAccumulationPValues = let
    # Keep clone positions fixed even when a clone was not tested in one dataset.
    dfLayout = unique(select(dfAccumulationClones, accumulationCloneColumn_id...))
    cancerByLine = if cnaSource == :human
        # Cached test results omit cancer type; use the human source metadata.
        dfLineTypes = unique(vcat((select(CNAAnalysis.loadCNAData(dataset; source=cnaSource), :cell_line, :cancer)
                                  for dataset in _accumulationDataset)...))
        allunique(dfLineTypes.cell_line) || error("Conflicting cancer types for a cell line in the selected datasets")
        Dict(dfLineTypes.cell_line .=> dfLineTypes.cancer)
    else
        nothing
    end
    if cnaSource == :human
        # Normal lines first, then alphabetical by cancer type and cell line.
        sort!(dfLayout, [order(:cell_line; by=line -> (cancerByLine[line] != :Normal, cancerByLine[line], line)),
                         :cell_population])
    else
        sort!(dfLayout, accumulationCloneColumn_id)
    end
    dfLayout[!, :position] = zeros(nrow(dfLayout))
    dfLayout[!, :line_index] = zeros(Int, nrow(dfLayout))
    lineGroups = groupby(dfLayout, accumulationLineColumn_id; sort=false)
    label_lid = if cnaSource == :human
        ["$(first(group.cell_line)) ($(cancerByLine[first(group.cell_line)]))" for group in lineGroups]
    else
        ["$(first(group.cell_line)) / $(first(group.treatment))" for group in lineGroups]
    end
    _lid = eachindex(label_lid)
    palette_id = Makie.wong_colors()
    color_lid = [palette_id[mod1(lid, length(palette_id))] for lid in _lid]
    for (lid, group) in enumerate(lineGroups)
        n = nrow(group)
        group.position .= lid .+ (0.5 / max(n - 1, 1)) .* ((1:n) .- (n + 1) / 2)
        group.line_index .= lid
    end
    df = leftjoin(dfAccumulationClones, dfLayout; on=accumulationCloneColumn_id)

    reference = 0.05
    minPower = floor(Int, log10(minimum(skipmissing(df.pvalue); init=reference)))
    nPanels = length(_accumulationDataset)
    fig = Figure(size=(max(590, 100 + 350 * nPanels), 100 + 56 * length(_lid)), fontsize=14)
    lineLabel = cnaSource == :human ? "Cell line (cancer type)" : "Cell line / treatment"
    for (did, dataset) in enumerate(_accumulationDataset)
        dfPanel = subset(df, :dataset => ByRow(==(dataset)))
        dfTested = dropmissing(dfPanel, :pvalue)
        ax = Axis(fig[1, did]; title=uppercasefirst(string(dataset)),
                  xscale=log10, xticks=Makie.LogTicks(minPower:0),
                  yticks=(_lid, label_lid),
                  yticklabelsvisible=did == 1, ylabel=did == 1 ? lineLabel : "")
        xlims!(ax, exp10(minPower) / 1.15, 1.15)
        ylims!(ax, length(_lid) + 0.5, 0.5)
        vlines!(ax, reference; color=:gray40, linestyle=:dash)
        scatter!(ax, dfTested.pvalue, dfTested.position;
                 color=[(color_lid[lid], 0.75) for lid in dfTested.line_index], markersize=8)
    end
    Label(fig[2, 1:nPanels], "Two-sided p-value")
    fig
end
display(figAccumulationPValues)

# To save: save(joinpath(mkpath(accumulationFigDir), "poissonModel_Pvalues.pdf"), figAccumulationPValues)

## @h2 2. Compare clone p-value distributions by dataset -----

function accumulationBoxplot(dfClones, _selectedDataset)
    _dataset = filter(in(_selectedDataset), [:unique, :subclonal, :ancestral])
    fig = Figure(size=(550, 400), fontsize=20)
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
        dfPanel = subset(dfClones, :dataset => ByRow(==(dataset)))
        p_cid = collect(skipmissing(dfPanel.pvalue))
        isempty(p_cid) && continue
        color = Makie.wong_colors()[did]
        boxplot!(
            ax, fill(did, length(p_cid)), p_cid; width=0.8, color=(color, 0.25),
            strokewidth=1, show_outliers=false
        )
        x_cid = did .+ 0.62 .* (rand(length(p_cid)) .- 0.5)
        scatter!(
            ax, x_cid, p_cid; color=(color, 0.75), markersize=10
        )
    end
    xlims!(ax, 0.5, length(_dataset) + 0.5)
    return fig
end

figAccumulationBoxplot = accumulationBoxplot(dfAccumulationClones, _accumulationDataset)
display(figAccumulationBoxplot)
# To save:

figName = "poissonModel_PvaluesDataset"
# save(joinpath(mkpath(accumulationFigDir), figName*".pdf"), figAccumulationBoxplot)
# save(joinpath(mkpath(accumulationFigDir), figName*".svg"), figAccumulationBoxplot)

## @h2 2b. Compare parental p-value distributions by dataset -

dfAccumulationParents = subset(dfAccumulationClones, :cell_population => ByRow(==(:parent)))
figParentalBoxplot = accumulationBoxplot(dfAccumulationParents, _accumulationDataset)
display(figParentalBoxplot)

parentalFigName = "poissonModel_PvaluesDataset_Parental"
save(joinpath(mkpath(accumulationFigDir), parentalFigName*".pdf"), figParentalBoxplot)
save(joinpath(mkpath(accumulationFigDir), parentalFigName*".svg"), figParentalBoxplot)

## @h2 3. Compare clones within a cell line ---------------------

# Replace accumulationOverview with a key from keys(accumulationOverviewGroups) to browse other groups.
accumulationOverviewGroups = groupby(dfAccumulationClones, accumulationLineColumn_id; sort=true)
accumulationOverview = first(keys(accumulationOverviewGroups))
figAccumulationOverview = let
    dfLine = accumulationOverviewGroups[accumulationOverview]
    lineLabel = join((first(dfLine[!, column]) for column in accumulationLineColumn_id), " / ")
    dfTested = subset(dfLine, :CNA_total => ByRow(>(0)))
    upper = 1.15 * max(maximum(dfTested.chi2; init=0.0),
                       maximum(dfTested.simulated_upper; init=40.0))
    nPanels = length(_accumulationDataset)
    maxClones = maximum(nrow, groupby(dfLine, :dataset))
    fig = Figure(size=(max(680, 400 * nPanels), 200 + 28 * maxClones), fontsize=14)
    Label(fig[0, 1:nPanels], "$lineLabel · Chromosome CNA allocation"; fontsize=20, tellwidth=false)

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

# Replace accumulationDetail with a key from keys(accumulationDetailGroups) to browse other clones.
accumulationDetailColumn_id = [:dataset; accumulationCloneColumn_id]
accumulationDetailGroups = groupby(dfAccumulationChromosomes, accumulationDetailColumn_id; sort=true)
accumulationDetail = first(keys(accumulationDetailGroups))
figAccumulationDetail = let
    cloneGroups = groupby(dfAccumulationClones, accumulationDetailColumn_id)
    clone = only(eachrow(cloneGroups[Tuple(accumulationDetail[column] for column in accumulationDetailColumn_id)]))
    dfDetail = DataFrame(accumulationDetailGroups[accumulationDetail])
    chromOrder = Dict(chrom => cid for (cid, chrom) in enumerate(CNAAnalysis.sourceConfig(cnaSource).chromosomes))
    sort!(dfDetail, order(:chrom; by=chrom -> chromOrder[chrom]))
    _chrom = 1:nrow(dfDetail)

    testLabel = clone.CNA_total == 0 ? "not tested (zero total)" :
                "two-sided p = $(round(clone.pvalue; sigdigits=3))"
    datasetLabel = uppercasefirst(string(clone.dataset))
    fig = Figure(size=(1160, 420), fontsize=14)
    cloneLabel = join((clone[column] for column in accumulationCloneColumn_id), " / ")
    ax = Axis(fig[1, 1]; title="$datasetLabel · $cloneLabel",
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

## @h1 Export Poisson and Pearson results for all clones =====

using HypothesisTests: CorrelationTest, pvalue

# Run after setup and analysis settings. Only the simulation count and seed apply here.
dfPoissonAndPearson = let
    dfSummary = DataFrame()
    for (source, config) in pairs(CNAAnalysis.sources), dataset in keys(config.files)
        accumulation = CNAAnalysis.loadOrRunPoissonAccumulation(dataset; source,
            nSim=accumulationNSim, seed=accumulationSeed)
        df = CNAAnalysis.loadCNAData(dataset; source)
        cloneKey_id = CNABackgrounds.backgroundKeys(:clone, df)
        dfFits = combine(groupby(df, cloneKey_id; sort=false)) do dfClone
            # Poisson MLE in CNAs per bp; its goodness-of-fit p-value comes from the conditional test.
            rate = sum(dfClone.total) / sum(dfClone.chrom_size)
            test = allequal(dfClone.total) ? nothing : CorrelationTest(dfClone.chrom_size, dfClone.total)
            (; cancer=hasproperty(dfClone, :cancer) ? first(dfClone.cancer) : missing,
               poisson_rate=rate,
               pearson_r=isnothing(test) ? missing : test.r,
               pearson_pvalue=isnothing(test) ? missing : pvalue(test; tail=:both))
        end
        dfClones = select(accumulation.clones, :source, :dataset, cloneKey_id..., :pvalue => :poisson_pvalue)
        leftjoin!(dfClones, dfFits; on=cloneKey_id)
        append!(dfSummary, dfClones; cols=:union)
    end
    select(dfSummary, :source, :dataset, :cancer, :cell_line, :treatment, :cell_population,
           :poisson_rate, :poisson_pvalue, :pearson_r, :pearson_pvalue)
end

poissonAndPearsonPath = joinpath(CNAAnalysis.projectRoot, "Data", "Results", "PoissonAndPearsonSummaries.csv")
CSV.write(poissonAndPearsonPath, dfPoissonAndPearson)
