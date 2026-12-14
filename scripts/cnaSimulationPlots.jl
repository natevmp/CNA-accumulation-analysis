using CairoMakie

"""Observed chromosome diagnostics against pointwise refitted simulation envelopes."""
function plotCNASimulation(result)
    model_id = collect(result.settings.models)
    coverageLabel = round(Int, 100 * result.settings.coverage)
    fig = Figure(size=(2000, 340 * length(model_id) + 130), fontsize=12)
    Label(fig[0, 1:4], "Observed diagnostics vs $(result.settings.nSim) refitted NB2 simulations", fontsize=20)
    for (mid, model) in enumerate(model_id)
        for (col, metric, label, color) in (
            (1, :enriched_count, "Enrichment outlier count", :darkorange),
            (2, :depleted_count, "Depletion outlier count", :steelblue),
            (3, :residual_median, "Median LOO quantile residual", :black),
            (4, :residual_sd, "SD of LOO quantile residuals", :black),
        )
            dfPanel = subset(result.comparison, :model => ByRow(==(model)),
                             :scope => ByRow(==(:chromosome)), :metric => ByRow(==(metric)))
            sort!(dfPanel, :length_mb)
            binLabel_cid = [replace(String(row.group), "chr" => "") for row in eachrow(dfPanel)]
            ax = Axis(fig[mid, col], title=CNABackgrounds.backgroundModelLabel(model),
                      xlabel="Chromosome, shortest → longest", ylabel=label,
                      xticks=(1:nrow(dfPanel), binLabel_cid), xticklabelsize=10)
            _cid = collect(1:nrow(dfPanel))
            band!(ax, _cid, dfPanel.simulated_lower, dfPanel.simulated_upper, color=(:gray, 0.25))
            lines!(ax, _cid, dfPanel.simulated_median, color=:gray, linewidth=2)
            scatterlines!(ax, _cid, dfPanel.observed, color=color, markersize=7, linewidth=1.5)
            metric == :residual_median && hlines!(ax, [0.0], color=(:black, 0.4), linestyle=:dash)
            metric == :residual_sd && hlines!(ax, [1.0], color=(:black, 0.4), linestyle=:dash)
            xlims!(ax, 0.5, nrow(dfPanel) + 0.5)
        end
    end
    Legend(fig[length(model_id) + 1, 1:4],
           [LineElement(color=:black), LineElement(color=:gray), PolyElement(color=(:gray, 0.25))],
           ["Observed (orange/blue for directional counts)", "Simulation median",
            "$coverageLabel% pointwise simulation envelope; not simultaneous"],
           orientation=:horizontal, tellwidth=false)
    return fig
end
