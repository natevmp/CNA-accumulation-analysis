# Read-only utility for comparing saved CNA analyses from the CLI or REPL.
include(joinpath(@__DIR__, "..", "..", "src", "cnaAnalysis.jl"))
using .CNAAnalysis
using DataFrames

function compareSavedCNAAnalyses(path_id)
    comparison = CNAAnalysis.compareCNAResults(path_id)
    return (dfClones=comparison.clones, dfOutliers=comparison.outliers)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__) && !isempty(ARGS)
    comparison = compareSavedCNAAnalyses(ARGS)
    display(comparison.dfClones)
    display(comparison.dfOutliers)
end
# Interactive usage:
# comparison = compareSavedCNAAnalyses(["first.jld2", "second.jld2"])
