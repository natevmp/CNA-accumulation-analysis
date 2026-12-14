# Shared by the standalone fitters and the selected analysis.
function backgroundKeys(background::Symbol, df=nothing)
    # Treatment is part of the mouse line identity even for pooled fits.
    key_id = hasproperty(df, :treatment) ? [:cell_line, :treatment] : [:cell_line]
    background == :clone && return push!(key_id, :cell_population)
    background == :cell_line && return key_id
    throw(ArgumentError("background must be :clone or :cell_line"))
end
