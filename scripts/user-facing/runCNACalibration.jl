# From the project root, e.g.:
# julia -t4 --project=. scripts/user-facing/runCNACalibration.jl mouse unique nb2 rate_dispersion_clipped 1999 cell_line
using Dates
include(joinpath(@__DIR__, "..", "..", "src", "cnaAnalysis.jl"))

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    # Let the calibration coordinator flush its completed prefix on Ctrl-C.
    Base.exit_on_sigint(false)
    if 2 <= length(ARGS) <= 3
        # Short form: run the two per-clone NB2 fits, each in its own checkpoint.
        source, dataset = Symbol.(ARGS[1:2])
        nSim = length(ARGS) == 3 ? parse(Int, ARGS[3]) : 1999
        for fitting in (:rate_dispersion_clipped, :joint_mle)
            CNAAnalysis.runCalibration(dataset; source, model=:nb2, fitting, nSim)
        end
    elseif 4 <= length(ARGS) <= 6
        source, dataset, model, fitting = Symbol.(ARGS[1:4])
        nSim = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 1999
        background = length(ARGS) == 6 ? Symbol(ARGS[6]) : :clone
        @info "Selected calibration" source dataset model fitting background nSim threads=Threads.nthreads()
        CNAAnalysis.runCalibration(dataset; source, model, fitting, background, nSim)
    else
        throw(ArgumentError("usage: runCNACalibration.jl SOURCE DATASET [NSIM], or SOURCE DATASET MODEL FITTING [NSIM] [BACKGROUND]"))
    end
    println("Completed calibration at ", now())
end
