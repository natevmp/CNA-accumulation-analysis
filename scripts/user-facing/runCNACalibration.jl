# From the project root, e.g.:
# julia -t4 --project=. scripts/user-facing/runCNACalibration.jl unique nb2 rate_dispersion_clipped 1999 cell_line
using Dates
include(joinpath(@__DIR__, "..", "..", "src", "cnaAnalysis.jl"))

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    # Let the calibration coordinator flush its completed prefix on Ctrl-C.
    Base.exit_on_sigint(false)
    if 1 <= length(ARGS) <= 2
        # Short form: run the two per-clone NB2 fits, each in its own checkpoint.
        dataset = Symbol(ARGS[1])
        nSim = length(ARGS) == 2 ? parse(Int, ARGS[2]) : 1999
        for fitting in (:rate_dispersion_clipped, :joint_mle)
            CNAAnalysis.runCalibration(dataset; model=:nb2, fitting, nSim)
        end
    elseif 3 <= length(ARGS) <= 5
        dataset, model, fitting = Symbol.(ARGS[1:3])
        nSim = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 1999
        background = length(ARGS) == 5 ? Symbol(ARGS[5]) : :clone
        @info "Selected calibration" dataset model fitting background nSim threads=Threads.nthreads()
        CNAAnalysis.runCalibration(dataset; model, fitting, background, nSim)
    else
        throw(ArgumentError("usage: runCNACalibration.jl DATASET [NSIM], or DATASET MODEL FITTING [NSIM] [BACKGROUND]"))
    end
    println("Completed calibration at ", now())
end
