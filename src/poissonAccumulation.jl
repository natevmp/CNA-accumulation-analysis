# @h1 Conditional Poisson accumulation ======================

using Random: MersenneTwister, rand!
using SHA: sha256
using Statistics: quantile!

const accumulationRevision = 2

# @h2 Test one clone -----------------------------------------

function poissonAllocationTest(rng, count_chr, length_chr, nSim)
    n = sum(count_chr)
    probability_chr = length_chr ./ sum(length_chr)
    expected_chr = n .* probability_chr
    if iszero(n)
        summary = (; CNA_total=n, chi2=missing, simulated_lower=missing,
                   simulated_median=missing, simulated_upper=missing, p_lower=missing,
                   p_upper=missing, pvalue=missing)
        return (; summary, expected_chr, contribution_chr=fill(missing, length(count_chr)))
    end

    contribution(count, expected) = abs2(count - expected) / expected
    contribution_chr = contribution.(count_chr, expected_chr)
    chi2 = sum(contribution_chr)

    allocation = Multinomial(n, probability_chr)
    draw_chr = zeros(Int, length(count_chr))
    statistic_sid = Vector{Float64}(undef, nSim)
    nLower = nUpper = 0
    tolerance = 32 * eps(max(Float64(n), chi2))
    for sid in eachindex(statistic_sid)
        rand!(rng, allocation, draw_chr)
        statistic = sum(contribution(draw_chr[i], expected_chr[i]) for i in eachindex(draw_chr))
        statistic_sid[sid] = statistic
        if abs(statistic - chi2) <= tolerance
            # At fixed N, X² = (sum(lengths)/N) * sum(count²/length) - N.
            # Resolve close scores exactly rather than breaking or inventing ties by rounding.
            difference = sum(((big(draw_chr[i])^2 - big(count_chr[i])^2) / Rational{BigInt}(length_chr[i])
                              for i in eachindex(draw_chr) if draw_chr[i] != count_chr[i]); init=0)
            nLower += difference <= 0
            nUpper += difference >= 0
        else
            nLower += statistic < chi2
            nUpper += statistic > chi2
        end
    end
    lower = (1 + nLower) / (nSim + 1)
    upper = (1 + nUpper) / (nSim + 1)
    lo, mid, hi = quantile!(statistic_sid, [0.025, 0.5, 0.975])
    summary = (; CNA_total=n, chi2, simulated_lower=lo, simulated_median=mid,
               simulated_upper=hi, p_lower=lower, p_upper=upper, pvalue=min(1.0, 2 * min(lower, upper)))
    return (; summary, expected_chr, contribution_chr)
end

# @h2 Analyse a dataset in memory ----------------------------

"""
    analysePoissonAccumulation(df; source=:human, dataset, nSim=9_999, seed=2026) -> NamedTuple

Test the allocation of CNA counts to chromosomes within each `(cell_line, cell_population)`,
conditional on its total. Supply one row per chromosome, including zero counts.
Require chr1–chr22 and chrX for human, chr1–chr19 and chrX for mouse.
Mouse clones with different treatments are distinct even when population labels agree.
No rate is fitted and the input table is unchanged. Replicates use the supplied chromosome
lengths and a local RNG in input group order. Returns `(chromosomes, clones, settings)`;
`clones.chi2` sums the `chromosomes.chi2_contribution` values for each tested clone.
`clones.pvalue` is two-sided and unadjusted. All-zero clones retain their chromosome
rows and zero expectations, but their statistic and tail probabilities are `missing`.
"""
function analysePoissonAccumulation(df::AbstractDataFrame; source::Symbol=:human, dataset::Symbol,
                                    nSim::Int=9_999, seed::Int=2026)
    nSim > 0 || throw(ArgumentError("nSim must be positive"))
    config = checkSource(source, df)
    cloneKey_id = CNABackgrounds.backgroundKeys(:clone, df)
    dfChrom = select(df, cloneKey_id..., :chrom, :chrom_size, :total)
    all(>(0), dfChrom.chrom_size) || throw(ArgumentError("chromosome lengths must be positive"))
    all(n -> n isa Integer && n >= 0, dfChrom.total) || throw(ArgumentError("CNA counts must be nonnegative integers"))
    dfChrom[!, :source] = fill(source, nrow(dfChrom))
    dfChrom[!, :dataset] = fill(dataset, nrow(dfChrom))
    dfChrom[!, :expected] = zeros(nrow(dfChrom))
    dfChrom[!, :chi2_contribution] = Vector{Union{Missing,Float64}}(missing, nrow(dfChrom))

    rng = MersenneTwister(seed)
    summary_cid = NamedTuple[]
    requiredChromosomes = Set(config.chromosomes)
    for dfClone in groupby(dfChrom, cloneKey_id; sort=false)
        allunique(dfClone.chrom) || throw(ArgumentError("duplicate chromosome in a clone"))
        if hasproperty(config.files, dataset) && Set(Symbol.(dfClone.chrom)) != requiredChromosomes
            throw(ArgumentError("each $source clone must contain every autosome and chrX"))
        end
        test = poissonAllocationTest(rng, dfClone.total, dfClone.chrom_size, nSim)
        dfClone.expected .= test.expected_chr
        dfClone.chi2_contribution .= test.contribution_chr
        push!(summary_cid, (; source, dataset, (key => dfClone[1, key] for key in cloneKey_id)...,
                             test.summary...))
    end
    settings = (; method=:conditional_poisson_chi2, methodRevision=accumulationRevision,
                 source, assembly=config.assembly, dataset, nSim, seed)
    return (; chromosomes=dfChrom, clones=DataFrame(summary_cid), settings)
end

# @h2 Reuse a completed dataset ------------------------------

"""
    loadOrRunPoissonAccumulation(dataset; source=:human, nSim=9_999, seed=2026, root=projectRoot) -> NamedTuple

Load the matching result under `Data/Results/<source>/<dataset>/PoissonAccumulation`, or analyse
and save it there. The cache key includes both input file contents, the method revision,
the simulation budget and seed. Plotting choices do not affect reuse. Run one writer
at a time for a given cache key.
"""
function loadOrRunPoissonAccumulation(dataset::Symbol; source::Symbol=:human, nSim::Int=9_999,
                                      seed::Int=2026, root=projectRoot)
    dataDir = joinpath(root, "Data")
    countsPath, sizesPath = inputPaths(source, dataset, dataDir)
    counts_byte = read(countsPath)
    sizes_byte = read(sizesPath)
    inputFingerprint = bytes2hex(sha256(vcat(sha256(counts_byte), sha256(sizes_byte))))
    name = "v$(accumulationRevision)_B$(nSim)_seed$(seed)_$(inputFingerprint).jld2"
    path = joinpath(dataDir, "Results", String(source), String(dataset), "PoissonAccumulation", name)
    if isfile(path)
        result = loadCNAResults(path)
        @info "Loaded saved Poisson accumulation test" path
        return result
    end

    df = readCNATables(counts_byte, sizes_byte)
    result = analysePoissonAccumulation(df; source, dataset, nSim, seed)
    result = (; result..., settings=(; result.settings..., inputFingerprint))
    saveCNAResults(result; path)
    @info "Computed and saved Poisson accumulation test" path
    return result
end
