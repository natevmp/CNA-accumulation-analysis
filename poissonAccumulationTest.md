# Does CNA accumulation fit a length-dependent Poisson model?

For each clone (`cell_line`, `cell_population` in humans; `cell_line`, `treatment`, `cell_population` in mice) in each dataset, ask: **given its total number of CNAs, are its chromosome counts unusually far from, or unusually close to, their length-based expectations?**

**Null model.** The `total` count $Y_i$ on chromosome $i$ is independently Poisson with mean $\lambda l_i$, where $l_i$ is its length in base pairs and $\lambda$ is the clone-specific rate. Conditional on the observed total $N=\sum_i Y_i$, the counts across the autosomes and chrX (23 chromosomes with hg38 lengths for humans, 20 with mm39 lengths for mice) are multinomial with probabilities $p_i=l_i/\sum_j l_j$. Conditioning removes the unknown rate: the expected count on chromosome $i$ is $E_i=Np_i$.

**Proposed test (one per clone):**

1. Measure the observed discrepancy using the χ² statistic, $\chi^2=\sum_i (Y_i-E_i)^2/E_i$. The clone table stores the sum as `chi2`, and the chromosome table stores each term as `chi2_contribution`. Both excesses and deficits contribute without cancelling. If $N=0$, report the clone as uninformative rather than testing it.
2. Simulate $B=9{,}999$ multinomial allocations using the same $N$ and chromosome probabilities. Compute the same statistic for each. Use these simulations rather than the asymptotic chi-square distribution because some expected counts may be small.
3. Count simulated statistics **at or below** the observed value ($n_{\rm lower}$) and **at or above** it ($n_{\rm upper}$), including ties in each tail. For each tail use $p=(1+n)/(B+1)$. Use the prespecified two-sided p-value $\min(1,\,2\min(p_{\rm lower},p_{\rm upper}))$.

**Reporting and interpretation.** Report the clone total, observed statistic, and both tail probabilities alongside the two-sided p-value. An unusually high statistic means the allocation departs more from the length-based expectations than predicted; an unusually low one means it follows those expectations more closely than predicted. Plot observed and expected counts by chromosome to show what drives the result. This tests allocation **within** a clone, not whether total CNA burden varies as a Poisson variable **between** clones.
