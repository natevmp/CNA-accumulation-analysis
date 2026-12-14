#!/bin/bash
#SBATCH --job-name=molly-nb2
#SBATCH --partition=compute
#SBATCH --chdir=/data/home/ahw774/MollyData
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --array=0-5
#SBATCH --output=slurm-%x-%A_%a.out

# Tasks 0–2: clipped; tasks 3–5: MLE. Submit from the cluster project root.
set -euo pipefail
cd /data/home/ahw774/MollyData
task=${SLURM_ARRAY_TASK_ID:?Submit with sbatch as an array}
source=${1-}
nsim=${2-1999}
if [[ $# -gt 2 || ! $source =~ ^(human|mouse)$ || ! $task =~ ^[0-5]$ || ! $nsim =~ ^[1-9][0-9]*$ ]]; then
    echo "Expected array index 0–5 and arguments: human|mouse [NSIM]." >&2
    exit 2
fi

datasets=(unique subclonal ancestral)
dataset=${datasets[task % 3]}
if (( task < 3 )); then
    fitting=rate_dispersion_clipped
    configuration=nb2
else
    fitting=joint_mle
    configuration=nb2_mle
fi

julia_bin=${JULIA_BIN:-"$HOME/software/julia-1.12.5/bin/julia"}
export OPENBLAS_NUM_THREADS=1 JULIA_PKG_PRECOMPILE_AUTO=0
"$julia_bin" --project=. --startup-file=no -e \
    'VERSION == v"1.12.5" || error("MollyData expects Julia 1.12.5; found $VERSION. Set JULIA_BIN before submitting.")'
output="Figures/$source/$dataset/ChromosomeCalibration/fit_v2/cell_line/$configuration"
mkdir -p "$output"
exec 9>"$output/.slurm.lock"
flock -n 9 || { echo "Calibration already running for $dataset/$configuration" >&2; exit 1; }
rm -f "$output/.slurm-complete"

echo "Calibrating $source / $dataset / $fitting / cell_line with $nsim replicates"
"$julia_bin" --project=. --startup-file=no --threads="${SLURM_CPUS_PER_TASK:?}" \
    scripts/user-facing/runCNACalibration.jl "$source" "$dataset" nb2 "$fitting" "$nsim" cell_line
test -s "$output/checkpoint.bin" && test -s "$output/ChromosomeCalibration.csv" || {
    echo "Missing calibration outputs in $output" >&2; exit 1;
}
touch "$output/.slurm-complete"
