#!/bin/bash
# Run locally. SSH handles keys and any interactive password prompt.
set -euo pipefail
host=ahw774@login.hpc.qmul.ac.uk
remote=/data/home/ahw774/MollyData
cd "$(dirname "$0")/../.."
[[ -f Project.toml && -f Manifest.toml ]] || { echo "Not in MollyData" >&2; exit 1; }

usage() { echo "Usage: $0 {push|pull-results human|pull-results mouse} [--dry-run]" >&2; exit 2; }
action=${1-}
if [[ $action == pull-results ]]; then
    source=${2-}
    [[ $source == human || $source == mouse ]] || usage
    shift
fi
[[ $# -ge 1 && $# -le 2 ]] || usage
options=(-a -i -e ssh)
if [[ $# == 2 ]]; then
    [[ $2 == --dry-run ]] || usage
    options+=(--dry-run)
fi

case $action in
    push)
        # Code/inputs are local-authoritative. Never delete remote-only files.
        excludes=(--exclude='.DS_Store' --exclude='.git/' --exclude='*.tmp'
                  --exclude='.slurm-*' --exclude='.slurm.lock' --exclude='/slurm-*.out'
                  --exclude='/.cluster-backups/')
        # Skip rendered figures anywhere, but keep the calibration data under Figures/.
        excludes+=(--exclude='*.[pP][dD][fF]' --exclude='*.[pP][nN][gG]'
                   --exclude='*.[sS][vV][gG]' --exclude='*.[eE][pP][sS]'
                   --exclude='*.[jJ][pP][gG]' --exclude='*.[jJ][pP][eE][gG]'
                   --exclude='*.[tT][iI][fF]' --exclude='*.[tT][iI][fF][fF]'
                   --exclude='*.[gG][iI][fF]' --exclude='*.[wW][eE][bB][pP]')
        rsync "${options[@]}" "${excludes[@]}" --exclude='/Figures/' --exclude='/Data/Results/' \
            ./ "$host:$remote/"
        # Seed small outputs on first deployment, but never replace remote work on updates.
        outputs=()
        for dir in Figures Data/Results; do
            if [[ -d $dir ]]; then outputs+=("./$dir"); fi
        done
        if (( ${#outputs[@]} )); then
            rsync "${options[@]}" "${excludes[@]}" --ignore-existing --relative \
                "${outputs[@]}" "$host:$remote/"
        fi
        ;;
    pull-results)
        # Only retrieve checkpoint/CSV pairs published by successful array tasks.
        files=$(ssh "$host" bash -s -- "$remote" "$source" <<'REMOTE'
set -euo pipefail
cd "$1"
source=$2
for dataset in unique subclonal ancestral; do
    for config in nb2 nb2_mle; do
        dir="Figures/$source/$dataset/ChromosomeCalibration/fit_v2/cell_line/$config"
        marker="$dir/.slurm-complete"
        if [[ -f $marker && -s $dir/checkpoint.bin && -s $dir/ChromosomeCalibration.csv &&
              ! $dir/checkpoint.bin -nt $marker && ! $dir/ChromosomeCalibration.csv -nt $marker ]]; then
            printf '%s\n' "$dir/checkpoint.bin" "$dir/ChromosomeCalibration.csv"
        fi
    done
done
REMOTE
)
        [[ -n $files ]] || { echo "No completed calibration pairs to retrieve."; exit 0; }
        # Preserve the displaced local copy if a completed cluster result has changed.
        backups=".cluster-backups/$(date -u +%Y%m%dT%H%M%SZ)-$$"
        printf '%s\n' "$files" | rsync "${options[@]}" --checksum --backup --backup-dir="$backups" \
            --files-from=- "$host:$remote/" ./
        ;;
    *) usage ;;
esac
