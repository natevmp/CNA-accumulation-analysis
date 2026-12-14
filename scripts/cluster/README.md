# Run pooled NB2 calibration on Apocrita

**On the Mac**, from the MollyData root:

```bash
scripts/cluster/sync-workspace.sh push
ssh ahw774@login.hpc.qmul.ac.uk
```

**On Apocrita**, prepare the Julia environment once (also repeat after dependency changes):

```bash
cd /data/home/ahw774/MollyData
salloc --ntasks=1 --cpus-per-task=4 --mem=8G --time=02:00:00
# In the interactive compute session:
cd /data/home/ahw774/MollyData
"$HOME/software/julia-1.12.5/bin/julia" --version
"$HOME/software/julia-1.12.5/bin/julia" --project=. --startup-file=no -e 'using Pkg; Pkg.instantiate()'
exit
```

The batch job uses the same Julia 1.12.5 executable in your cluster home directory. No module load or `PATH` change is needed. If you move the installation, export `JULIA_BIN` with the new executable path before submitting.

**Submit from the login node** after setup:

```bash
cd /data/home/ahw774/MollyData
sbatch scripts/cluster/calibrate.sbatch human
squeue -u ahw774
```

Each task runs the existing Julia calibration CLI with `background=cell_line`, 1,999 replicates, and one thread per allocated CPU. It writes a checkpoint and score CSV, not plots. Default: one task per selection, four CPUs and 8 GiB per task, 12 hours, `compute` partition, default Slurm account. Override resource requests with `sbatch` options. Logs go in the project root as `slurm-molly-nb2-<array-job>_<task>.out`.

| Array index | Dataset | Fit |
|---|---|---|
| 0, 1, 2 | unique, subclonal, ancestral, respectively | Rate + dispersion clipped |
| 3, 4, 5 | unique, subclonal, ancestral, respectively | Joint MLE |

Choose `human` or `mouse` for both submission and retrieval. Mouse pools are separate for each treatment within a cell line. For clipped only: `sbatch --array=0-2 scripts/cluster/calibrate.sbatch mouse`. For a pilot: `sbatch --array=0 scripts/cluster/calibrate.sbatch mouse 99`. After it finishes, submit the full array for that source to extend the pilot to 1,999. Resubmit timed-out tasks by index to resume their saved progress; do not reduce the budget below a stored completed count. Do not change the workspace, launch another writer, or restart the same selection while retrieving it. The batch script uses `flock` on the shared filesystem to reject overlapping submissions for the same selection.

**Back on the Mac**, after the desired tasks finish:

```bash
scripts/cluster/sync-workspace.sh pull-results human
```

This restores each finished checkpoint and its CSV under `Figures/<source>/<dataset>/ChromosomeCalibration/fit_v2/cell_line/<configuration>/`. To read these pooled results locally, pass the matching `source` (`:human` or `:mouse`), `background=:cell_line`, `bootstrapped=true`, and the completed `nSim` budget to `CNAAnalysis.analyseCNA`. The default background is per clone, not pooled.

**Sync policy:** `push` skips rendered figures anywhere in the workspace (PDF, PNG, SVG, EPS, JPEG, TIFF, GIF, and WebP), including reference plots in `Data/`. It still updates code and inputs and seeds missing results, including calibration CSVs and checkpoints under `Figures/`, without overwriting existing remote results. Do not push while jobs are queued or running. `pull-results` retrieves only the result pairs marked complete by this array; interrupted jobs stay on the cluster for resumption. Pulling can replace a different local result at the same path, backing up the previous file under `.cluster-backups/`. Neither direction deletes files at the other end. Add `--dry-run` to either command for a preview (an SSH connection is still required). Authentication is handled by SSH, not by these scripts.

QMUL references: [logging in](https://docs.hpc.qmul.ac.uk/intro/login/), [transferring files](https://docs.hpc.qmul.ac.uk/storage/movingdata/), [Slurm arrays](https://docs.hpc.qmul.ac.uk/using/arrays/), and [usage policy](https://docs.hpc.qmul.ac.uk/intro/usage_policy/).
