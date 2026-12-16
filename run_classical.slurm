#!/bin/bash
# slurm helper file assisted by ai
#SBATCH --job-name=classical         # job name
#SBATCH --nodes=1                    # one node
#SBATCH --ntasks=1                   # one task
#SBATCH --cpus-per-task=8            # cpu cores for rf and knn
#SBATCH --mem=32G                    # memory, features are ~1gb
#SBATCH --time=01:00:00              # time limit
#SBATCH --output=%x-%j.out           # log file
#SBATCH --mail-type=end,fail         # email when done or failed
##SBATCH --mail-user=<YourNetID>@princeton.edu   # add netid to get emails
# no gpu needed

# run from the folder with features/ and classical_adroit.py
#     sbatch run_classical.slurm                  # 40k subsample of train
#     sbatch run_classical.slurm --max-train 0    # full train set, needs more time
# args go to classical_adroit.py (--max-train, --features, --seed)

set -eo pipefail

# env setup same as run_project.slurm
module purge
module load anaconda3/2025.6
eval "$(conda shell.bash hook)"
conda activate ishihara-env

cd "$SLURM_SUBMIT_DIR"

# run classical models
echo "job $SLURM_JOB_ID on $(hostname), started $(date)"
python classical_adroit.py "$@"
echo "finished $(date); output files:"
ls -1 classical_results_$SLURM_JOB_ID.csv
