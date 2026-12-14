#!/bin/bash -l
# Wulver batch job: train the embedding autoencoder once per random seed (job array).
# One configuration per array task; collect results afterwards with experiments/summarize.py.
# Follows the course "Wulver HPC Cluster Guidelines" page.
#
# Before submitting, edit --account and ENV_PATH exactly as in hello_test.sbatch,
# and make sure data/raw/journal_entries_4203.csv is uploaded (it is not in git).
#
# Submit from the project folder:   sbatch experiments/wulver/ae_seeds.sbatch
#SBATCH --job-name=jet_ae_seeds
#SBATCH --output=experiments/wulver/logs/%x.%A_%a.out
#SBATCH --error=experiments/wulver/logs/%x.%A_%a.err
#SBATCH --partition=course
#SBATCH --qos=course
#SBATCH --account=2026-fall-ds-677-ikoutis-mr2262
#SBATCH --time=01:00:00
#SBATCH --ntasks=4
#SBATCH --mem=8G
#SBATCH --array=0-4

ENV_PATH=/course/2026/fall/ds/677/ikoutis/mr2262/envs/ds677

module load Miniforge3
source $(conda info --base)/etc/profile.d/conda.sh
conda activate "$ENV_PATH"

SEED=${SLURM_ARRAY_TASK_ID}
echo "Seed ${SEED} on $(hostname) at $(date)"
python experiments/run.py --method ae_emb --seed "${SEED}" --epochs 30
