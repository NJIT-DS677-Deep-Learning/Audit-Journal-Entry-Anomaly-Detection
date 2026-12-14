#!/bin/bash -l
# Wulver batch job for the perturbation study (component D): fiscal year shift probe.
# Job array of 10 tasks = 2 conditions x 5 seeds, one configuration per task, plus the
# rule baseline in task 0. Results go to experiments/results/perturbation/, logs to
# experiments/wulver/logs/. Summarize afterwards with:
#   python experiments/summarize_perturbation.py
#
# Submit from the project folder:   sbatch experiments/wulver/perturb_fy.sbatch
#SBATCH --job-name=jet_perturb_fy
#SBATCH --output=experiments/wulver/logs/%x.%A_%a.out
#SBATCH --error=experiments/wulver/logs/%x.%A_%a.err
#SBATCH --partition=course
#SBATCH --qos=course
#SBATCH --account=2026-fall-ds-677-ikoutis-mr2262
#SBATCH --time=00:30:00
#SBATCH --ntasks=4
#SBATCH --mem=8G
#SBATCH --array=0-9

ENV_PATH=/course/2026/fall/ds/677/ikoutis/mr2262/envs/ds677

module load Miniforge3
source $(conda info --base)/etc/profile.d/conda.sh
conda activate "$ENV_PATH"

CONDITIONS=(in_period shifted)
COND=${CONDITIONS[$((SLURM_ARRAY_TASK_ID % 2))]}
SEED=$((SLURM_ARRAY_TASK_ID / 2))
echo "Task ${SLURM_ARRAY_TASK_ID}: condition ${COND}, seed ${SEED}, node $(hostname), $(date)"
python experiments/perturb_fy.py --condition "${COND}" --seed "${SEED}" --epochs 30
if [ "${SLURM_ARRAY_TASK_ID}" -eq 0 ]; then
  python experiments/perturb_fy.py --condition rules
fi
echo "Finished $(date)"
