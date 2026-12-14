#!/bin/bash -l
# Wulver exploration test job (Milestone 2): proves the environment works in batch mode.
# Follows the course "Wulver HPC Cluster Guidelines" page (Miniforge3, prefix env, course partition).
#
# Before submitting, edit two things:
#   1. --account below: your exact DS 677 account. Find it on Wulver with
#        sacctmgr show assoc user=$USER format=account%60
#   2. ENV_PATH below: the ds677 environment you built in your course directory.
#
# Submit from the project folder:   sbatch experiments/wulver/hello_test.sbatch
# Check it:                          squeue -u $USER
# Read the output:                   cat experiments/wulver/logs/hello_test.<jobid>.out
#SBATCH --job-name=hello_test
#SBATCH --output=experiments/wulver/logs/%x.%j.out
#SBATCH --error=experiments/wulver/logs/%x.%j.err
#SBATCH --partition=course
#SBATCH --qos=course
#SBATCH --account=2026-fall-ds-677-ikoutis-mr2262
#SBATCH --time=00:10:00
#SBATCH --ntasks=2
#SBATCH --mem=4G

ENV_PATH=/course/2026/fall/ds/677/ikoutis/mr2262/envs/ds677

module load Miniforge3
source $(conda info --base)/etc/profile.d/conda.sh
conda activate "$ENV_PATH"

echo "Job ${SLURM_JOB_ID} on $(hostname) at $(date)"
python -c "import sys, torch, pandas; print('Python', sys.version.split()[0], '| torch', torch.__version__, '| pandas', pandas.__version__)"
python experiments/run.py --method rules_amount
echo "Finished at $(date)"
