#!/bin/bash
#SBATCH --job-name=burstccn_train
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:a100-pcie-80gb:1 
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/exafs1/well/costa/users/yoz757/burstccn/burstccn_autograd/logs/%x-%j.out
#SBATCH --error=/exafs1/well/costa/users/yoz757/burstccn/burstccn_autograd/logs/%x-%j.err

set -x 

module purge
# If your cluster requires CUDA modules, uncomment and pick a version that matches your PyTorch build:
# module load cuda/12.1

# Activate your venv
source /exafs1/well/costa/users/yoz757/burstccnvenv/bin/activate

# Good practice on HPC
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

# Optional: avoid WANDB permission/network issues
# export WANDB_MODE=offline

mkdir -p /exafs1/well/costa/users/yoz757/burstccn/burstccn_autograd/logs
cd /exafs1/well/costa/users/yoz757/burstccn/burstccn_autograd

export PRUNE_W=false
export PRUNE_Y=true
export PRUNE_Q=false

python train.py --config-name mnist_burstccn_dales_with_pruning \
  training.prune_epoch="${PRUNE_EPOCH}" \
  training.prune_proportion="${PRUNE_PROP}" \
  training.prune_W="${PRUNE_W}" \
  training.prune_Y="${PRUNE_Y}" \
  training.prune_Q="${PRUNE_Q}" \
  +run_name="${RUN_NAME}"


#python train.py --config-name mnist_burstccn_dales_with_pruning #training.seed=2

#set -x

#python train.py --config-name mnist_burstccn_dales_with_pruning \
#  "training.triggers[1].epoch=30" \
#  "training.triggers[1].proportion=0.3"





