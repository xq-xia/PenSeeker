#!/bin/bash
#SBATCH -o /gpfs/hpc/home/lijc/xiaxq/partOut/train_v8_5_fold.out
#SBATCH --partition=GPU2
#SBATCH --qos=high
#SBATCH -J TRAIN_V8_5FOLD
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

set -e
set +u
source /gpfs/hpc/home/lijc/xiaxq/anaconda3/etc/profile.d/conda.sh
conda activate /gpfs/hpc/home/lijc/xiaxq/anaconda3/envs/penseeker
set -u

cd /gpfs/hpc/home/lijc/xiaxq/ASDSeeker/

export V8_DATA_LAYOUT=cluster
ARM=${1:-all}
LIMIT=${2:-0}
OUT=${3:-src/model/train_v8_5_fold/results_v8_5fold_${LIMIT}_${ARM}}

python -u -m src.model.train_v8_5_fold.train_v8_5_fold \
    --variant-dir /gpfs/hpc/home/lijc/xiaxq/ASDSeeker/variant/var_text_AF_0.001_512/ \
    --registration /gpfs/hpc/home/public/otherdata/ASD/SFARI/Phenotype/SPARK_Phenotype_V15/individuals_registration-2025-03-31.csv \
    --limit "$LIMIT" \
    --folds 5 \
    --model-seeds 42 \
    --batch-size 128 \
    --arm "$ARM" \
    --epochs 40 \
    --patience 5 \
    --lr 0.0007 \
    --device cuda \
    --models gat \
    --out "$OUT"
