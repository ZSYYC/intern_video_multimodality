#!/bin/bash
# 随机选择一个可用的主端口
export MASTER_PORT=$((12000 + $RANDOM % 20000))
export MASTER_ADDR=$(hostname -I | awk '{print $1}')
export OMP_NUM_THREADS=1

echo "PYTHONPATH: ${PYTHONPATH}"
which_python=$(which python)
echo "which python: ${which_python}"
export PYTHONPATH=${PYTHONPATH}:${which_python}
export PYTHONPATH=${PYTHONPATH}:.
echo "PYTHONPATH: ${PYTHONPATH}"

JOB_NAME=$(basename $0)_$(date +"%Y%m%d_%H%M%S")
OUTPUT_DIR="$(dirname $0)/$JOB_NAME"
LOG_DIR="./logs/${JOB_NAME}"
NNODE=1
NUM_GPUS=2
NUM_CPU=2

# 创建输出目录
mkdir -p ${OUTPUT_DIR}
mkdir -p ${LOG_DIR}

# 使用torchrun替代srun进行单机多卡训练
torchrun --nnodes=${NNODE} \
    --nproc_per_node=${NUM_GPUS} \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    tasks_clip/pretrain.py \
    $(dirname $0)/config.py \
    output_dir ${OUTPUT_DIR} \
    2>&1 | tee ${LOG_DIR}/train.log