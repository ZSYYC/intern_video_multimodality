#!/bin/bash

# ======== 环境配置 ========
export MASTER_PORT=$((12000 + RANDOM % 20000))  # 随机端口避免冲突
export OMP_NUM_THREADS=1

echo "PYTHONPATH: ${PYTHONPATH}"
which_python=$(which python)
echo "which python: ${which_python}"
export PYTHONPATH=${PYTHONPATH}:${which_python}
export PYTHONPATH=${PYTHONPATH}:.
echo "PYTHONPATH: ${PYTHONPATH}"
# ======== 训练参数设置 ========
NUM_GPUS=2          # 请根据你的机器设置实际可用的GPU数量
NNODES=1
NODE_RANK=0
MASTER_ADDR=127.0.0.1  # 单机默认

JOB_NAME=$(basename $0)_$(date +"%Y%m%d_%H%M%S")
LOG_DIR="./logs/${JOB_NAME}"
OUTPUT_DIR="$(dirname $0)/$JOB_NAME"

# ======== 启动 torchrun ========
torchrun \
  --nproc_per_node=${NUM_GPUS} \
  --nnodes=${NNODES} \
  --node_rank=${NODE_RANK} \
  --master_addr=${MASTER_ADDR} \
  --master_port=${MASTER_PORT} \
  tasks/pretrain.py \
  $(dirname $0)/config_msrvtt.py \
  output_dir ${OUTPUT_DIR} \
    2>&1 | tee ${LOG_DIR}/train.log 
