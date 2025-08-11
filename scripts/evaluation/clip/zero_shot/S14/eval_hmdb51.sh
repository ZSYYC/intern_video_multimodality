#!/bin/bash
# chmod +x /root/InternVideo/InternVideo2/multi_modality/scripts/evaluation/clip/zero_shot/S14/eval_hmdb51.sh
# ./scripts/evaluation/clip/zero_shot/S14/eval_hmdb51.sh
# sed -i 's/\r$//' ./scripts/evaluation/clip/zero_shot/S14/eval_hmdb51.sh
# 设置必要的环境变量
export MASTER_PORT=$((12000 + RANDOM % 20000))
export OMP_NUM_THREADS=1

echo "PYTHONPATH: ${PYTHONPATH}"
which_python=$(which python)
echo "which python: ${which_python}"

export PYTHONPATH=${PYTHONPATH}:${which_python}
export PYTHONPATH=${PYTHONPATH}:.
echo "PYTHONPATH: ${PYTHONPATH}"

# 任务名称和输出目录
JOB_NAME='zs_hmdb51'
OUTPUT_DIR="$(dirname $0)/$JOB_NAME"
LOG_DIR="./logs/${JOB_NAME}"

# 资源配置
NUM_GPUS=2  # ✅ 根据你的机器调整，比如 4卡机器就填4

# 启动 torchrun
torchrun \
  --nnodes=1 \
  --nproc_per_node=${NUM_GPUS} \
  --rdzv_backend=c10d \
  --rdzv_endpoint=localhost:${MASTER_PORT} \
  tasks_clip/retrieval.py \
  $(dirname $0)/config_hmdb51.py \
  output_dir ${OUTPUT_DIR}