#!/bin/bash

export CUDA_VISIBLE_DEVICES=0
model_name=FAIR_model3

# 最大组合次数
max_combinations=100

combo_count=0
while IFS= read -r combo; do
    ((combo_count++))
    if (( combo_count > max_combinations )); then
        echo "已达到最大组合数 $max_combinations，停止。"
        break
    fi

    echo "============================"
    echo "正在训练组合 #$combo_count: [$combo]"
    echo "============================"

    # 直接训练（无交叉验证）
    python3 main_wo_kappa.py \
      --model "$model_name" \
      --batch_size 64 \
      --epochs 20 \
      --depth 8 \
      --heads 8 \
      --dim_head 32 \
      --dim 256 \
      --mlp_dim 256 \
      --out_dim 4 \
      --lr 0.0002 \
      --weight_decay 0.0001 \
      --optimizer "Adam" \
      --scheduler "ReduceLROnPlateau" \
      --phase "train" \
      --traditional_f_pos "$combo"

done < <(python3 - <<'EOF'
import itertools
features = [1,2,3,4,5,6,7,8,9,10]
min_k, max_k = 5, 7
for k in range(min_k, max_k+1):
    for combo in itertools.combinations(features, k):
        print(','.join(map(str, combo)))
EOF
)
