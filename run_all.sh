#!/bin/bash
# 一键完成主对比实验 + 消融实验（方案 B）
#
# 训练构成（共 7 次训练，G2/G5 复用主实验权重、不重训）：
#   主对比 main.py：ResNet50 / EfficientNet-B0 / MobileNetV3-Small(base) / MobileNetV3-ECA
#   消融补跑：G1（base 无均衡）、G3（仅 ECA）、G4（ECA + 均衡）
#   消融导出：G2（base + 均衡）、G5（ECA + 均衡 + 预热）复用 main.py 权重评估
#
# 用法：bash run_all.sh

set -e

echo "========== [1/3] 主对比实验（4 个模型） =========="
python main.py

echo "========== [2/3] 消融补跑 G1 / G3 / G4 =========="
for g in G1 G3 G4; do
    echo "----- 消融 $g -----"
    python ablation.py --group "$g"
done

echo "========== [3/3] 复用主实验权重导出 G2 / G5（不重训） =========="
python export_ablation.py

echo "========== 全部完成 =========="
echo "消融结果：output/ablation/G1~G5.json"
echo "模型权重：output/weights/ ；图表：output/figures/"
