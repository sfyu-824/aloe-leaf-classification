"""消融实验入口：在 MobileNetV3-Small 单骨干上控制变量。

用法：
    python ablation.py --group G1
    python ablation.py --group G3

结果输出到 output/ablation/{组名}.json，权重输出到 output/weights/。
"""
import argparse
import json
import os

import torch

import config
from config import CONFIG, DEVICE, NUM_CLASSES, DATA_DIR, OUTPUT_DIR
from utils.preprocess import build_dataloaders
from models.mobilenetv3_base import get_mobilenetv3_base
from models.mobilenetv3_eca import get_mobilenetv3_eca
from main import make_criterion, run_training, evaluate_and_summarize

ABLATION_DIR = os.path.join(OUTPUT_DIR, "ablation")

# 每组：(模型构建函数, 是否开启类别均衡, 冻结预热轮数)
# 类别均衡 = 加权交叉熵 + WeightedRandomSampler 过采样（二者同步开关）
GROUPS = {
    "G1": (get_mobilenetv3_base, False, 0),
    "G2": (get_mobilenetv3_base, True, 0),
    "G3": (get_mobilenetv3_eca, False, 0),
    "G4": (get_mobilenetv3_eca, True, 0),
    "G5": (get_mobilenetv3_eca, True, 5),
}


def main():
    parser = argparse.ArgumentParser(description="单骨干消融实验")
    parser.add_argument("--group", required=True, choices=sorted(GROUPS))
    args = parser.parse_args()

    builder, use_balance, warmup = GROUPS[args.group]
    model_name = ("mobilenetv3_base"
                  if builder is get_mobilenetv3_base else "mobilenetv3_eca")

    # 运行时覆盖全局配置（main/preprocess 读的是同一个 CONFIG dict）
    CONFIG["use_weighted_loss"] = use_balance
    CONFIG["use_oversampling"] = use_balance
    CONFIG["warmup_epochs"] = warmup

    os.makedirs(ABLATION_DIR, exist_ok=True)

    train_loader, val_loader, test_loader, _, class_counts = \
        build_dataloaders(DATA_DIR, CONFIG["batch_size"])
    criterion = make_criterion(class_counts)
    model = builder(NUM_CLASSES)

    weight_path, best_val = run_training(
        model, model_name, train_loader, val_loader, criterion, tag=args.group
    )
    model.load_state_dict(torch.load(weight_path, map_location=DEVICE))

    summary = {}
    evaluate_and_summarize(
        model, model_name, test_loader, summary,
        save_gradcam=False, tag=args.group,
    )
    key = f"{model_name}_{args.group}"
    summary[key]["val_acc"] = best_val
    summary[key]["use_balance"] = use_balance
    summary[key]["warmup_epochs"] = warmup

    out_path = os.path.join(ABLATION_DIR, f"{args.group}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[{args.group}] 结果已保存：{out_path}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
