"""仅评估脚本：加载已保存的模型权重，重新生成混淆矩阵与指标，不重新训练。

用法：
    python eval_only.py                    # 评估主实验 4 个模型
    python eval_only.py --groups G1 G3 G4  # 评估指定消融组
    python eval_only.py --all              # 主实验 + 全部消融组

说明：
    - 权重读取自 output/weights/，缺失的模型会自动跳过；
    - 混淆矩阵使用英文类别名（ENGLISH_CLASS_NAMES），避免中文字体缺失乱码；
    - 指标汇总写入 output/eval_summary.json。
"""
import argparse
import json
import os

import torch

from config import (
    DATA_DIR, WEIGHT_DIR, FIGURE_DIR, OUTPUT_DIR,
    NUM_CLASSES, ENGLISH_CLASS_NAMES, CONFIG, DEVICE,
)
from utils.preprocess import build_dataloaders
from utils.visualize import compute_metrics, plot_confusion_matrix
from models.resnet50 import get_resnet50
from models.efficientnet_b0 import get_efficientnet_b0
from models.mobilenetv3_base import get_mobilenetv3_base
from models.mobilenetv3_eca import get_mobilenetv3_eca
from main import MODEL_LIST, count_parameters, collect_predictions

# 消融组 -> (模型名, 构建函数)
ABLATION_MODELS = {
    "G1": ("mobilenetv3_base", get_mobilenetv3_base),
    "G2": ("mobilenetv3_base", get_mobilenetv3_base),
    "G3": ("mobilenetv3_eca", get_mobilenetv3_eca),
    "G4": ("mobilenetv3_eca", get_mobilenetv3_eca),
    "G5": ("mobilenetv3_eca", get_mobilenetv3_eca),
}


def evaluate_one(model_name, builder, weight_path, test_loader, key, tag=None):
    model = builder(NUM_CLASSES, pretrained=False)
    model.load_state_dict(torch.load(weight_path, map_location=DEVICE))
    model.to(DEVICE).eval()

    y_true, y_pred = collect_predictions(model, test_loader)
    metric = compute_metrics(y_true, y_pred)
    metric["params"] = count_parameters(model)

    cm_name = (f"{model_name}_{tag}_confusion_matrix.png"
               if tag else f"{model_name}_confusion_matrix.png")
    plot_confusion_matrix(
        y_true, y_pred, ENGLISH_CLASS_NAMES,
        os.path.join(FIGURE_DIR, cm_name),
    )
    print(f"{key}: Acc {metric['accuracy']:.4f} | "
          f"Macro-F1 {metric['macro_f1']:.4f} | "
          f"参数 {metric['params'] / 1e6:.2f}M -> {cm_name}")
    return metric


def main():
    parser = argparse.ArgumentParser(description="仅评估已保存权重，重新生成混淆矩阵")
    parser.add_argument(
        "--groups", nargs="+", choices=sorted(ABLATION_MODELS), default=None,
        help="要评估的消融组，例如 --groups G1 G3 G4",
    )
    parser.add_argument("--all", action="store_true", help="评估主实验 + 全部消融组")
    args = parser.parse_args()

    _, _, test_loader, _, _ = build_dataloaders(DATA_DIR, CONFIG["batch_size"])
    summary = {}

    # 1) 主实验 4 个模型（无参数 / --all 时执行）
    if args.groups is None or args.all:
        for model_name, builder in MODEL_LIST:
            weight_path = os.path.join(WEIGHT_DIR, f"{model_name}.pth")
            if not os.path.exists(weight_path):
                print(f"[跳过] 未找到权重：{weight_path}")
                continue
            summary[model_name] = evaluate_one(
                model_name, builder, weight_path, test_loader, model_name,
            )

    # 2) 消融组（指定 --groups / --all 时执行）
    groups = args.groups if args.groups is not None else []
    if args.all:
        groups = sorted(ABLATION_MODELS)
    for tag in groups:
        model_name, builder = ABLATION_MODELS[tag]
        weight_path = os.path.join(WEIGHT_DIR, f"{model_name}_{tag}.pth")
        if not os.path.exists(weight_path):
            print(f"[跳过] 未找到权重：{weight_path}")
            continue
        summary[f"{model_name}_{tag}"] = evaluate_one(
            model_name, builder, weight_path, test_loader,
            f"{model_name}_{tag}", tag=tag,
        )

    out_path = os.path.join(OUTPUT_DIR, "eval_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n汇总已保存：{out_path}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
