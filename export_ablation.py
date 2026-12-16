"""复用主实验（main.py）已保存权重，导出消融 G2、G5 的测试指标（不重新训练）。

配置对应关系（方案 B：主对比与消融共用同一类别均衡策略）：
    G2 = MobileNetV3-Small 基线 + 类别均衡        <- 复用 main.py 的 mobilenetv3_base.pth
    G5 = MobileNetV3-Small-ECA + 类别均衡 + 预热  <- 复用 main.py 的 mobilenetv3_eca.pth

本脚本仅加载权重在验证集 / 测试集上前向评估，结果写入
output/ablation/G2.json、G5.json，字段格式与 ablation.py 保持一致。

用法：
    python export_ablation.py
"""
import json
import os

import torch

import config
from config import CONFIG, DEVICE, NUM_CLASSES, DATA_DIR, WEIGHT_DIR, OUTPUT_DIR
from utils.preprocess import build_dataloaders
from utils.visualize import compute_metrics
from models.mobilenetv3_base import get_mobilenetv3_base
from models.mobilenetv3_eca import get_mobilenetv3_eca
from main import collect_predictions, evaluate_accuracy, count_parameters

ABLATION_DIR = os.path.join(OUTPUT_DIR, "ablation")

# (组名, 模型构建函数, 主实验权重文件名, 是否开启类别均衡, 冻结预热轮数)
EXPORT_GROUPS = {
    "G2": (get_mobilenetv3_base, "mobilenetv3_base.pth", True, 0),
    "G5": (get_mobilenetv3_eca, "mobilenetv3_eca.pth", True, 5),
}


def main():
    os.makedirs(ABLATION_DIR, exist_ok=True)

    # 主实验全程开启类别均衡（加权交叉熵 + 过采样）；预热轮数仅作用于 G5 的 ECA 模型
    CONFIG["use_weighted_loss"] = True
    CONFIG["use_oversampling"] = True

    _, val_loader, test_loader, _, _ = build_dataloaders(
        DATA_DIR, CONFIG["batch_size"]
    )

    for group, (builder, weight_file, use_balance, warmup) in EXPORT_GROUPS.items():
        model_name = ("mobilenetv3_base"
                      if builder is get_mobilenetv3_base else "mobilenetv3_eca")
        weight_path = os.path.join(WEIGHT_DIR, weight_file)

        if not os.path.isfile(weight_path):
            print(f"[{group}] 未找到权重文件 {weight_path}，请先运行 main.py")
            continue

        model = builder(NUM_CLASSES).to(DEVICE)
        model.load_state_dict(torch.load(weight_path, map_location=DEVICE))

        val_acc = evaluate_accuracy(model, val_loader)
        y_true, y_pred = collect_predictions(model, test_loader)
        metric = compute_metrics(y_true, y_pred)
        metric["params"] = count_parameters(model)

        summary = {
            f"{model_name}_{group}": {
                **metric,
                "val_acc": val_acc,
                "use_balance": use_balance,
                "warmup_epochs": warmup,
            }
        }

        out_path = os.path.join(ABLATION_DIR, f"{group}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"[{group}] 验证Acc {val_acc:.4f} | 测试Acc {metric['accuracy']:.4f} | "
              f"Macro-F1 {metric['macro_f1']:.4f} | 参数量 {metric['params'] / 1e6:.2f}M")
        print(f"结果已保存：{out_path}")


if __name__ == "__main__":
    main()
