"""训练主入口：3 条基线 + ECA 改进模型。"""
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image as PILImage
from torch.optim.lr_scheduler import CosineAnnealingLR

from config import (
    IS_KAGGLE, DEVICE, NUM_CLASSES, CLASS_NAMES, ENGLISH_CLASS_NAMES, CONFIG,
    DATA_DIR, WEIGHT_DIR, FIGURE_DIR,
    NORMALIZE_MEAN, NORMALIZE_STD,
)
from utils.preprocess import build_dataloaders, cutmix_batch, cutmix_criterion
from utils.helper import EarlyStopping
from utils.visualize import (
    compute_metrics, plot_confusion_matrix, GradCAM, overlay_heatmap,
)
from models.resnet50 import get_resnet50
from models.efficientnet_b0 import get_efficientnet_b0
from models.mobilenetv3_base import get_mobilenetv3_base
from models.mobilenetv3_eca import get_mobilenetv3_eca

# 模型清单：3 基线 + 1 改进
MODEL_LIST = [
    ("resnet50", get_resnet50),
    ("efficientnet_b0", get_efficientnet_b0),
    ("mobilenetv3_base", get_mobilenetv3_base),
    ("mobilenetv3_eca", get_mobilenetv3_eca),
]


def count_parameters(model):
    """返回模型总参数量（单位：个）。"""
    return sum(p.numel() for p in model.parameters())


def make_criterion(class_counts):
    """类别不均衡时，按各类别训练样本数反比构造加权交叉熵。"""
    kwargs = {"label_smoothing": CONFIG["label_smoothing"]}
    if CONFIG["use_weighted_loss"] and class_counts is not None:
        total = sum(class_counts)
        weight = [total / (NUM_CLASSES * max(c, 1)) for c in class_counts]
        kwargs["weight"] = torch.tensor(weight, dtype=torch.float32, device=DEVICE)
    return nn.CrossEntropyLoss(**kwargs)


def run_training(model, model_name, train_loader, val_loader, criterion, tag=None):
    model = model.to(DEVICE)
    warmup_epochs = CONFIG.get("warmup_epochs", 0)
    freeze_backbone = warmup_epochs > 0 and model_name == "mobilenetv3_eca"

    if freeze_backbone:
        for name, param in model.named_parameters():
            if "attn" not in name and "classifier" not in name:
                param.requires_grad = False
        print(f"[{model_name}] 前 {warmup_epochs} 轮冻结主干，只训练注意力与分类头")

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(
        trainable, lr=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"],
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=CONFIG["epochs"])
    early_stop = EarlyStopping(CONFIG["early_stop_patience"])

    weight_path = f"{WEIGHT_DIR}/{model_name}_{tag}.pth" if tag else f"{WEIGHT_DIR}/{model_name}.pth"
    best_val = 0.0

    for epoch in range(CONFIG["epochs"]):
        if freeze_backbone and epoch == warmup_epochs:
            for param in model.parameters():
                param.requires_grad = True
            optimizer = optim.AdamW(
                model.parameters(), lr=CONFIG["learning_rate"],
                weight_decay=CONFIG["weight_decay"],
            )
            scheduler = CosineAnnealingLR(optimizer, T_max=CONFIG["epochs"])
            print(f"[{model_name}] 预热结束，解冻全部参数进行全量微调")

        model.train()
        loss_sum = 0.0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            if CONFIG["use_cutmix"]:
                images, ya, yb, lam = cutmix_batch(images, labels)
                outputs = model(images)
                loss = cutmix_criterion(criterion, outputs, ya, yb, lam)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()

        val_acc = evaluate_accuracy(model, val_loader)
        scheduler.step()
        print(f"[{model_name}] Epoch {epoch + 1:02d} "
              f"Loss {loss_sum / len(train_loader):.4f} ValAcc {val_acc:.4f}")

        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), weight_path)

        if early_stop.step(val_acc):
            print(f"[{model_name}] 触发早停")
            break

    return weight_path, best_val


@torch.no_grad()
def evaluate_accuracy(model, loader):
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total


@torch.no_grad()
def collect_predictions(model, loader):
    model.eval()
    y_true, y_pred = [], []
    for images, labels in loader:
        images = images.to(DEVICE)
        preds = model(images).argmax(dim=1).cpu().numpy()
        y_true.extend(labels.numpy())
        y_pred.extend(preds)
    return y_true, y_pred


def save_gradcam_examples(model, loader, n=4):
    """对改进模型生成 n 张 Grad-CAM 叠加热力图并保存。"""
    cam_engine = GradCAM(model, model.features[-1])
    count = 0
    for images, _ in loader:
        for i in range(images.size(0)):
            single = images[i:i + 1].to(DEVICE)
            cam, _ = cam_engine.generate(single)
            overlay = overlay_heatmap(
                single, cam, NORMALIZE_MEAN, NORMALIZE_STD
            )
            PILImage.fromarray(overlay).save(
                f"{FIGURE_DIR}/gradcam_{count}.png"
            )
            count += 1
            if count >= n:
                return


def evaluate_and_summarize(model, model_name, test_loader, summary,
                           save_gradcam=False, tag=None):
    y_true, y_pred = collect_predictions(model, test_loader)
    metric = compute_metrics(y_true, y_pred)
    metric["params"] = count_parameters(model)
    cm_name = f"{model_name}_{tag}_confusion_matrix.png" if tag else f"{model_name}_confusion_matrix.png"
    # 图表使用英文类别名，避免 Kaggle/Linux 环境缺少中文字体导致乱码
    plot_confusion_matrix(y_true, y_pred, ENGLISH_CLASS_NAMES, f"{FIGURE_DIR}/{cm_name}")
    if save_gradcam:
        save_gradcam_examples(model, test_loader)
        print(f"[{model_name}] 已生成 Grad-CAM 热力图")
    key = f"{model_name}_{tag}" if tag else model_name
    summary[key] = metric
    print(f"{key} 测试集指标：Acc {metric['accuracy']:.4f} | "
          f"Macro-F1 {metric['macro_f1']:.4f} | "
          f"参数量 {metric['params'] / 1e6:.2f}M\n")


def main():
    train_loader, val_loader, test_loader, class_dirs, class_counts = \
        build_dataloaders(DATA_DIR, CONFIG["batch_size"])
    print(f"数据目录类别：{class_dirs}")
    print(f"各类别训练样本数：{class_counts}")
    print(f"设备：{DEVICE} | Kaggle：{IS_KAGGLE}")

    criterion = make_criterion(class_counts)
    summary = {}

    for model_name, builder in MODEL_LIST:
        model = builder(NUM_CLASSES)
        weight_path, best_val = run_training(
            model, model_name, train_loader, val_loader, criterion
        )
        model.load_state_dict(
            torch.load(weight_path, map_location=DEVICE)
        )
        evaluate_and_summarize(
            model, model_name, test_loader, summary,
            save_gradcam=(model_name == "mobilenetv3_eca"),
        )
        summary[model_name]["val_acc"] = best_val

    print("================ 结果汇总 ================")
    for name, metric in summary.items():
        print(f"{name:20s} 验证Acc {metric['val_acc']:.4f} | "
              f"测试Acc {metric['accuracy']:.4f} | "
              f"Macro-F1 {metric['macro_f1']:.4f} | "
              f"参数量 {metric['params'] / 1e6:.2f}M")


if __name__ == "__main__":
    main()
