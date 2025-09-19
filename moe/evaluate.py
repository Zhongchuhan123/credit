import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import (
    roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score, confusion_matrix
)
from tabulate import tabulate
from hmeasure import h_score
from collections import OrderedDict
import sys

# 获取项目根目录，以便导入其他模块
current_script = os.path.abspath(__file__)  # /home/zhongchuhan/credit_risk/moe/train.py
moe_dir = os.path.dirname(current_script)   # /home/zhongchuhan/credit_risk/moe
project_root = os.path.dirname(moe_dir)     # /home/zhongchuhan/credit_risk
sys.path.insert(0, project_root)
from models.fusion_model import CreditRiskPredictor
from utils.data_loader import prepare_dataloaders
from config import Config

# ---------- Matplotlib 默认设置 ----------
plt.rcParams["font.family"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = True


# ---------------------------
# 1) 置信区间（自助法 Bootstrap）
# ---------------------------
def calculate_confidence_interval(
        y_true,
        y_score,
        metric_func,
        n_bootstraps: int = 1000,
        confidence_level: float = 0.95,
        random_state: int = 42,
):
    """
    使用自助法（Bootstrap）计算评估指标的置信区间。
    """
    rng = np.random.RandomState(random_state)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    idx = np.arange(len(y_true))
    scores = []
    for _ in range(n_bootstraps):
        boot_idx = rng.choice(idx, size=len(idx), replace=True)
        if len(np.unique(y_true[boot_idx])) < 2:
            continue
        try:
            s = metric_func(y_true[boot_idx], y_score[boot_idx])
            if np.isfinite(s):
                scores.append(s)
        except Exception:
            continue

    if len(scores) == 0:
        return np.nan, np.nan

    lower = np.percentile(scores, (1 - confidence_level) / 2 * 100)
    upper = np.percentile(scores, (1 + confidence_level) / 2 * 100)
    return float(lower), float(upper)


# ---------------------------
# 2) 绘制 ROC 曲线
# ---------------------------
def plot_roc_curve(y_true, y_score, save_path=None):
    """
    绘制 ROC 曲线并保存。
    """
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = roc_auc_score(y_true, y_score)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, lw=2, label=f'ROC Curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], lw=1, linestyle='--', label='Random Classifier')
    plt.xlabel('False Positive Rate (FPR)')
    plt.ylabel('True Positive Rate (TPR)')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


# ---------------------------
# 3) 绘制 PR 曲线
# ---------------------------
def plot_precision_recall_curve(y_true, y_score, save_path=None):
    """
    绘制精确率-召回率（PR）曲线并保存。
    """
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, lw=2, label=f'PR Curve (AP = {ap:.4f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision–Recall Curve')
    plt.legend(loc="lower left")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


# ---------------------------
# 4) 预测概率分布 + KS 阈值
# ---------------------------
def plot_probability_distribution(pos_probs, neg_probs, ks_threshold, save_path=None):
    """
    绘制预测概率分布图，并标记 KS 最佳阈值。
    """
    plt.figure(figsize=(10, 6))
    sns.histplot(neg_probs, label='Negative (Non-Default)', alpha=0.55, kde=True, stat='density', bins=50)
    sns.histplot(pos_probs, label='Positive (Default)', alpha=0.55, kde=True, stat='density', bins=50)
    plt.axvline(x=ks_threshold, linestyle='--', lw=2, label=f'KS Optimal Threshold: {ks_threshold:.4f}')
    plt.xlabel('Predicted Probability')
    plt.ylabel('Density')
    plt.title('Predicted Probability Distribution with KS Threshold')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


# ---------------------------
# 5) 混淆矩阵 & 分类指标
# ---------------------------
def format_confusion_and_metrics(y_true, y_pred):
    """
    格式化混淆矩阵和分类指标为表格字符串。
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    precision_pos = tp / max(tp + fp, 1)
    recall_pos = tp / max(tp + fn, 1)  # 正类召回率
    recall_neg = tn / max(tn + fp, 1)  # 负类召回率
    f1_pos = (2 * precision_pos * recall_pos) / max(precision_pos + recall_pos, 1e-12)

    cm_table = [
        ["", "Pred 0", "Pred 1"],
        ["True 0", cm[0, 0], cm[0, 1]],
        ["True 1", cm[1, 0], cm[1, 1]],
    ]
    cm_str = tabulate(cm_table, headers="firstrow", tablefmt="fancy_grid")

    metrics = [
        ['Accuracy', f'{accuracy:.4f}'],
        ['Precision (Positive)', f'{precision_pos:.4f}'],
        ['Recall / Sensitivity (Positive)', f'{recall_pos:.4f}'],
        ['Specificity (Negative Recall)', f'{recall_neg:.4f}'],
        ['F1-Score (Positive)', f'{f1_pos:.4f}'],
    ]
    metrics_str = tabulate(metrics, headers=['Metric', 'Value'], tablefmt="fancy_grid")
    return cm_str, metrics_str


# ---------------------------
# 6) MoE 门控权重分析
# ---------------------------
def analyze_moe_weights(model, image_save_dir):
    """
    分析并绘制 MoE 门控权重分布图。
    """
    if not hasattr(model, 'recorded_weights') or not model.recorded_weights:
        print("No MoE gating weights recorded. Skipping analysis.")
        return

    sample_types = ['non_default', 'default']
    labels_map = {'non_default': 'Non-Default Samples', 'default': 'Default Samples'}

    plt.figure(figsize=(12, 6))
    for idx, key in enumerate(sample_types):
        weights = model.recorded_weights.get(key, [])
        if not weights:
            continue
        weights = np.asarray(weights)
        mean_w = weights.mean(axis=0)
        plt.bar(np.arange(len(mean_w)) + 0.4 * idx, mean_w, width=0.4,
                label=labels_map[key], alpha=0.75)

    plt.xlabel('Expert Index')
    plt.ylabel('Average Gating Weight')
    plt.title('MoE Gating Weights by Sample Type')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    save_file = os.path.join(image_save_dir, "moe_expert_weights.png")
    plt.savefig(save_file, dpi=300, bbox_inches='tight')
    plt.close()

    print("\n===== MoE Weight Summary =====")
    for key, name in labels_map.items():
        w_list = model.recorded_weights.get(key, [])
        if not w_list:
            continue
        mean_w = np.asarray(w_list).mean(axis=0)
        print(f"{name}: Dominant Expert = {int(mean_w.argmax())}, Distribution = {np.round(mean_w, 3)}")


# ---------------------------
# 7) 主评估流程
# ---------------------------
def evaluate():
    """执行模型的评估流程，包括加载模型、运行推理和生成报告。"""
    config = Config()
    image_save_dir = "../data/evaluate_data/0913/150000_roberta_gemini_1024_12_15%_gating_text1_both"
    os.makedirs(image_save_dir, exist_ok=True)
    report_path = os.path.join(image_save_dir, 'evaluation_report.txt')

    outputs = prepare_dataloaders(config)
    _, _, test_loader = outputs[:3]

    num_roles = len(getattr(config, 'role_columns', []) or [None])

    # 确定要使用的 GPU 设备列表
    device_ids = [0,1]

    # 确定主设备。在多 GPU 场景下，这将是 DataParallel 的主设备。
    if torch.cuda.device_count() > 0:
        main_device = torch.device(f'cuda:{device_ids[0]}')
    else:
        main_device = torch.device('cpu')

    # === 模型加载与设备设置 ===
    # 这里只实例化模型，不立即将其移动到任何设备。
    model = CreditRiskPredictor(config).to(main_device)
    # 加载模型状态字典
    # 使用 map_location 确保状态字典被加载到正确的设备上
    state = torch.load(config.model_save_path, map_location=main_device)

    # 移除 "module." 前缀，以兼容单卡模型加载多卡训练的权重
    new_state_dict = OrderedDict()
    for k, v in state.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v

    model.load_state_dict(new_state_dict)
    model.eval()

    # 检查 GPU 数量，如果有多个，使用 DataParallel
    is_data_parallel = torch.cuda.device_count() > 1
    if is_data_parallel:
        # 将模型移动到 DataParallel 的主设备
        # model.to(main_device)
        # 使用 DataParallel 包装模型
        model = torch.nn.DataParallel(model, device_ids=device_ids)
    else:
        # 如果是单卡，将模型移动到
        model.to(main_device)

    # 准备用于权重分析的模型引用
    model_to_record_weights = model.module if is_data_parallel else model

    # 清空并初始化权重存储字典
    if hasattr(model_to_record_weights, 'recorded_weights'):
        model_to_record_weights.recorded_weights.clear()
        model_to_record_weights.recorded_weights['non_default'] = []
        model_to_record_weights.recorded_weights['default'] = []

    test_labels, test_probs = [], []

    with torch.no_grad():
        # 在循环中用 tqdm 包裹 test_loader，显示进度条
        progress_bar = tqdm(test_loader, desc="Evaluating Model", unit="batch")
        for batch in progress_bar:
            # === 数据移动 ===
            # 关键点：将批次中的所有张量移动到主设备
            if config.input_mode == 'struct_only':
                input_ids_list, attention_mask_list = None, None
            elif num_roles == 1:
                input_ids_list = [batch['input_ids'].to(main_device)]
                attention_mask_list = [batch['attention_mask'].to(main_device)]
            else:
                input_ids_list = [batch[f'input_ids{i + 1}'].to(main_device) for i in range(num_roles)]
                attention_mask_list = [batch[f'attention_mask{i + 1}'].to(main_device) for i in range(num_roles)]

            structured_features = batch['structured_features'].to(main_device)

            labels = batch['labels'].cpu().numpy()
            test_labels.extend(labels)

            # 根据 labels 批量生成 sample_type 列表，用于权重记录
            sample_type_list = ['default' if l == 1 else 'non_default' for l in labels]

            # 统一前向传播，同时进行预测和权重记录
            logits = model(
                input_ids_list,
                attention_mask_list,
                structured_features,
                record_weights=True,
                sample_type=sample_type_list
            ).squeeze(dim=-1)

            probs = torch.sigmoid(logits).cpu().numpy()
            test_probs.extend(probs)

    test_labels = np.array(test_labels)
    test_probs = np.array(test_probs)

    # 计算 KS 统计量和最佳阈值
    fpr, tpr, thresholds = roc_curve(test_labels, test_probs)
    diff = tpr - fpr
    ks = float(np.max(diff))
    ks_idx = int(np.argmax(diff))
    ks_threshold = float(thresholds[ks_idx])
    preds = (test_probs >= ks_threshold).astype(int)

    # 计算其他评估指标
    auc = roc_auc_score(test_labels, test_probs)
    prauc = average_precision_score(test_labels, test_probs)
    h = h_score(test_labels, preds)
    auc_ci_lower, auc_ci_upper = calculate_confidence_interval(test_labels, test_probs, roc_auc_score)

    # 生成评估报告文件
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('Model Evaluation Report\n')
        f.write('=' * 50 + '\n')
        metrics_rows = [
            ['AUC', f'{auc:.4f}', f'95% CI: ({auc_ci_lower:.4f}, {auc_ci_upper:.4f})'],
            ['KS Statistic', f'{ks:.4f}', f'Threshold: {ks_threshold:.4f}'],
            ['PR-AUC', f'{prauc:.4f}', ''],
            ['H-Measure', f'{h:.4f}', '']
        ]
        table = tabulate([['Metric', 'Value', 'Notes']] + metrics_rows, headers='firstrow', tablefmt="fancy_grid")
        f.write(table + '\n\n')

        cm_str, metrics_str = format_confusion_and_metrics(test_labels, preds)
        f.write('Confusion Matrix:\n')
        f.write(cm_str + '\n\n')
        f.write('Classification Metrics:\n')
        f.write(metrics_str + '\n')

    # 绘制并保存各种曲线图
    plot_roc_curve(test_labels, test_probs, save_path=os.path.join(image_save_dir, "roc_curve.png"))
    plot_precision_recall_curve(test_labels, test_probs, save_path=os.path.join(image_save_dir, "pr_curve.png"))
    pos_probs = test_probs[test_labels == 1]
    neg_probs = test_probs[test_labels == 0]
    plot_probability_distribution(
        pos_probs, neg_probs, ks_threshold,
        save_path=os.path.join(image_save_dir, "prob_dist_ks.png")
    )

    # 进行 MoE 权重分析，只在多角色且非结构化模式下执行
    if num_roles > 1 and config.input_mode != 'struct_only':
        analyze_moe_weights(model_to_record_weights, image_save_dir)
    else:
        print("Skip MoE weight analysis (single-role or struct_only mode).")

    print(f"Evaluation completed. Report saved to: {report_path}")


if __name__ == '__main__':
    evaluate()