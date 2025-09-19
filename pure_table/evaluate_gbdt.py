import os, joblib, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import (
    roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score, confusion_matrix
)
from sklearn.utils import resample
from hmeasure import h_score
from tabulate import tabulate
from utils.data_loader import load_data
# from utils.woe_encoder import WOEEncoder # WOEEncoder is loaded via joblib
from moe.config import Config

# 保持中文注释
plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams['axes.unicode_minus'] = False


def calculate_confidence_interval(y_true, y_score, metric_func, n_bootstraps=1000, confidence_level=0.95):
    scores = []
    y_true = np.array(y_true)
    y_score = np.array(y_score)
    for _ in range(n_bootstraps):
        indices = resample(range(len(y_true)))
        if len(np.unique(y_true[indices])) < 2:
            continue
        score = metric_func(y_true[indices], y_score[indices])
        scores.append(score)
    lower = np.percentile(scores, (1 - confidence_level) / 2 * 100)
    upper = np.percentile(scores, (1 + confidence_level) / 2 * 100)
    return lower, upper


def plot_roc_curve(y_true, y_score, save_path=None):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = roc_auc_score(y_true, y_score)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate (FPR)')
    plt.ylabel('True Positive Rate (TPR)')
    plt.title('Receiver Operating Characteristic Curve')
    plt.legend(loc="lower right")
    if save_path: plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_precision_recall_curve(y_true, y_score, save_path=None):
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    avg_precision = average_precision_score(y_true, y_score)
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR Curve (AP = {avg_precision:.4f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="upper right")
    if save_path: plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_probability_distribution(pos_probs, neg_probs, ks_threshold, save_path=None):
    plt.figure(figsize=(10, 6))
    sns.histplot(pos_probs, label='Positive Class (Default)', color='red', alpha=0.5, kde=True)
    sns.histplot(neg_probs, label='Negative Class (Non-Default)', color='blue', alpha=0.5, kde=True)
    plt.axvline(x=ks_threshold, color='green', linestyle='--', label=f'Best KS Threshold: {ks_threshold:.4f}')
    plt.legend()
    plt.title('Prediction Probability Distribution')
    plt.xlabel('Predicted Probability')
    plt.ylabel('Count')
    plt.grid(axis='y', alpha=0.7)
    if save_path: plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def format_confusion_and_metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall_pos = tp / (tp + fn) if (tp + fn) > 0 else 0
    recall_neg = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1 = 2 * (precision * recall_pos) / (precision + recall_pos) if (precision + recall_pos) > 0 else 0

    cm_str = tabulate(cm, headers=['Predicted Negative', 'Predicted Positive'],
                      showindex=['Actual Negative', 'Actual Positive'], tablefmt='grid')
    metrics = [
        ['Accuracy', f'{accuracy:.4f}'],
        ['Positive Precision', f'{precision:.4f}'],
        ['Positive Recall (Sensitivity)', f'{recall_pos:.4f}'],
        ['Negative Recall (Specificity)', f'{recall_neg:.4f}'],
        ['Positive F1-Score', f'{f1:.4f}'],
    ]
    metrics_str = tabulate(metrics, headers=['Metric', 'Value'], tablefmt='fancy_grid')
    return cm_str, metrics_str


def evaluate_gbdt():
    # ----------- 路径与配置 -----------
    # 【修改】路径和train_gbdt.py对齐
    model_dir = "../models/checkpoints/30000_gbdt"
    image_save_dir = "../data/evaluate_data/0824_daytime/30000_gbdt"
    os.makedirs(image_save_dir, exist_ok=True)
    report_path = os.path.join(image_save_dir, 'evaluation_report.txt')

    cfg = Config()

    print("Loading data...")
    _, _, test_df = load_data(cfg)

    model_path = os.path.join(model_dir, "gbdt_struct.pkl")
    woe_path = os.path.join(model_dir, "gbdt_woe_encoder.pkl")

    # 【修改】严格的路径检查
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}. Please run train_gbdt.py first.")
        return
    if not os.path.exists(woe_path):
        print(f"❌ WOE encoder not found at {woe_path}. Please run train_gbdt.py first.")
        return

    print("Loading model and WOE encoder...")
    model = joblib.load(model_path)
    woe = joblib.load(woe_path)

    print("Transforming test data...")
    X_test = woe.transform(test_df[cfg.structured_columns])
    y_test = test_df[cfg.label_column].values

    # ----------- 预测 -----------
    print("Predicting probabilities...")
    proba = model.predict_proba(X_test)[:, 1]

    # ----------- 计算核心指标 -----------
    print("Calculating metrics...")
    fpr, tpr, thresholds = roc_curve(y_test, proba)
    ks = max(tpr - fpr)
    ks_threshold = thresholds[np.argmax(tpr - fpr)]
    preds = (proba >= ks_threshold).astype(int)

    auc = roc_auc_score(y_test, proba)
    prauc = average_precision_score(y_test, proba)
    h = h_score(y_test, preds)
    auc_ci_lower, auc_ci_upper = calculate_confidence_interval(y_test, proba, roc_auc_score)

    # ----------- 写报告 -----------
    # 【修改】报告输出为英文
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('GBDT Structured Feature Model Evaluation Report\n')
        f.write('=' * 50 + '\n')
        metrics_lines = [
            ['AUC', f'{auc:.4f}', f'95% CI: ({auc_ci_lower:.4f}, {auc_ci_upper:.4f})'],
            ['KS Statistic', f'{ks:.4f}', f'Best Threshold: {ks_threshold:.4f}'],
            ['PR-AUC (AP)', f'{prauc:.4f}', ''],
            ['H-measure', f'{h:.4f}', '']
        ]
        table = tabulate([['Metric', 'Value', 'Notes']] + metrics_lines,
                         headers='firstrow', tablefmt='fancy_grid')
        f.write("Core Performance Metrics:\n")
        f.write(table + '\n\n')

        cm_str, metrics_str = format_confusion_and_metrics(y_test, preds)
        f.write(f"Metrics at KS Threshold ({ks_threshold:.4f}):\n")
        f.write('Confusion Matrix:\n')
        f.write(cm_str + '\n\n')
        f.write('Main Classification Metrics:\n')
        f.write(metrics_str + '\n')

    # ----------- 绘图 -----------
    print("Generating plots...")
    plot_roc_curve(y_test, proba, save_path=os.path.join(image_save_dir, "roc_curve.png"))
    plot_precision_recall_curve(y_test, proba, save_path=os.path.join(image_save_dir, "pr_curve.png"))
    plot_probability_distribution(
        proba[y_test == 1], proba[y_test == 0], ks_threshold,
        save_path=os.path.join(image_save_dir, "dist.png"))

    print(f"✓ Evaluation complete. Report and plots saved to {image_save_dir}")
    print(f"  - AUC: {auc:.4f}")
    print(f"  - KS:  {ks:.4f}")


if __name__ == '__main__':
    # 记得先运行 train_gbdt.py 并删除旧的模型文件
    evaluate_gbdt()