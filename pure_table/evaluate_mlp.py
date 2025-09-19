import os, joblib, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.utils import resample
from hmeasure import h_score
from tabulate import tabulate
from utils.data_loader import load_data
# from utils.woe_encoder import WOEEncoder # WOEEncoder is loaded via joblib
from moe.config import Config


plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams['axes.unicode_minus'] = False


def safe_check(X, model):
    assert isinstance(X, np.ndarray), "❌ X is not a numpy array!"
    assert X.ndim == 2, "❌ X should be a 2D array!"
    assert np.isfinite(X).all(), "❌ X contains NaN / Inf values!"
    assert X.shape[1] == model.coefs_[0].shape[0], (
        f"❌ Feature dimension mismatch! Input dimension: {X.shape[1]}, "
        f"Model expects: {model.coefs_[0].shape[0]}"
    )


def calculate_confidence_interval(y_true, y_score, metric_func, n_bootstraps=1000, confidence_level=0.95):
    y_true = np.array(y_true)
    y_score = np.array(y_score)
    scores = []
    for _ in range(n_bootstraps):
        indices = resample(range(len(y_true)))
        if len(np.unique(y_true[indices])) < 2:
            continue
        scores.append(metric_func(y_true[indices], y_score[indices]))
    return np.percentile(scores, (1 - confidence_level) / 2 * 100), np.percentile(scores,
                                                                                  (1 + confidence_level) / 2 * 100)


def evaluate_mlp():
    cfg = Config()
    model_dir = "../models/checkpoints/mlp_150000"
    image_dir = "../data/evaluate_data/0820/150000_mlp"
    os.makedirs(image_dir, exist_ok=True)
    report_path = os.path.join(image_dir, "evaluation_report.txt")

    print("🔍 Loading data, model, and encoder...")

    # 【修改】不再需要train_df，因为我们不会在评估时重新fit
    _, _, test_df = load_data(cfg)

    model_path = os.path.join(model_dir, "mlp_struct.pkl")
    woe_path = os.path.join(model_dir, "mlp_woe_encoder.pkl")

    # 【修改】更严格和清晰的路径检查
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}. Please run train_mlp.py first.")
        return
    if not os.path.exists(woe_path):
        print(f"❌ WOE encoder not found at {woe_path}. Please run train_mlp.py first.")
        return

    model = joblib.load(model_path)
    woe = joblib.load(woe_path)

    print("Transforming test data...")
    X_test = woe.transform(test_df[cfg.structured_columns])
    y_test = test_df[cfg.label_column].values

    try:
        print("Performing safety check and prediction...")
        safe_check(X_test, model)
        proba = model.predict_proba(X_test)[:, 1]
    except Exception as e:
        print(f"❌ Prediction failed: {e}")
        return

    print("Calculating metrics...")
    fpr, tpr, thresholds = roc_curve(y_test, proba)
    ks = max(tpr - fpr)
    ks_threshold = thresholds[np.argmax(tpr - fpr)]
    preds = (proba >= ks_threshold).astype(int)

    auc = roc_auc_score(y_test, proba)
    prauc = average_precision_score(y_test, proba)
    h = h_score(y_test, preds)
    auc_ci_lower, auc_ci_upper = calculate_confidence_interval(y_test, proba, roc_auc_score)

    # 报告输出 (英文)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Structured MLP Model Evaluation Report (Safety-Enhanced)\n")
        f.write("=" * 50 + "\n")
        metrics_lines = [
            ["AUC", f"{auc:.4f}", f"95% CI: ({auc_ci_lower:.4f}, {auc_ci_upper:.4f})"],
            ["KS Statistic", f"{ks:.4f}", f"Threshold: {ks_threshold:.4f}"],
            ["PR-AUC (AP)", f"{prauc:.4f}", ""],
            ["H-measure", f"{h:.4f}", ""]
        ]
        f.write("Core Performance Metrics:\n")
        f.write(tabulate([["Metric", "Value", "Notes"]] + metrics_lines, headers="firstrow",
                         tablefmt="fancy_grid") + "\n\n")

        cm = confusion_matrix(y_test, preds)
        tn, fp, fn, tp = cm.ravel()
        acc = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if tp + fp > 0 else 0
        recall = tp / (tp + fn) if tp + fn > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0

        cm_str = tabulate(cm, headers=['Predicted Negative', 'Predicted Positive'],
                          showindex=['Actual Negative', 'Actual Positive'], tablefmt='grid')
        metrics = [
            ["Accuracy", f"{acc:.4f}"],
            ["Positive Precision", f"{precision:.4f}"],
            ["Positive Recall (Sensitivity)", f"{recall:.4f}"],
            ["Positive F1-Score", f"{f1:.4f}"],
        ]
        f.write(f"Metrics at KS Threshold ({ks_threshold:.4f}):\n")
        f.write("Confusion Matrix:\n" + cm_str + "\n\n")
        f.write("Main Classification Metrics:\n" + tabulate(metrics, headers=["Metric", "Value"],
                                                            tablefmt="fancy_grid") + "\n")

    # 绘图 (英文)
    print("Generating plots...")
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"ROC Curve (AUC={auc:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR)")
    plt.title("Receiver Operating Characteristic Curve")
    plt.legend()
    plt.savefig(os.path.join(image_dir, "roc_curve.png"), dpi=300)
    plt.close()

    precision, recall, _ = precision_recall_curve(y_test, proba)
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=f"PR Curve (AP={prauc:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.savefig(os.path.join(image_dir, "pr_curve.png"), dpi=300)
    plt.close()

    pos_probs = proba[y_test == 1]
    neg_probs = proba[y_test == 0]
    plt.figure(figsize=(10, 6))
    sns.histplot(pos_probs, label='Positive Class (Default)', color='red', kde=True, alpha=0.5)
    sns.histplot(neg_probs, label='Negative Class (Non-Default)', color='blue', kde=True, alpha=0.5)
    plt.axvline(x=ks_threshold, color='green', linestyle='--', label=f"Best KS Threshold: {ks_threshold:.4f}")
    plt.legend()
    plt.title("Prediction Probability Distribution")
    plt.xlabel("Predicted Probability")
    plt.ylabel("Count")
    plt.savefig(os.path.join(image_dir, "dist.png"), dpi=300)
    plt.close()

    print(f"✅ MLP safety evaluation complete. Output is in: {image_dir}")


if __name__ == "__main__":
    evaluate_mlp()