# train_lr.py
"""
训练『仅结构化特征』的逻辑回归模型（Logistic Regression），并保存模型与编码器。
"""
import os
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from utils.data_loader import load_data
from utils.woe_encoder import WOEEncoder
from moe.config import Config


def load_and_encode(cfg: Config):
    train_df, val_df, test_df = load_data(cfg)

    woe = WOEEncoder().fit(
        train_df[cfg.structured_columns],
        train_df[cfg.label_column]
    )

    def tr(df):
        X = woe.transform(df[cfg.structured_columns])
        y = df[cfg.label_column].values
        return X, y

    return *tr(train_df), *tr(val_df), *tr(test_df), woe


def main():
    cfg = Config()
    (X_tr, y_tr,
     X_val, y_val,
     X_te, y_te,
     woe) = load_and_encode(cfg)

    model = LogisticRegression(
        solver='liblinear',   # 小数据集稳定优选
        penalty='l2',
        C=1.0,
        random_state=42,
        max_iter=1000
    )

    model.fit(X_tr, y_tr)

    proba = model.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, proba)
    print(f"[Quick-AUC] test = {auc:.4f}")

    # 保存模型与编码器
    save_dir = "../models/checkpoints/6000_lr"
    os.makedirs(save_dir, exist_ok=True)
    joblib.dump(model, os.path.join(save_dir, "lr_struct.pkl"))
    joblib.dump(woe,   os.path.join(save_dir, "lr_woe_encoder.pkl"))
    print(f"✓ Logistic Regression 模型已保存到: {save_dir}")


if __name__ == "__main__":
    main()
