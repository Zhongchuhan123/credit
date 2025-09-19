# train_mlp.py
"""
训练『仅结构化特征』的 MLP 模型，并保存模型与编码器。
"""
import os
import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier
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

    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation='relu',
        solver='adam',
        alpha=1e-4,
        learning_rate='adaptive',
        max_iter=200,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=42
    )

    model.fit(X_tr, y_tr)

    proba = model.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, proba)
    print(f"[Quick-AUC] test = {auc:.4f}")

    # 保存模型与编码器
    save_dir = "../models/checkpoints/6000_mlp"
    os.makedirs(save_dir, exist_ok=True)
    joblib.dump(model, os.path.join(save_dir, "mlp_struct.pkl"))
    joblib.dump(woe,   os.path.join(save_dir, "mlp_woe_encoder.pkl"))
    print(f"✓ MLP 模型已保存到: {save_dir}")


if __name__ == "__main__":
    main()
