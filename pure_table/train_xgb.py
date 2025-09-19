# train_xgb_gpu.py
"""
训练『仅结构化特征』XGBoost，
并保存模型与 WOEEncoder，供 evaluate_xgb.py 使用。
"""
import os
import inspect
import joblib
import xgboost as xgb
import numpy as np
from xgboost.callback import EarlyStopping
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


def check_gpu_support():
    try:
        test_model = xgb.XGBClassifier(tree_method='gpu_hist')
        test_model.fit(np.random.rand(10, 5), np.random.randint(0, 2, 10))
        print("✓ 当前 XGBoost 支持 GPU（tree_method='gpu_hist' 可用）")
    except Exception as e:
        raise RuntimeError("✗ 当前 XGBoost 不支持 GPU。请检查是否正确安装了 GPU 版 XGBoost + CUDA 驱动。") from e


def main():
    cfg = Config()
    (X_tr, y_tr,
     X_val, y_val,
     X_te, y_te,
     woe) = load_and_encode(cfg)

    model = xgb.XGBClassifier(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        objective='binary:logistic',
        eval_metric='auc',
        random_state=42,
        n_jobs=1,

        tree_method='hist',     # 训练走 GPU
        device='cuda',
        predictor='gpu_predictor',  # 推理走 GPU
    )

    if "early_stopping_rounds" in inspect.signature(model.fit).parameters:
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=50,
            verbose=True
        )
    else:
        model.set_params(early_stopping_rounds=50)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            verbose=True
        )

    proba = model.predict_proba(X_te)[:, 1]
    print(f"[Quick-AUC] test = {roc_auc_score(y_te, proba):.4f}")

    save_dir = "../models/checkpoints/6000_xgb"
    os.makedirs(save_dir, exist_ok=True)
    joblib.dump(model, os.path.join(save_dir, "xgb_struct.pkl"))
    joblib.dump(woe,   os.path.join(save_dir, "xgb_woe_encoder.pkl"))
    print(f"✓ GPU XGB 模型已保存到: {save_dir}")


if __name__ == "__main__":
    check_gpu_support()
    main()
