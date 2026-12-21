"""
LightGBM による分類モデルの学習・保存
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import lightgbm as lgb
import joblib
from config import FEATURE_COLS, MODEL_PATH
from models.validation import time_split, describe_split, evaluate, format_metrics

def train_model(dataset, model_path=None):
    """
    dataset: make_dataset の戻り値 (特徴量 + target + code + Date)

    日付で分割した検証期間で評価した後、全期間のデータで学習し直して保存する。
    """
    if model_path is None:
        model_path = MODEL_PATH

    # 特徴量カラム
    feature_cols = [c for c in FEATURE_COLS if c in dataset.columns]
    params = dict(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=31,
        min_child_samples=20,
        random_state=42,
        verbose=-1,
    )

    # 学習 / 検証分割（日付で分割。間に UP_DAYS 営業日の空白）→ 評価
    train_df, val_df = time_split(dataset)
    print(f"検証用分割: {describe_split(train_df, val_df)}")
    eval_model = lgb.LGBMClassifier(**params)
    eval_model.fit(train_df[feature_cols], train_df["target"])
    print(f"検証 {format_metrics(evaluate(eval_model, val_df[feature_cols], val_df['target']))}")

    # 全期間で学習し直して保存
    model = lgb.LGBMClassifier(**params)
    model.fit(dataset[feature_cols], dataset["target"])

    # 特徴量重要度 Top10
    imp = sorted(zip(feature_cols, model.feature_importances_),
                 key=lambda x: x[1], reverse=True)
    print("特徴量重要度 Top10:")
    for name, score in imp[:10]:
        print(f"  {name}: {score}")

    # 保存
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump({"model": model, "feature_cols": feature_cols}, model_path)
    print(f"モデル保存: {model_path}")
    return model

if __name__ == "__main__":
    import pandas as pd, numpy as np
    n = 500
    df = pd.DataFrame({c: np.random.rand(n) for c in FEATURE_COLS})
    df["target"] = np.random.randint(0, 2, n)
    df["code"] = "TEST.T"
    df["Date"] = pd.date_range("2023-01-01", periods=n)
    train_model(df)
