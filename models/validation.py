"""
時系列の学習 / 検証分割と評価指標

運用では「過去のデータで学習したモデルで、まだ来ていない期間を予測する」ため、
検証も日付で分けて同じ条件にする。
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

from config import UP_DAYS, MIN_PROB

DATE_COL = "Date"


def time_split(dataset, val_ratio=0.2, gap_days=None):
    """
    日付で学習 / 検証に分割する。

    全銘柄共通の営業日を古い順に並べ、後ろ val_ratio を検証期間にする。
    ラベルは gap_days 営業日後の終値で決まるため、学習期間の末尾 gap_days 日の
    ラベルは検証期間の値動きから作られている。これが漏れないよう、
    学習期間と検証期間の間に gap_days 営業日の空白を設ける。

    Returns
    -------
    train_df, val_df : pd.DataFrame
    """
    if gap_days is None:
        gap_days = UP_DAYS
    if DATE_COL not in dataset.columns:
        raise ValueError(f"データセットに {DATE_COL} 列がありません（make_dataset を確認）")

    dates = np.sort(dataset[DATE_COL].unique())
    n = len(dates)
    val_start = int(n * (1 - val_ratio))
    train_end = val_start - gap_days  # 学習に使うのは dates[:train_end]
    if train_end <= 0 or val_start >= n:
        raise ValueError(f"日付数が少なすぎて分割できません（{n} 営業日）")

    train_df = dataset[dataset[DATE_COL] < dates[train_end]]
    val_df = dataset[dataset[DATE_COL] >= dates[val_start]]
    return train_df, val_df


def describe_split(train_df, val_df):
    """分割した期間を 1 行の文字列で返す"""
    def _span(df):
        return f"{pd.Timestamp(df[DATE_COL].min()):%Y-%m-%d}〜{pd.Timestamp(df[DATE_COL].max()):%Y-%m-%d}"
    return (f"学習 {_span(train_df)} ({len(train_df)} 行) / "
            f"検証 {_span(val_df)} ({len(val_df)} 行)")


def evaluate(model, X_val, y_val, min_prob=None):
    """
    検証データでの評価指標を dict で返す。

    - accuracy, auc
    - base_rate: 検証期間で実際に上昇した割合（何もしないときの的中率の目安）
    - n_signal: 予測確率が min_prob 以上だった件数（運用で推奨される件数に相当）
    - precision: そのうち実際に上昇した割合
    """
    if min_prob is None:
        min_prob = MIN_PROB
    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]
    try:
        auc = roc_auc_score(y_val, y_proba)
    except ValueError:
        auc = float("nan")
    signal = y_proba >= min_prob
    n_signal = int(signal.sum())
    precision = float(np.asarray(y_val)[signal].mean()) if n_signal > 0 else float("nan")
    return dict(
        accuracy=accuracy_score(y_val, y_pred),
        auc=auc,
        base_rate=float(np.mean(y_val)),
        min_prob=min_prob,
        n_signal=n_signal,
        precision=precision,
    )


def format_metrics(m):
    """evaluate() の結果を 1 行の文字列にする"""
    return (f"Accuracy: {m['accuracy']:.4f}, AUC: {m['auc']:.4f}, "
            f"上昇率(ベース): {m['base_rate']:.3f}, "
            f"確率{m['min_prob']:.0%}以上: {m['n_signal']} 件 / 的中率 {m['precision']:.3f}")
