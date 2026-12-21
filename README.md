# 日本株 AI スクリーニングシステム

スイングトレード向けに、**AIが毎日自動で有望な日本株をスクリーニング**するシステムです。

**プライム市場全銘柄（約1,600銘柄）から売買代金上位500銘柄を自動選別**し、「グローバルモデル」と「ローカルモデル」のハイブリッド予測で高精度なスクリーニングを実現します。

---

## 概要

| ステップ | 内容 |
|---|---|
| データ収集 | yfinance でプライム市場銘柄の株価・出来高を取得 |
| 売買代金フィルタ | 約1,600銘柄から売買代金上位500銘柄を自動選別 |
| 特徴量生成 | 移動平均、RSI、MACD、ボリンジャーバンドなど20種類以上のテクニカル指標を計算 |
| モデル学習 | LightGBM で「5営業日後に5%以上上昇するか」を学習（グローバル + ローカル最大500個） |
| **地合い判定** | **日経平均・VIX・ドル円等から市場全体のリスク状態を自動判定** |
| スクリーニング | ハイブリッド予測（グローバル×ローカルの重み付け合成）＋過学習検出で有望銘柄を抽出 |
| センチメント分析 | Gemini API でニュース見出しを分析し、ポジティブ銘柄のみに絞り込み（任意） |
| 通知 | LINE Messaging API（Broadcast）で友だち全員に自動通知（地合い情報付き） |
| 自動化 | GitHub Actions で平日毎日自動実行＋結果・モデルを自動コミット |

---

## ディレクトリ構成

```
自動スクリーニング/
├── config.py                  # 全体設定（期間、閾値、ハイブリッド重み、地合い判定、API キー等）
├── main.py                    # メインパイプライン（従来 / ハイブリッド対応）
├── requirements.txt           # 依存パッケージ
├── prime.csv                  # プライム市場銘柄コード一覧（約1,600銘柄）
├── data/
│   └── ingest_yfinance.py     # yfinance で株価データ取得 + 売買代金フィルタ
├── features/
│   ├── make_features.py       # テクニカル指標の計算
│   └── make_dataset.py        # 学習データセットの作成
├── models/
│   ├── train_model.py         # 従来の汎用モデル学習・保存
│   ├── train_hybrid.py        # ハイブリッド学習（グローバル + ローカル最大500個）
│   ├── global_model.pkl       # グローバルモデル（自動生成・週次更新）
│   └── local/                 # ローカルモデル置き場（自動生成・週次更新）
│       └── local_model_*.pkl  # 銘柄ごとの個別モデル
├── market/                    # ★ マーケット地合い判定
│   └── market_regime.py       # 日経平均・VIX・ドル円等から地合いを総合判定
├── screening/
│   ├── screen.py              # 従来スクリーニング推論
│   └── screen_hybrid.py       # ハイブリッドスクリーニング推論（過学習検出付き）
├── sentiment/
│   └── news_sentiment.py      # ニュース取得 + Gemini センチメント分析
├── notify/
│   └── line_notify.py         # LINE Broadcast API で友だち全員に通知
├── outputs/                   # スクリーニング結果ログ（自動蓄積）
│   └── screening_*.txt
└── .github/
    └── workflows/
        └── screening.yml      # GitHub Actions 自動実行設定
```

---

## セットアップ

### 1. 依存パッケージのインストール

```bash
pip install -r requirements.txt
```

### 2. 銘柄リストの準備

`prime.csv` をプロジェクトルートに配置します。プライム市場全銘柄が含まれます。

**手動で更新する場合:**

以下のような形式で、1行1銘柄のCSVファイルを作成してください。

```csv
7203.T
6758.T
9984.T
8306.T
...
```

> Yahoo Finance の日本株ティッカーは `銘柄コード.T` の形式です。

### 3. LINE Messaging API の設定（通知を使う場合）

通知は **Broadcast API**（友だち追加済みの全ユーザーに一斉配信）を使用します。

1. [LINE Developers](https://developers.line.biz/) でプロバイダー・チャネルを作成
2. **Messaging API チャネル** を選択
3. 「チャネルアクセストークン（長期）」を発行
4. 通知を受け取りたいユーザーは **LINE公式アカウントを友だち追加** する
5. 環境変数を設定:

```bash
# Windows (PowerShell)
$env:LINE_CHANNEL_ACCESS_TOKEN = "あなたのチャネルアクセストークン"

# Mac / Linux
export LINE_CHANNEL_ACCESS_TOKEN="あなたのチャネルアクセストークン"
```

> Broadcast API のため、`LINE_USER_ID` の設定は不要です（友だち全員に配信されます）。  
> LINE の設定がなくても、コンソール出力やファイル出力でスクリーニング結果を確認できます。

---

## 使い方

### ハイブリッドモード（推奨）

#### 初回: ハイブリッド学習 → スクリーニング → 通知

```bash
python main.py --full-hybrid
```

グローバルモデル + 最大500銘柄のローカルモデルを学習し、そのままスクリーニングを実行します。  
初回は **1時間～2時間程度** かかります（売買代金フィルタ + データ取得 + 学習）。

#### 日次運用: ハイブリッドスクリーニング + 通知

```bash
python main.py --hybrid
```

学習済みのグローバル・ローカルモデルでハイブリッド予測を行い、結果をLINEで通知します。  
**日々の運用ではこのモードを使います。**

#### オプション: ハイブリッド + ニュースセンチメント分析

```bash
python main.py --hybrid --sentiment
```

ハイブリッド予測の上位30銘柄について、Yahoo!ファイナンスからニュース見出しを取得し、Gemini API でスイングトレード目線のセンチメント（1-5）を判定します。スコア4以上（ポジティブ）の銘柄のみを最終通知リストとして出力します。

> `GEMINI_API_KEY` 環境変数の設定が必要です。  
> **注意**: センチメント分析は補助的なフィルターです。市場全体の下落局面ではニュースが良くても下落するケースがあります。

#### 週次: ハイブリッドモデル再学習

```bash
python main.py --hybrid-train
```

グローバルモデルとローカルモデルを再学習します。

### 従来モード（グローバルモデルのみ）

#### フル実行（学習 → スクリーニング → 通知）

```bash
python main.py
```

初回実行時はモデル学習から始まります。  
売買代金上位500銘柄のデータ取得に **20～40分程度** かかります。

#### モデル学習のみ

```bash
python main.py --train
```

過去2年分のデータで学習し、`models/model.pkl` を保存します。

#### スクリーニングのみ（学習済みモデル使用）

```bash
python main.py --screen
```

直近3ヶ月のデータでスクリーニングし、結果をLINEで通知します。

### 共通

スクリーニング結果は `outputs/` フォルダに `screening_YYYYMMDD_HHMMSS.txt` 形式で保存されます（ログ兼バックアップ）。

---

## 設定のカスタマイズ

`config.py` で以下の設定を変更できます。

| 設定 | デフォルト | 説明 |
|---|---|---|
| `TURNOVER_TOP_N` | `500` | 売買代金上位N銘柄を選別 |
| `PREFILTER_PERIOD` | `"1mo"` | 売買代金計算用の取得期間 |
| `TRAIN_PERIOD` | `"2y"` | 学習データの取得期間 |
| `SCREEN_PERIOD` | `"3mo"` | スクリーニング用データの取得期間 |
| `UP_DAYS` | `5` | 何営業日後の変化を予測するか |
| `UP_RATE` | `0.05` | 上昇率の閾値（5%） |
| `MIN_VOLUME` | `500000` | フィルタリング用最低出来高 |
| `TOP_N` | `6` | 通知する上位銘柄数 |
| `MIN_PROB` | `0.65` | 最低上昇確率（65%以上のみ推薦） |
| `GLOBAL_WEIGHT` | `0.6` | ハイブリッド合成時のグローバル重み |
| `LOCAL_WEIGHT` | `0.4` | ハイブリッド合成時のローカル重み |
| `LOCAL_MIN_SAMPLES` | `100` | ローカルモデル学習に必要な最低サンプル数 |
| `LOCAL_OVERFIT_MAX_LOCAL` | `0.90` | 過学習検出: Localがこの値以上の場合に警戒 |
| `LOCAL_OVERFIT_MIN_GLOBAL` | `0.50` | 過学習検出: Globalがこの値未満ならLocal無効化 |
| `TRAIN_SLEEP_SEC` | `0.5` | ローカル学習ループ間のスリープ（秒） |
| `LGB_N_JOBS` | `2` | LightGBM の並列コア数制限 |
| `MARKET_REGIME_ENABLED` | `True` | 地合い判定を有効にするか |
| `MARKET_REGIME_PERIOD` | `"6mo"` | 地合い判定用の日経平均データ取得期間 |
| `MARKET_REGIME_BLOCK_BUY` | `True` | 地合い悪化時に買い推奨を抑制するか |
| `MARKET_REGIME_BUY_MIN_SCORE` | `0.7` | BUY判定の最低スコア閾値（これ未満はCAUTION扱い） |
| `GEMINI_API_KEY` | (環境変数) | Gemini API キー |
| `GEMINI_MODEL` | `"gemini-2.5-flash-lite"` | 使用する Gemini モデル名 |
| `SENTIMENT_TOP_N` | `30` | センチメント分析対象の上位銘柄数 |
| `SENTIMENT_MIN_SCORE` | `4` | 最終通知に残す最低センチメントスコア |
| `SENTIMENT_DEFAULT_SCORE` | `3` | ニュース取得失敗時のデフォルトスコア |
| `SENTIMENT_API_SLEEP` | `6.0` | Gemini API コール間のスリープ（秒。レート制限対応のため遅め） |
| `NEWS_LOOKBACK_DAYS` | `7` | ニュース取得の遡り日数 |

---

## 特徴量一覧

| カテゴリ | 特徴量 | 説明 |
|---|---|---|
| 価格 | `Close`, `Volume` | 終値、出来高 |
| 移動平均 | `ma5`, `ma25`, `ma75` | 5/25/75日移動平均 |
| 乖離率 | `ma5_ratio`, `ma25_ratio`, `ma75_ratio` | 各移動平均からの乖離率 |
| RSI | `rsi14` | 14日RSI |
| MACD | `macd`, `macd_signal`, `macd_hist` | MACD, シグナル, ヒストグラム |
| ボリンジャーバンド | `bb_upper`, `bb_lower`, `bb_width` | 上限, 下限, バンド幅 |
| 出来高 | `volume_ma5_ratio` | 出来高の5日平均との比 |
| 騰落率 | `return_1d`, `return_5d`, `return_10d` | 1/5/10日騰落率 |
| ボラティリティ | `volatility_20d` | 20日ボラティリティ |

---

## GitHub Actions で自動化

### 設定手順

1. プロジェクトを GitHub にプッシュ
2. GitHub リポジトリの **Settings → Secrets and variables → Actions** で以下を追加:
   - `LINE_CHANNEL_ACCESS_TOKEN`
   - `GEMINI_API_KEY`（センチメント分析を使う場合）
3. **Settings → Actions → General → Workflow permissions** で **"Read and write permissions"** を有効にする（モデル・結果の自動コミットに必要）
4. `.github/workflows/screening.yml` が自動で有効になります

### スケジュール

| 実行タイミング | 内容 |
|---|---|
| 平日 10:00 / 13:00 / 16:00 JST | 地合い判定（10時・13時は `--regime-only` 実行）、16時はハイブリッドスクリーニング + 通知 + 結果コミット |
| 月曜 19:17 JST | ハイブリッドモデル再学習 + モデルをリポジトリにコミット（翌営業日のスクリーニングから新モデルを使用） |

手動実行も可能です（GitHub Actions → Daily Stock Screening → Run workflow）。`mode` で `screening`（スクリーニング＋通知）か `retrain`（ハイブリッド再学習＋モデルのコミット）を選びます。

### 自動コミット

GitHub Actions の各ジョブ完了後、以下のファイルが自動的にリポジトリにコミット＆プッシュされます：

| ジョブ | 対象ファイル | 頻度 |
|---|---|---|
| `screening` | `outputs/screening_*.txt` | 平日毎日 |
| `retrain` | `models/global_model.pkl`, `models/local/*.pkl` | 毎週月曜 |

---

## ハイブリッド予測の仕組み

```
最終スコア = GLOBAL_WEIGHT × グローバル予測確率 + LOCAL_WEIGHT × ローカル予測確率
```

| モデル | 役割 | 特徴 |
|---|---|---|
| グローバル | 市場全体の傾向を捕捉 | 全銘柄結合データで学習、汎化性能が高い |
| ローカル | 銘柄固有の癖を捕捉 | 銘柄ごとに個別学習、特有の値動きパターンに強い |

ローカルモデルが存在しない銘柄（データ不足等）は、グローバルモデルのみで判定されます。

### 過学習検出（Overfit Detection）

ローカルモデルが過去パターンに過学習し、グローバルモデルと大きく乖離している場合は信頼性を疑います。

- **条件**: Local確率 ≥ `LOCAL_OVERFIT_MAX_LOCAL`（90%） かつ Global確率 < `LOCAL_OVERFIT_MIN_GLOBAL`（50%）
- **動作**: 条件に該当する場合、Local確率を無効化してGlobal確率のみを最終スコアとして使用
- **目的**: 急落後の回復局面など、ローカルモデルが過去の上昇パターンを誤って再現するケースを排除

### PCリソースへの配慮

500銘柄のローカルモデル学習はリソースを消費するため、以下の対策を実装しています:

| 対策 | 設定 | 説明 |
|---|---|---|
| CPUコア数制限 | `LGB_N_JOBS = 2` | LightGBM の並列数を制限 |
| スリープ | `TRAIN_SLEEP_SEC = 0.5` | ループごとに休止しCPU温度を下げる |
| メモリ解放 | 毎ループ `gc.collect()` | 不要変数を削除しメモリリークを防止 |
| 軽量化 | ローカル `n_estimators=150` | グローバルの半分のイテレーション数 |
| スキップ | `LOCAL_MIN_SAMPLES = 100` | データ不足の銘柄は学習しない |

---

## ニュース・センチメント分析フィルターの仕組み

ハイブリッド予測の後処理として、ニュース見出しを基にしたセンチメント分析フィルターを適用できます。

```
LightGBMハイブリッド予測（上位30銘柄）
  ↓
Yahoo!ファイナンスからニュース見出し取得（RSS / HTMLスクレイピング）
  ↓
Gemini API でスイングトレード目線のセンチメント判定（1-5）
  ↓
スコア 4 以上（ポジティブ）の銘柄のみを最終通知
```

| スコア | 意味 |
|---|---|
| 1 | 非常にネガティブ（大幅下落リスク） |
| 2 | ネガティブ（下落圧力あり） |
| 3 | 中立（材料乏しい / 判断困難） |
| 4 | ポジティブ（上昇期待あり） |
| 5 | 非常にポジティブ（強い上昇材料） |

ニュースが見つからない場合や API エラー時はデフォルトスコア 3（中立）が適用され、フィルターで除外されます。

### Gemini API のセットアップ

1. [Google AI Studio](https://aistudio.google.com/) で API キーを取得
2. 環境変数を設定:

```bash
# Windows (PowerShell)
$env:GEMINI_API_KEY = "あなたのAPIキー"

# Mac / Linux
export GEMINI_API_KEY="あなたのAPIキー"
```

> Gemini API キーが未設定でも、センチメント分析なしの従来モードで動作します。

#### 地合い判定をスキップする場合

```bash
python main.py --hybrid --no-regime
```

地合い判定を行わず、常にスクリーニング結果を通知します。

> `config.py` の `MARKET_REGIME_ENABLED = False` でも同様に無効化できます。

#### 地合い判定のみ実行（10時/13時用）

```bash
python main.py --regime-only
```

スクリーニングや学習を行わず、地合い判定の結果のみを評価します。前回送信した判定と同一内容であればLINE通知はスキップされ、変化があった場合のみ送信されます。判定メッセージは `outputs/last_regime.txt` に記録されます。


---

## マーケット地合い判定の仕組み

スクリーニング実行前に、日本株市場全体の地合い（リスク状態）を自動判定します。地合いが悪い場合は新規買い推奨を抑制し、保有銘柄の利確・損切りを促します。

```
日経平均・VIX・ドル円などのデータ取得
  ↓
8つの指標を重み付きスコアリング（-2 ～ +2）
  ↓
総合スコアで5段階のレベルを判定
  ↓
レベルに応じて通知内容を制御
```

### 判定レベル

| レベル | 総合スコア | 推奨アクション |
|---|---|---|
| 🟢🟢 STRONG_BUY | +1.0 以上 | 積極的に買いエントリー可 |
| 🟢 BUY | +0.7 ～ +1.0 | 通常通り買いエントリー可 |
| 🟡 CAUTION | -0.3 ～ +0.7 | 新規買い控えめ／ポジション縮小推奨 |
| 🔴 DANGER | -1.0 ～ -0.3 | 新規買い停止／保有銘柄の利確推奨 |
| 🔴🔴 CRISIS | -1.0 未満 | 全ポジション決済（損切り含む）推奨 |

> BUY 閾値は `MARKET_REGIME_BUY_MIN_SCORE`（デフォルト 0.7）で調整できます。スコアが 0.7 未満の場合は CAUTION 扱いとなり、買い推奨が抑制されます。

### 使用指標

| 指標 | ソース | 重み | 説明 |
|---|---|---|---|
| トレンド | 日経平均 vs MA25/75/200 | 2.0 | 移動平均線との位置関係で上昇/下降トレンドを判定 |
| モメンタム | 日経平均 20日騰落率 | 1.5 | 直近の価格変化の勢いを評価 |
| ボラティリティ | 日経平均 HV20 | 1.5 | 20日ヒストリカルボラティリティ（年率換算） |
| RSI | 日経平均 RSI(14) | 1.0 | 過熱/売られすぎの判定 |
| MACD | 日経平均 MACDヒストグラム | 1.0 | トレンドの加速/減速を判定 |
| ドローダウン | 日経平均 半年高値比 | 2.0 | 高値からの下落幅で調整/暴落を検知 |
| ドル円 | USD/JPY 20日変化 | 1.0 | 急激な円高はリスクオフの兆候 |
| VIX | 日経VI or 米国VIX | 1.5 | 恐怖指数で世界的なリスクセンチメントを評価 |

### 動作フロー

- **地合い良好（STRONG_BUY/BUY）**: 通常通りスクリーニング結果を通知
- **地合い悪化（CAUTION/DANGER/CRISIS）**: 
  - `MARKET_REGIME_BLOCK_BUY = True`（デフォルト）の場合、買い推奨なしで地合い警告のみ通知
  - `MARKET_REGIME_BLOCK_BUY = False` の場合、地合い情報を付記した上でスクリーニング結果も通知

---

## 注意事項

- **投資は自己責任**で行ってください。本システムの出力は投資助言ではありません。
- yfinance のデータ取得には Yahoo Finance の利用規約が適用されます。
- 大量の銘柄を短時間に取得すると、レートリミットに引っかかる場合があります。
- モデルの精度は市場環境によって変動します。定期的な再学習を推奨します。
- GitHub Actions の無料枠には月間の実行時間制限があります（2000分/月）。

---

## トラブルシューティング

| 問題 | 対処 |
|---|---|
| `ModuleNotFoundError` | `pip install -r requirements.txt` を実行 |
| `FileNotFoundError: prime.csv` | 銘柄リスト `prime.csv` をプロジェクトルートに配置（上記「銘柄リストの準備」参照） |
| `yfinance` でデータ取得失敗 | ネット接続を確認。時間を置いて再実行（レートリミットの可能性あり） |
| LINE 通知が届かない | `LINE_CHANNEL_ACCESS_TOKEN` を確認。Broadcastのため友だち追加が必要 |
| 特定の人に通知が届かない | その人がLINE公式アカウントを友だち追加しているか確認 |
| モデル精度が低い | `config.py` の `TRAIN_PERIOD` を長くする、特徴量を追加 |
| Gemini API エラー | `GEMINI_API_KEY` 環境変数を確認。Rate Limit の場合は `SENTIMENT_API_SLEEP` を増やす（デフォルトは6秒） |
| センチメント分析で全銘柄が除外される | `SENTIMENT_MIN_SCORE` を 3 に下げる、または `--sentiment` なしで実行 |
| GitHub Actions で `git push` 失敗 | リポジトリの Workflow permissions を "Read and write" に変更 |

---

## ライセンス

個人利用を想定しています。
