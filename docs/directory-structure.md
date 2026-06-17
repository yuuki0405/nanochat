# nanochat ディレクトリ構造と各ファイルの役割

## 概要

nanochat は LLM の学習パイプライン全体（トークン化→事前学習→SFT→RL→評価→推論→チャットUI）を単一リポジトリで完結させるプロジェクトです。本資料では主要な3フォルダ（`nanochat/`, `scripts/`, `tasks/`）を中心に、各ファイルが何をしているかをまとめます。

---

## 1. `nanochat/` — コアライブラリ

プロジェクトの **中核ロジック** がすべて格納されたパッケージです。モデル定義、オプティマイザ、トークナイザー、データローダー、推論エンジンなど、再利用可能なコンポーネント群です。

### 1.1 `__init__.py`
- 空ファイル。`nanochat` を Python パッケージとして認識させるためのもの。

### 1.2 `common.py` — 共通ユーティリティ
プロジェクト全体で使われるユーティリティを集約したモジュール。

| 機能 | 説明 |
|------|------|
| `COMPUTE_DTYPE` | グローバルな計算精度 (`bfloat16`/`float16`/`float32`)。ハードウェアに応じて自動検出し、`NANOCHAT_DTYPE` 環境変数でオーバーライド可能 |
| `get_base_dir()` | 中間成果物のベースディレクトリ（デフォルト `~/.cache/nanochat`）を返す |
| `download_file_with_lock()` | ファイルロック付きダウンロード。複数ランクでの競合を防止 |
| `get_dist_info()` | DDP（分散データ並列）の情報（rank, world_size 等）を取得 |
| `compute_init()` / `compute_cleanup()` | CUDA/MPS/CPU の初期化と後片付け（シード設定、精度設定、DDP プロセスグループ管理） |
| `get_peak_flops()` | GPU 名からピーク BF16 FLOPS を返す（MFU 計算用） |
| `print0()` | rank 0 のみ出力するヘルパー |
| `DummyWandb` | wandb を使用しない場合のダミーオブジェクト |
| `ColoredFormatter` | ターミナル出力への色付きログフォーマッタ |

### 1.3 `gpt.py` — GPT モデル本体
Transformer モデルの `nn.Module` 定義。以下の特徴的アーキテクチャを持つ：

| コンポーネント | 説明 |
|-------------|------|
| `GPTConfig` | モデル設定のデータクラス（`n_layer`, `n_head`, `n_kv_head`, `n_embd`, `sequence_len`, `window_pattern`） |
| `CausalSelfAttention` | Group-Query Attention（GQA）対応の因果的自己注意。Rotary Embedding、QK-norm、Value Embedding（ResFormer）、スライディングウィンドウ注意（SSSL パターン）を含む |
| `MLP` | `relu²` 活性化関数を用いた Feed-Forward ネットワーク |
| `Block` | Pre-norm 構造の Transformer ブロック（RMSNorm → Attention → RMSNorm → MLP） |
| `GPT` | 全体のモデル。Token Embedding + N 層 Block + LM Head。特徴として：`resid_lambdas`（残差スケーリング）、`x0_lambdas`（初期埋め込みの残差ストリームへのブレンド）、`smear`（前トークン埋め込みの混合）、`backout`（中間層残差の減算）、`value_embeds`（ResFormer スタイル静的値埋め込み）を持つ |
| `Linear` | カスタム `nn.Linear`。マスター重みは fp32 保持、forward 時に `COMPUTE_DTYPE` へキャスト（`autocast` の代替） |
| `setup_optimizer()` | パラメータグループの分離（行列→Muon、埋め込み/スカラー→AdamW）とオプティマイザ構築 |
| `estimate_flops()` | トークンあたりの推定 FLOPS を計算（MFU 測定用） |

### 1.4 `tokenizer.py` — BPE トークナイザー
GPT-4 スタイルの BPE トークナイザー。2つの実装を提供：

| クラス | 説明 |
|-------|------|
| `HuggingFaceTokenizer` | HuggingFace `tokenizers` ライブラリベース。学習・推論の両方に対応 |
| `RustBPETokenizer` | `rustbpe`（学習用）+ `tiktoken`（推論用）のハイブリッド。**こちらがデフォルト** |

共通機能：
- `SPECIAL_TOKENS`: `<|bos|>`, `<|user_start|>`, `<|assistant_start|>` 等の特殊トークン定義
- `SPLIT_PATTERN`: GPT-4 準拠の正規表現による事前分割パターン（数値部分は `\p{N}{1,2}` に変更）
- `render_conversation()`: チャット形式の会話をトークン ID + マスク（学習対象/非対象）に変換
- `render_for_completion()`: RL 用。アシスタントの最後のメッセージを除去し補完プロンプトを生成
- `get_tokenizer()`: `~/.cache/nanochat/tokenizer/` からデフォルトトークナイザーを読み込むヘルパー

### 1.5 `dataloader.py` — 分散データローダー
事前学習用のトークン化分散データローダー。

| 関数 | 説明 |
|------|------|
| `_document_batches()` | Parquet ファイルからドキュメントバッチを無限に生成するイテレータ。DDP シャーディングと途中再開に対応 |
| `tokenizing_distributed_data_loader_with_state_bos_bestfit()` | **メインのデータローダー**。BOS-aligned Best-Fit Cropping アルゴリズムを実装。各行は BOS トークンで始まり、バッファからフィットする最大ドキュメントを選択し、残余はドキュメントをクロップして充填。100% トークン利用率（パディングなし）、約35% のトークンがクロップで廃棄 |
| `tokenizing_distributed_data_loader_bos_bestfit()` | 上記のラッパー。state_dict を省略して yield |

バッファ管理：CPU ピン留めメモリ → GPU へ一括転送で効率化。

### 1.6 `dataset.py` — データセット管理
事前学習データ（Parquet ファイル）のダウンロードと読み取りユーティリティ。

| 機能 | 説明 |
|------|------|
| `BASE_URL` | HuggingFace 上の ClimbMix-400B データセット URL |
| `list_parquet_files()` | ディスク上の Parquet ファイル一覧を返す。レガシー（FinewebEdu-100B）からの移行警告付き |
| `parquets_iter_batched()` | train/val 分割されたデータセットをバッチ単位でイテレート |
| `download_single_file()` | 指定インデックスの Parquet シャードを1つダウンロード（リトライ・バックオフ付き） |
| `__main__` | `-n` オプションで指定された数のシャードをマルチプロセスでダウンロード |

### 1.7 `engine.py` — 推論エンジン
KV キャッシュを用いた効率的なトークン生成エンジン。

| コンポーネント | 説明 |
|-------------|------|
| `KVCache` | Flash Attention 3 の API に合わせた KV キャッシュ実装 `(B, T, H, D)` レイアウト。バッチ要素ごとのシーケンス長追跡 |
| `Engine` | 推論のステートマシン。プレフィル → 自己回帰生成をサポート。Top-k サンプリング、温度制御、ストップトークン検出。ツール使用（calculator）のインターセプトと実行。ストリーミング生成（`generate()`）とバッチ生成（`generate_batch()`）を提供 |
| `use_calculator()` | 安全な Python 式評価。数値演算と `.count()` 文字列操作に対応。危険なパターンを禁止 |

### 1.8 `optim.py` — オプティマイザ
AdamW と Muon を組み合わせた混合オプティマイザ。

| コンポーネント | 説明 |
|-------------|------|
| `adamw_step_fused()` | `@torch.compile` でフュージングされた AdamW ステップ。0-D CPU テンソルでハイパーパラメータを受け取り再コンパイルを回避 |
| `muon_step_fused()` | Muon のフュージングされたステップ。Polar Express 法による行列直交化 + NorMuon 分散低減を含む |
| `MuonAdamW` | 単一 GPU 用。行列パラメータに Muon、それ以外に AdamW を適用 |
| `DistMuonAdamW` | 分散 GPU 用。Muon の all-reduce を効率化するためパラメータをスタックして一括通信 |

### 1.9 `core_eval.py` — CORE メトリクス評価
DCLM 論文で定義される CORE スコアの算出ロジック。

| 機能 | 説明 |
|------|------|
| `render_prompts_mc/schema/lm()` | 多肢選択・スキーマ・言語モデリングの各タスク形式のプロンプトを Jinja2 テンプレートで生成 |
| `evaluate_task()` | 単一タスクの評価を実行。ログ確率の比較により正答を判定 |
| `evaluate_core()` | 複数タスク（ARC-Easy, ARC-Challenge, HellaSwag, MMLU, OpenBookQA, PIQA, SciQ, WinoGrande, SQuAD, TriviaQA）の結果を集約して CORE スコアを算出 |

### 1.10 `loss_eval.py` — BPB 評価
Bits Per Byte (BPB) の計算。語彙サイズに依存しない損失メトリクス。

- 各トークンの損失を対応する UTF-8 バイト数で正規化
- 特殊トークンとマスクされたトークンを除外
- DDP 環境での `all_reduce` に対応

### 1.11 `checkpoint_manager.py` — チェックポイント管理
モデル・オプティマイザ・メタデータの保存と読み込み。

| 関数 | 説明 |
|------|------|
| `save_checkpoint()` | `model_{step}.pt` + `meta_{step}.json` + `optim_{step}_rank{N}.pt` を保存 |
| `load_checkpoint()` | 保存されたチェックポイントの読み込み |
| `build_model()` | チェックポイントから GPT モデルを再構築。旧チェックポイントの互換性パッチを自動適用 |
| `load_model()` | モデルタグ（ベースディレクトリ内のフォルダ名）から最新/指定ステップのモデルを読み込む汎用ヘルパー |

### 1.12 `flash_attention.py` — Flash Attention 統合
FA3 / PyTorch SDPA を自動切り替えする統一インターフェース。

- Hopper GPU (SM 90) → Flash Attention 3 を使用
- それ以外 (Ada, Blackwell, Ampere, CPU, MPS) → PyTorch SDPA フォールバック
- スライディングウィンドウ注意をサポート
- 環境変数 `_override_impl` でテスト用に実装を強制切り替え可能

### 1.13 `fp8.py` — FP8 学習
H100+ GPU 向けの最小限 FP8 学習実装（torchao の ~2000行を ~150行で置き換え）。

- テンソルワイズ動的スケーリングのみ実装
- Forward の3つの行列乗算（output, grad_input, grad_weight）を FP8 化
- `float8_e4m3fn`（入力/重み用）と `float8_e5m2`（勾配用）を使い分け
- `torch._scaled_mm` を直接呼び出し

### 1.14 `execution.py` — サンドボックス実行
LLM が生成した Python コードを安全に実行するためのサンドボックス環境。

- 独立プロセスで実行（ハング/クラッシュ時に kill 可能）
- タイムアウト制限、メモリ制限（デフォルト 256MB）
- 危険な関数を無効化（`os.system`, `os.kill`, `shutil.rmtree`, `subprocess.Popen` 等）
- stdout/stderr をキャプチャして返却

### 1.15 `report.py` — レポート生成
学習レポートカードの生成ユーティリティ。

- システム情報（CPU、GPU、メモリ、OS 等）の収集
- Git 情報の収集
- 各ステージ（トークナイザー、事前学習、SFT、評価等）のログを Markdown レポートにまとめる

### 1.16 `ui.html` — チャット UI
ChatGPT スタイルの Web チャットインターフェース。HTML/CSS/JavaScript で構成。

---

## 2. `scripts/` — CLI エントリポイント

各ステージ（トークナイザー学習、事前学習、SFT、RL、評価、チャット）を実行するための CLI スクリプト群です。`python -m scripts.<name>` または `torchrun -m scripts.<name>` で実行します。

### 2.1 `tok_train.py` — トークナイザー学習
Parquet データセットからテキストを読み込み、BPE トークナイザーを学習・保存する。

| 処理 | 説明 |
|------|------|
| テキストイテレータ | `parquets_iter_batched()` からドキュメントを取得、各ドキュメントを `--doc-cap`（デフォルト 10,000）文字で切り詰め、`--max-chars`（デフォルト 2B）に達したら停止 |
| 学習 | `RustBPETokenizer.train_from_iterator()` で `--vocab-size`（デフォルト 32768）のトークナイザーを学習 |
| 保存 | `~/.cache/nanochat/tokenizer/` に `tokenizer.pkl` と `token_bytes.pt`（BPB 計算用のトークン→バイト数マッピング）を保存 |

### 2.2 `tok_eval.py` — トークナイザー評価
トークナイザーの圧縮率を各種テキスト（英語ニュース、韓国語、コード、数学 LaTeX）で評価。

- 圧縮率 = 元のバイト数 / トークン数
- 既存トークナイザー（GPT-2, GPT-4）との比較

### 2.3 `base_train.py` — ベースモデル事前学習
**最も重要なスクリプト。** ベースモデル（言語モデル）の事前学習。

| 処理 | 説明 |
|------|------|
| アーキテクチャ設定 | `--depth` から `model_dim = depth * aspect_ratio`、ヘッド数、GQA KV ヘッド数等を自動算出 |
| 学習期間 | `--num-iterations`, `--target-flops`, `--target-param-data-ratio` の優先順位で決定 |
| データ読み込み | `tokenizing_distributed_data_loader_with_state_bos_bestfit()` で Parquet→トークン化→バッチ構築 |
| 最適化 | Muon（行列パラメータ）+ AdamW（埋め込み/スカラー）。warmup → cosine decay → warmdown のLRスケジュール |
| FP8 対応 | `--fp8` フラグで FP8 学習を有効化 |
| 評価 | BPB 評価（`--eval-every`）、CORE メトリクス（`--core-metric-every`）、サンプル生成（`--sample-every`）を定期実行 |
| チェックポイント | 途中保存・再開対応（`--resume-from-step`） |
| wandb | ログ記録（`--run=dummy` で無効化） |

### 2.4 `base_eval.py` — ベースモデル評価
ベースモデルの統合評価。3つのモード（カンマ区切りで指定）：

| モード | 説明 |
|-------|------|
| `core` | CORE メトリクス（ICL タスクの精度） |
| `bpb` | train/val 分割上の BPB |
| `sample` | モデルからのサンプル生成 |

HuggingFace モデル（`--hf-path`）と nanochat モデル（`--model-tag`）の両方をサポート。

### 2.5 `chat_sft.py` — SFT（教師あり微調整）
事前学習済みモデルに対して会話形式で微調整。

| 処理 | 説明 |
|------|------|
| データソース | `TaskMixture` で GSM8K (main), MMLU, SmolTalk, CustomJSON (identity), SpellingBee, SimpleSpelling を混合 |
| 学習方式 | 会話を `render_conversation()` でトークン化し、Assistant の発話部分のみを損失計算のマスクで指定して学習 |
| ハイパーパラメータ | 事前学習チェックポイントから継承可能（`--embedding-lr`, `--matrix-lr` 等を `None` にすると自動継承） |
| 評価 | chat_eval を定期実行して MMLU、GSM8K 等のスコアを監視 |

### 2.6 `chat_rl.py` — 強化学習
GSM8K 上での GRPO/REINFORCE スタイルの強化学習。

| 処理 | 説明 |
|------|------|
| アルゴリズム | 信頼領域なし（KL 正則化なし）、オンポリシー（PPO 比率/クリップ不要）、DAPO スタイルのトークンレベル正規化 |
| 報酬 | GSM8K の正誤判定（`#### <number>` マーカーで正解を抽出し比較） |
| サンプリング | 各問題に対して `--num-samples` 個の応答を生成し、正解の応答で重み付け |
| 最適化 | Muon + AdamW、warmup + cosine decay |

### 2.7 `chat_eval.py` — チャットモデル評価
チャットモデルの各タスクでの評価。

| 評価形式 | 対象タスク | 方法 |
|---------|---------|------|
| Generative | GSM8K, HumanEval, SpellingBee | サンプリング生成 → 正解抽出 → 比較（pass@k） |
| Categorical | MMLU, ARC-Easy, ARC-Challenge | 次トークンログ確率から選択肢の条件付き確率を比較 |

### 2.8 `chat_cli.py` — CLI チャット
ターミナル上でモデルと対話するインタラクティブチャット。

- SFT/RL モデルの読み込み
- 会話履歴の保持（`clear` でリセット）
- ストリーミング出力
- `--prompt` オプションで単発応答も可能

### 2.9 `chat_web.py` — Web チャットサーバー
FastAPI ベースの Web チャットサーバー。

| 機能 | 説明 |
|------|------|
| データ並列 | 複数 GPU に各々モデルをロードし、リクエストを分散 |
| ストリーミング | SSE (Server-Sent Events) によるリアルタイムトークン生成 |
| API | OpenAI 互換 `/chat/completions` エンドポイント |
| 悪用防止 | メッセージ数/文字数/温度/top-k の上限制限 |
| UI | `nanochat/ui.html` を配信 |

---

## 3. `tasks/` — データセット・タスク定義

SFT/RL の学習と評価に使うデータセットのラッパーと評価ロジックを定義するモジュール群。全タスクは `Task` 基底クラスを継承し、統一的な API（`num_examples()`, `get_example()`, `evaluate()`）を持つ。

### 3.1 `common.py` — 基底クラスとミキサー

| クラス/関数 | 説明 |
|-----------|------|
| `Task` | 基底クラス。`start/stop/step` による軽量スライシングをサポート |
| `TaskMixture` | 複数タスクを決定的シャッフルで混合（SFT 学習用）。同じタスクを複数回渡すとオーバーサンプリング |
| `TaskSequence` | 複数タスクを順次連結（カリキュラム学習用） |
| `render_mc()` | 多肢選択のフォーマット関数。選択肢の後に文字（A, B, C, D）を配置（小さいモデルに有利） |

### 3.2 `gsm8k.py` — 小学校算数
OpenAI GSM8K データセット（8000問の算数問題）。

| 特徴 | 説明 |
|------|------|
| ツール使用 | `<<式=結果>>` 形式の計算ツールコールを `python_start/end` + `output_start/end` 特殊トークンにパース |
| 評価 | `#### <number>` マーカーから正解を抽出し、文字列比較 |
| 報酬 | RL 用に正誤を浮動小数点で返す |
| サブセット | `main` / `socratic` 形式対応 |

### 3.3 `mmlu.py` — 多肢選択知識問題
MMLU データセット（57 分野、4択問題）。

| 特徴 | 説明 |
|------|------|
| フォーマット | `render_mc()` を使用して統一的な多肢選択形式に変換 |
| 評価 | アシスタントの応答が正解の選択肢文字（A/B/C/D）と一致するか比較 |
| 分野 | 抽象代数から世界宗教まで57分野を網羅 |

### 3.4 `arc.py` — 科学推論
Allen AI ARC データセット（科学的多肢選択問題）。

| 特徴 | 説明 |
|------|------|
| サブセット | `ARC-Easy` / `ARC-Challenge` |
| フォーマット | `render_mc()` による統一形式 |
| 評価 | MMLU と同様の文字列比較 |

### 3.5 `humaneval.py` — Python コーディング
OpenAI HumanEval データセット（164 の Python プログラミング問題）。

| 特徴 | 説明 |
|------|------|
| 入力 | 関数シグネチャ + docstring をプロンプトとして提供 |
| 評価 | 生成コードを `execution.py` のサンドボックスで実行し、テストケースの成否を判定 |
| コード抽出 | Markdown コードブロック（\`\`\`python）またはプレーンテキストからコードを抽出 |

### 3.6 `spellingbee.py` — スペル・文字カウント
「strawberry の r は何個？」のような問題でスペル・カウント能力を教えるタスク。

| クラス | 説明 |
|-------|------|
| `SpellingBee` | 文字カウントタスク。370K 英単語リストからランダム生成。多言語対応（英/西/中/韓/仏/独/日）テンプレート。Python ツールコール付きの解答例を合成 |
| `SimpleSpelling` | 単語のスペルアウトタスク。トークンを個々の文字に分解する能力を学習。入力：「〇〇のスペルは？」→ 出力：`c-a-t` 形式 |

### 3.7 `smoltalk.py` — 汎用会話
HuggingFace SmolTalk（smol バージョン）。460K の会話データ。

| 特徴 | 説明 |
|------|------|
| データ | 一般的な会話データセット。SFT での汎用的な対話能力の学習に使用 |
| フォーマット | システムメッセージ（オプション）+ user/assistant 交互メッセージ |

### 3.8 `customjson.py` — カスタム JSONL 会話
任意の JSONL ファイルから会話を読み込むタスク。

| 特徴 | 説明 |
|------|------|
| フォーマット | 各行が JSON 配列のメッセージリスト（`[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]`） |
| 用途 | 主にアイデンティティ会話（nanochat のパーソナリティ注入）に使用 |

---

## 4. 補助ディレクトリ

### 4.1 `runs/` — 実行スクリプト
端から端まで実行する Bash スクリプト集。

| ファイル | 説明 |
|---------|------|
| `speedrun.sh` | メインのスピードランスクリプト。データダウンロード → トークナイザー学習 → 事前学習 (d24) → 評価 → SFT → チャット評価 → レポート生成。8XH100 で約3時間 |
| `miniseries.sh` | 複数の depth で計算最適モデルを連続学習。スケーリング分析用 |
| `scaling_laws.sh` | 複数の FLOPS 予算 × 複数の depth でグリッドサーチ。スケーリング則のフィッティング用 |
| `runcpu.sh` | CPU / Apple Silicon MPS 向けの小規模デモ。d6 モデルを約30分で学習 |

### 4.2 `dev/` — 開発リソース
ログ、リーダーボード、合成データ生成、ノートブック等。

| ファイル | 説明 |
|---------|------|
| `LEADERBOARD.md` | リーダーボードの解釈と貢献方法の詳細ドキュメント |
| `LOG.md` | 開発ログ（変更履歴） |
| `gen_synthetic_data.py` | LLM を使った合成アイデンティティ会話データの生成スクリプト |
| `repackage_data_reference.py` | Parquet 形式の事前学習データシャード生成の参考実装 |
| `scaling_analysis.ipynb` | スケーリング則分析の Jupyter ノートブック |
| `estimate_gpt3_core.ipynb` | GPT-3 の CORE スコア推定用ノートブック |

### 4.3 `tests/`
| ファイル | 説明 |
|---------|------|
| `test_engine.py` | 推論エンジンのユニットテスト（SDPA フォールバック、KV キャッシュ） |

---

## 5. 全体パイプラインの流れ

```
データダウンロード (dataset.py)
  ↓
トークナイザー学習 (tok_train.py → tokenizer.py)
  ↓
トークナイザー評価 (tok_eval.py)
  ↓
ベースモデル事前学習 (base_train.py → gpt.py, dataloader.py, optim.py)
  ↓
ベースモデル評価 (base_eval.py → core_eval.py, loss_eval.py)
  ↓
SFT 微調整 (chat_sft.py → tasks/*.py, tokenizer.render_conversation())
  ↓
チャット評価 (chat_eval.py)
  ↓
RL 学習 (chat_rl.py → tasks/gsm8k.py, engine.py)
  ↓
推論・対話 (chat_cli.py / chat_web.py → engine.py)
```
