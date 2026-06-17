# トークナイザーとデータローダーの実装フロー解析

## 概要

本資料では nanochat におけるトークナイザー（`nanochat/tokenizer.py`, `scripts/tok_train.py`）とデータローダー（`nanochat/dataloader.py`, `nanochat/dataset.py`）の実装を読み解き、**どういう処理がどういう流れで行われているか**を詳細にまとめます。

---

## 第1部：トークナイザー

### 1. 全体像

nanochat のトークナイザーは **GPT-4 スタイルの BPE (Byte-Pair Encoding)** で、以下の2つの実装を提供しています：

| 実装 | 学習 | 推論 | 使用ライブラリ |
|------|------|------|-------------|
| `HuggingFaceTokenizer` | ○ | ○ | HuggingFace `tokenizers` |
| `RustBPETokenizer` | ○ | ○ | `rustbpe` (学習) + `tiktoken` (推論) |

デフォルトは `RustBPETokenizer` です（`get_tokenizer()` 関数で確定）。

### 2. 特殊トークン

```python
SPECIAL_TOKENS = [
    "<|bos|>",              # ドキュメント先頭（Beginning of Sequence）
    "<|user_start|>",       # ユーザーメッセージ開始
    "<|user_end|>",         # ユーザーメッセージ終了
    "<|assistant_start|>",  # アシスタントメッセージ開始
    "<|assistant_end|>",    # アシスタントメッセージ終了
    "<|python_start|>",     # Python ツールコール開始
    "<|python_end|>",       # Python ツールコール終了
    "<|output_start|>",     # Python 出力開始
    "<|output_end|>",       # Python 出力終了
]
```

- `<|bos|>` は事前学習でドキュメント区切りとして使用
- その他のトークンは SFT/RL ステージで会話構造をエンコードするために使用

### 3. 事前分割パターン (Split Pattern)

```python
SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
```

GPT-4 の分割パターンをベースにしていますが、**数値のグルーピングを `\p{N}{1,3}` から `\p{N}{1,2}` に変更**しています。理由は、小規模モデル/小語彙では3桁数値トークンにボキャブラリを割くのが非効率だからです。

このパターンにより、テキストは BPE の前に以下のような単位に分割されます：
- 英語の縮約形（`'s`, `'re`, `'ll` 等）
- 単語（Unicode レターの連続）
- 1〜2桁の数字
- 記号・句読点
- 空白・改行

### 4. トークナイザー学習フロー (`scripts/tok_train.py`)

```
[Step 1] テキストイテレータの構築
      ↓
[Step 2] BPE トークナイザーの学習
      ↓
[Step 3] ディスクへの保存
      ↓
[Step 4] サニティチェック
      ↓
[Step 5] token_bytes テーブルの計算・保存
```

#### Step 1: テキストイテレータの構築

```python
def text_iterator():
    nchars = 0
    for batch in parquets_iter_batched(split="train"):  # train分割のParquetファイルを順に読む
        for doc in batch:
            doc_text = doc
            if len(doc_text) > args.doc_cap:     # 各ドキュメントを10,000文字で切り詰め
                doc_text = doc_text[:args.doc_cap]
            nchars += len(doc_text)
            yield doc_text                        # 1ドキュメントずつ yield
            if nchars > args.max_chars:           # 2B文字に達したら停止
                return
```

- `parquets_iter_batched()` が Parquet ファイルの行グループをバッチ単位でイテレート
- 約2B文字（約8シャード）を処理

#### Step 2: BPE 学習 (`RustBPETokenizer.train_from_iterator()`)

```python
@classmethod
def train_from_iterator(cls, text_iterator, vocab_size):
    # 1) rustbpe で BPE を学習
    tokenizer = rustbpe.Tokenizer()
    vocab_size_no_special = vocab_size - len(SPECIAL_TOKENS)  # 32768 - 9 = 32759
    tokenizer.train_from_iterator(text_iterator, vocab_size_no_special, pattern=SPLIT_PATTERN)

    # 2) 学習結果から tiktoken Encoding を構築（推論用）
    pattern = tokenizer.get_pattern()
    mergeable_ranks_list = tokenizer.get_mergeable_ranks()
    mergeable_ranks = {bytes(k): v for k, v in mergeable_ranks_list}

    # 特殊トークンを通常語彙の後に配置
    tokens_offset = len(mergeable_ranks)
    special_tokens = {name: tokens_offset + i for i, name in enumerate(SPECIAL_TOKENS)}

    enc = tiktoken.Encoding(
        name="rustbpe",
        pat_str=pattern,
        mergeable_ranks=mergeable_ranks,  # bytes → merge priority rank
        special_tokens=special_tokens,     # special token name → token id
    )
    return cls(enc, "<|bos|>")
```

処理の流れ：

1. **Rust 側での高速 BPE 学習**：`rustbpe` がテキストをイテレートし、バイトペアの出現頻度を数え、最頻ペアを逐次マージして語彙を構築
2. **tiktoken Encoding の構築**：学習済みのマージルール (`mergeable_ranks`) と分割パターンから `tiktoken.Encoding` を作成。これにより推論時は tiktoken の高速な Rust 実装でエンコードが行われる
3. **特殊トークンの配置**：通常語彙の末尾に9つの特殊トークンを追加（ID = 32759〜32767）

#### Step 3: 保存

```python
# tokenizer.pkl に tiktoken Encoding オブジェクトを pickle 保存
tokenizer.save(tokenizer_dir)  # → ~/.cache/nanochat/tokenizer/tokenizer.pkl
```

#### Step 4: サニティチェック

```python
test_text = "Hello world! ..."  # 英語、数字、記号、Unicode を含むテスト文字列
encoded = tokenizer.encode(test_text)
decoded = tokenizer.decode(encoded)
assert decoded == test_text  # ラウンドトリップの検証
```

#### Step 5: token_bytes テーブルの計算

```python
# 各トークン ID → そのトークンの UTF-8 バイト数 のマッピングを作成
token_bytes = []
for token_id in range(vocab_size):
    token_str = tokenizer.decode([token_id])
    if token_str in special_set:
        token_bytes.append(0)  # 特殊トークンはカウントしない
    else:
        token_bytes.append(len(token_str.encode("utf-8")))

# ~/.cache/nanochat/tokenizer/token_bytes.pt として保存
torch.save(token_bytes, token_bytes_path)
```

このテーブルは BPB (Bits Per Byte) の計算に必要です。語彙サイズに依存しない損失メトリクスを得るために、各トークンの損失をそのトークンの実バイト数で正規化します。

### 5. エンコード処理の詳細

#### 5.1 通常テキストのエンコード

```python
def encode(self, text, prepend=None, append=None, num_threads=8):
    if isinstance(text, str):
        ids = self.enc.encode_ordinary(text)   # tiktoken の高速エンコード
        # prepend/append は特殊トークンの ID を先頭/末尾に追加
    elif isinstance(text, list):
        ids = self.enc.encode_ordinary_batch(text, num_threads=num_threads)
        # バッチエンコード（マルチスレッド並列処理）
```

- 単一文字列 → `encode_ordinary()` で直接エンコード
- 文字列リスト → `encode_ordinary_batch()` で **マルチスレッド並列** エンコード（デフォルト8スレッド）
- `prepend`/`append` で BOS トークン等を前後に付与

#### 5.2 会話のエンコード (`render_conversation()`)

SFT 学習で使用される会話エンコーディング。会話を token IDs + training mask に変換：

```
<|bos|>  <|user_start|>  [ユーザーテキスト]  <|user_end|>  <|assistant_start|>  [アシスタントテキスト]  <|assistant_end|>
 mask=0       mask=0          mask=0            mask=0            mask=0                mask=1              mask=1
```

- **mask=0**: 学習対象外（入力コンテキスト）
- **mask=1**: 学習対象（アシスタントが生成すべきトークン）

ツールコールの場合の例：

```
<|assistant_start|>  [テキスト]  <|python_start|>  [コード]  <|python_end|>  <|output_start|>  [出力]  <|output_end|>  [テキスト]  <|assistant_end|>
      mask=0          mask=1        mask=1          mask=1       mask=1          mask=0         mask=0      mask=0       mask=1        mask=1
```

- アシスタントが生成するトークン（テキスト、コード）は mask=1
- Python 出力は外部から与えられるので mask=0

---

## 第2部：データローダー

### 1. 全体像

事前学習のデータローダーは、Parquet 形式のテキストデータを読み込み、トークン化し、GPU に効率的にフィードするパイプラインです。

```
Parquet ファイル群
  ↓  _document_batches() — DDP シャーディング・マルチエポック対応
テキストバッチ
  ↓  tokenizer.encode() — マルチスレッド並列トークン化
トークン列のバッファ
  ↓  BOS-aligned Best-Fit Packing — 行の構築
行バッファ (B × (T+1))
  ↓  inputs/targets 分離 → CPU ピンメモリ → GPU 転送
(inputs, targets) テンソル  → 学習ループへ
```

### 2. データセットの構造 (`dataset.py`)

```
~/.cache/nanochat/base_data_climbmix/
  ├── shard_00000.parquet   # train shard 0
  ├── shard_00001.parquet   # train shard 1
  ├── ...
  ├── shard_00169.parquet   # train shard 169 (GPT-2 学習に約170シャード必要)
  └── shard_06542.parquet   # validation shard (常に最後のシャード)
```

- データソース: HuggingFace 上の [ClimbMix-400B](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle)
- 各シャードは約100MBの圧縮テキスト
- train/val 分割: 最後のシャード = validation、それ以外 = training
- `python -m nanochat.dataset -n 170` でダウンロード（マルチプロセス並列）

### 3. ドキュメントバッチの生成 (`_document_batches()`)

```python
def _document_batches(split, resume_state_dict, tokenizer_batch_size):
    """無限イテレータ。Parquet からテキストバッチを yield"""
```

処理フロー：

```
[1] Parquet ファイルリストを取得
    train: shard_00000 ~ shard_N-1
    val:   shard_N (最後の1つ)
          ↓
[2] DDP シャーディング
    各ランクは row_group を stride で担当
    rank 0 → rg 0, 4, 8, ...
    rank 1 → rg 1, 5, 9, ...  (world_size=4 の場合)
          ↓
[3] 行グループの読み込み
    pf = ParquetFile(filepath)
    rg = pf.read_row_group(rg_idx)
    batch = rg.column('text').to_pylist()
          ↓
[4] tokenizer_batch_size (128) 件ずつ yield
    yield batch[i:i+128], (pq_idx, rg_idx, epoch)
          ↓
[5] 全ファイル消費後 → epoch += 1 で先頭に戻る (無限ループ)
```

再開 (resume) 対応：
- `resume_state_dict = {"pq_idx": ..., "rg_idx": ..., "epoch": ...}` で途中から再開可能
- 再開時は同一行グループを繰り返さないよう `base_idx += 1` でスキップ

### 4. メインデータローダー (`tokenizing_distributed_data_loader_with_state_bos_bestfit()`)

パラメータ：
- `tokenizer`: BPE トークナイザー
- `B`: バッチサイズ（行数）
- `T`: シーケンス長（コンテキスト長）
- `split`: "train" or "val"
- `buffer_size`: ドキュメントバッファの最小サイズ（デフォルト 1000）

#### 4.1 初期化

```python
row_capacity = T + 1  # +1 は targets 用（inputs[i] → targets[i] = inputs[i+1]）

# バッファ構造：
row_buffer   = torch.empty((B, row_capacity))       # 行の構築用
cpu_buffer   = torch.empty(2 * B * T, pin_memory=True)  # CPU ピンメモリ
gpu_buffer   = torch.empty(2 * B * T, device=device)    # GPU バッファ

# cpu_buffer のビュー:
cpu_inputs   = cpu_buffer[:B*T].view(B, T)    # 入力トークン
cpu_targets  = cpu_buffer[B*T:].view(B, T)    # ターゲットトークン

# gpu_buffer のビュー:
inputs       = gpu_buffer[:B*T].view(B, T)
targets      = gpu_buffer[B*T:].view(B, T)
```

#### 4.2 バッファのリフィル

```python
def refill_buffer():
    doc_batch, (pq_idx, rg_idx, epoch) = next(batches)  # テキストバッチ取得
    token_lists = tokenizer.encode(
        doc_batch,
        prepend=bos_token,        # 各ドキュメント先頭に BOS トークンを付与
        num_threads=tokenizer_threads  # マルチスレッド並列トークン化 (4スレッド)
    )
    for tokens in token_lists:
        doc_buffer.append(tokens)  # トークン化済みドキュメントをバッファに追加
```

128件のテキストを一度にマルチスレッドでトークン化し、トークン列をバッファに蓄積。

#### 4.3 BOS-aligned Best-Fit Packing アルゴリズム

これがデータローダーの **核心部分** です。各行（B 行分）を以下のアルゴリズムで構築：

```
各行について (row_idx = 0, 1, ..., B-1):
  pos = 0
  while pos < row_capacity:

    [a] バッファが不足していれば補充
        while len(doc_buffer) < buffer_size:
            refill_buffer()

    [b] 残りスペースに完全に収まる最大のドキュメントを探す
        remaining = row_capacity - pos
        best_idx = -1, best_len = 0
        for i, doc in enumerate(doc_buffer):
            if len(doc) <= remaining and len(doc) > best_len:
                best_idx = i
                best_len = len(doc)

    [c-1] 見つかった場合: そのドキュメントをバッファから取り出して行に配置
        doc = doc_buffer.pop(best_idx)
        row_buffer[row_idx, pos:pos+len(doc)] = tensor(doc)
        pos += len(doc)

    [c-2] 見つからない場合: 最短のドキュメントをクロップして残りスペースを充填
        shortest_idx = argmin(len(doc) for doc in doc_buffer)
        doc = doc_buffer.pop(shortest_idx)
        row_buffer[row_idx, pos:pos+remaining] = tensor(doc[:remaining])
        pos += remaining
```

**図解：**

```
行 (T+1 = 2049 トークン)
┌──────────────┬──────────────┬───────────┬──────────────────┐
│ BOS + Doc A  │ BOS + Doc B  │ BOS + Doc │ BOS + Doc D (切詰)│
│ (完全収録)    │ (完全収録)    │ C (完全)  │ (残りスペースに合わせ)│
└──────────────┴──────────────┴───────────┴──────────────────┘
```

**設計意図:**
- **BOS-aligned**: 各ドキュメントは必ず BOS で始まる → モデルは各ドキュメントの先頭から文脈を持てる
- **Best-Fit**: バッファから最もフィットするドキュメントを選択 → スペース効率の最大化
- **100% 利用率**: パディングなし、すべてのトークン位置が学習に使われる
- **約35% クロップ**: フィットしないドキュメントは切り詰められるが、残りのトークンは次の行で使われる（バッファに戻されるのではなく、短いドキュメントが優先的にクロップされる）

#### 4.4 GPU への転送

```python
# 行バッファから inputs/targets を分離
cpu_inputs.copy_(row_buffer[:, :-1])   # [0, 1, ..., T-1]
cpu_targets.copy_(row_buffer[:, 1:])   # [1, 2, ..., T]

# CPU ピンメモリ → GPU へ一括転送 (単一 HtoD コピー)
gpu_buffer.copy_(cpu_buffer, non_blocking=True)

yield inputs, targets, state_dict
```

- `row_buffer` の [0:T] が inputs、[1:T+1] が targets（1トークンずらし）
- CPU ピンメモリ（`pin_memory=True`）を使い、非同期の `HtoD` (Host-to-Device) コピーで効率化
- `state_dict` には現在の `(pq_idx, rg_idx, epoch)` が含まれ、チェックポイントからの再開に使用

#### 4.5 データの流れまとめ

```
                                        時間軸 →
                                        
Parquet ファイル   ──→  _document_batches()  ──→  refill_buffer()
(ディスク上)           (テキスト yield)          (トークン化)
                                                    │
                                                    ▼
                                              doc_buffer
                                          (トークン化済みドキュメント群)
                                                    │
                                                    ▼
                                          Best-Fit Packing
                                        (B行 × (T+1)列 を構築)
                                                    │
                                                    ▼
                                             row_buffer
                                          (B × (T+1) テンソル)
                                                    │
                                          ┌─────────┴─────────┐
                                          │ inputs = [:, :-1] │
                                          │ targets = [:, 1:] │
                                          └─────────┬─────────┘
                                                    │
                                              pin_memory
                                            CPU → GPU 転送
                                                    │
                                                    ▼
                                          (inputs, targets)
                                           GPU テンソル
                                                    │
                                                    ▼
                                            学習ループ
                                          (base_train.py)
```

### 5. 学習ループでの使用 (`base_train.py`)

```python
# データローダーの構築
train_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
    tokenizer, B=device_batch_size, T=max_seq_len,
    split="train", device=device,
    resume_state_dict=resume_state_dict
)

# 学習ループ
for step in range(num_iterations):
    # 勾配累積 (total_batch_size / device_batch_size / world_size 回)
    for micro_step in range(grad_accum_steps):
        inputs, targets, state_dict = next(train_loader)
        loss = model(inputs, targets)
        loss.backward()
    optimizer.step()
```

- `total_batch_size` がGPU数 × `device_batch_size` × `T` より大きい場合、自動的に勾配累積が行われる
- 各マイクロステップでデータローダーから1バッチ取得し、forward → backward を実行

---

## 第3部：トークナイザー評価 (`scripts/tok_eval.py`)

### 評価内容

以下の多様なテキストで圧縮率を計測：

| テキスト | 種類 |
|---------|------|
| 英語ニュース記事 | 一般的な英語散文 |
| 韓国語テキスト | 非ラテン文字 |
| Python コード | プログラミング言語 |
| LaTeX 数式 | 数学記号 |
| Parquet データ | 実際の学習データ |

圧縮率の定義：

```
圧縮率 = 元のバイト数 / トークン数
```

値が大きいほど効率的（1トークンあたり多くのバイトを表現）。

GPT-2 や GPT-4 トークナイザーとの比較も行われ、nanochat のトークナイザーが異なるドメインでどう振る舞うかを可視化します。

---

## まとめ

### トークナイザーの特徴
1. **GPT-4 スタイルの BPE** をベースに、小規模モデル向けの最適化（数値グルーピング `{1,2}`）
2. **rustbpe + tiktoken のハイブリッド**: 学習は Rust の高速実装、推論も tiktoken の Rust バックエンドで高速
3. **9つの特殊トークン**: 事前学習の BOS と、SFT/RL 用の会話構造トークン
4. **マルチスレッド並列エンコード**: バッチ処理で8スレッド並列

### データローダーの特徴
1. **BOS-aligned Best-Fit Packing**: 各行が BOS で始まり、パディングなしで100%のトークン利用率
2. **分散対応**: DDP シャーディングで各ランクが異なるデータを担当
3. **再開対応**: `state_dict` によるチェックポイントからのデータ位置復元
4. **効率的な GPU 転送**: CPU ピンメモリ + 非同期 HtoD コピーで一括転送
5. **無限イテレータ**: マルチエポックで自動的にデータセットをループ
