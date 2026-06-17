# nanochat

![nanochat logo](../dev/nanochat.png)
![scaling laws](../dev/scaling_laws_jan26.png)

nanochat は、LLM（大規模言語モデル）を学習するための最もシンプルな実験用ハーネスです。単一のGPUノード上で動作するように設計されており、コードは最小限でハックしやすく、トークン化・事前学習・ファインチューニング・評価・推論・チャットUIといった主要なLLMステージをすべてカバーしています。例えば、2019年に約43,000ドルかかったGPT-2相当のLLMを、わずか48ドル（8XH100 GPUノードで約2時間）で自前で学習し、ChatGPTのようなWebUIで会話することができます。スポットインスタンスを使えば、合計コストは約15ドル程度にまで下がります。より一般的には、nanochat は `--depth`（GPT TransformerモデルのLayer数）という1つのダイヤルを設定するだけで、計算最適なモデルのミニシリーズ全体を学習できるよう設計されています（GPT-2相当は概ね depth 26 に対応）。その他のハイパーパラメータ（Transformerの幅・ヘッド数・学習率・学習期間・Weight Decay 等）はすべて自動的に最適な値で算出されます。

リポジトリに関する質問は、Devin/Cognition の [DeepWiki](https://deepwiki.com/karpathy/nanochat) で質問するか、[Discussions タブ](https://github.com/karpathy/nanochat/discussions) を利用するか、Discord の [#nanochat](https://discord.com/channels/1020383067459821711/1427295580895314031) チャンネルへお越しください。

## Time-to-GPT-2 リーダーボード

現在の開発の主な焦点は、最も多くの計算量を消費する事前学習ステージのチューニングです。modded-nanogpt リポジトリに触発され、進歩とコミュニティコラボレーションを促進するため、nanochat は「GPT-2 スピードラン」のリーダーボードを管理しています。これは、nanochat モデルを GPT-2 グレードの能力まで学習するのに必要なウォールクロック時間を、DCLM CORE スコアで測定したものです。[runs/speedrun.sh](../runs/speedrun.sh) スクリプトが GPT-2 グレードモデルの学習と対話のリファレンス実装を常に反映しています。現在のリーダーボードは以下の通りです：

| # | 時間 | val_bpb | CORE | 説明 | 日付 | コミット | 貢献者 |
|---|-------------|---------|------|-------------|------|--------|--------------|
| 0 | 168 hours | - | 0.2565 | OpenAI GPT-2 オリジナルチェックポイント | 2019 | - | OpenAI |
| 1 | 3.04 | 0.74833 | 0.2585 | d24 ベースライン、やや過学習 | 2026年1月29日 | 348fbb3 | @karpathy |
| 2 | 2.91 | 0.74504 | 0.2578 | d26 やや学習不足 **+fp8** | 2026年2月2日 | a67eba3 | @karpathy |
| 3 | 2.76 | 0.74645 | 0.2602 | 総バッチサイズを100万トークンに増加 | 2026年2月5日 | 2c062aa | @karpathy |
| 4 | 2.02 | 0.71854 | 0.2571 | データセットを NVIDIA ClimbMix に変更 | 2026年3月4日 | 324e69c | @ddudek @karpathy |
| 5 | 1.80 | 0.71808 | 0.2690 | autoresearch [ラウンド1](https://x.com/karpathy/status/2031135152349524125) | 2026年3月9日 | 6ed7d1d | @karpathy |
| 6 | 1.65 | 0.71800 | 0.2626 | autoresearch ラウンド2 | 2026年3月14日 | a825e63 | @karpathy |

主要な指標は「Time to GPT-2」、すなわち 8XH100 GPUノードで GPT-2 (1.6B) の CORE スコアを上回るまでに必要なウォールクロック時間です。GPT-2 CORE スコアは 0.256525 です。2019年には GPT-2 の学習に約43,000ドルかかっていましたが、7年間にわたるスタック全体の多くの進歩により、現在ははるかに高速かつ100ドル以下で実現できます（例：現行 約3ドル/GPU/時間 の場合、8XH100 ノードは約24ドル/時間、2時間で約48ドル）。

リーダーボードの解釈と貢献方法の詳細は [dev/LEADERBOARD.md](../dev/LEADERBOARD.md) を参照してください。

## はじめに

### セットアップ

nanochat は依存関係の管理に [uv](https://docs.astral.sh/uv/) を使用しています。インストール方法：

```bash
uv sync --extra gpu    # CUDA (A100/H100等) 向け
uv sync --extra cpu    # CPU専用 / MPS 向け
source .venv/bin/activate
```

開発用（pytest、matplotlib、ipykernel、transformers 等を追加）：

```bash
uv sync --extra gpu --group dev
```

### GPT-2 の再現と対話

最も楽しい体験は、自分だけの GPT-2 を学習して対話することです。そのための全パイプラインは [runs/speedrun.sh](../runs/speedrun.sh) という単一ファイルに含まれており、8XH100 GPUノードで動作するように設計されています。お好みのプロバイダ（例：[Lambda](https://lambda.ai/service/gpu-cloud)）から新しい 8XH100 GPUマシンを起動し、学習スクリプトを実行します：

```bash
bash runs/speedrun.sh
```

完了まで約3時間かかるため、screen セッションで実行することをお勧めします。完了後、ChatGPTスタイルの Web UI で対話できます。ローカルの uv 仮想環境が有効になっていることを確認し（`source .venv/bin/activate`）、以下を実行：

```bash
python -m scripts.chat_web
```

表示される URL にアクセスしてください。Lambda の場合はノードのパブリックIPにポートを付けてアクセスします（例：[http://209.20.xxx.xxx:8000/](http://209.20.xxx.xxx:8000/)）。通常 ChatGPT で話すように LLM と対話しましょう！物語や詩を書いてもらったり、「あなたは誰ですか？」と聞いて幻覚を確認したり、「空はなぜ青いの？」「なぜ緑なの？」と聞いてみてください。スピードランは 4e19 FLOPs の能力モデルなので、幼稚園児と話すような感覚です :)

---

<img width="2672" height="1520" alt="image" src="https://github.com/user-attachments/assets/ed39ddf8-2370-437a-bedc-0f39781e76b5" />

---

その他の注意事項：

- Ampere 8XA100 GPUノードでもコードは正常に動作しますが、やや遅くなります。
- `torchrun` を省略すれば、単一GPUでも正常に動作し、ほぼ同一の結果を生成します（コードは自動的に勾配累積に切り替わります）が、8倍待つ必要があります。
- GPUのVRAMが80GB未満の場合は、ハイパーパラメータを調整しないとOOM（メモリ不足）になります。スクリプト内の `--device-batch-size` を見つけて、32（デフォルト）から 16、8、4、2、1 と減らしてください。
- コードの大部分はバニラ PyTorch なので、xpu、mps 等サポートするものなら動作するはずですが、すべてのコードパスを検証しているわけではないため、エッジケースがある可能性があります。

## 研究

研究者として nanochat の改善に貢献したい場合、[runs/scaling_laws.sh](../runs/scaling_laws.sh) と [runs/miniseries.sh](../runs/miniseries.sh) の2つのスクリプトが参考になります。関連ドキュメントは [Jan 7 miniseries v1](https://github.com/karpathy/nanochat/discussions/420) を参照してください。素早い実験（約5分の事前学習）には、12層モデル（GPT-1サイズ）を学習するのがお気に入りです：

```
OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- \
    --depth=12 \
    --run="d12" \
    --model-tag="d12" \
    --core-metric-every=999999 \
    --sample-every=-1 \
    --save-every=-1 \
```

これは wandb を使用し（ラン名 "d12"）、CORE メトリクスは最終ステップのみ実行し、途中のサンプリングやチェックポイント保存は行いません。コードを変更して d12（または d16 等）を再実行し、改善されたかどうかを確認する反復ループが好ましいです。改善を確認するには、以下の wandb プロットを監視します：

1. `val_bpb`（語彙サイズに依存しないビット/バイト単位の検証損失）- `step`、`total_training_time`、`total_training_flops` の関数として
2. `core_metric`（DCLM CORE スコア）
3. VRAM 使用率、`train/mfu`（Model FLOPS Utilization）、`train/tok_per_sec`（学習スループット）

例は [こちら](https://github.com/karpathy/nanochat/pull/498#issuecomment-3850720044) を参照。

重要な点として、nanochat は Transformer の深さ（depth）という1つのダイヤルを中心に構成されています。この単一の整数が他のすべてのハイパーパラメータ（幅・ヘッド数・学習率・学習期間・Weight Decay 等）を自動的に決定し、計算最適なモデルが生成されます。ユーザーは `--depth` でモデルサイズを指定するだけで、あとは「うまくいく」のです。depth をスイープすることで、様々なサイズの計算最適モデルのミニシリーズが得られます。GPT-2 相当（現在最も注目されている）は、現在のコードで d24〜d26 の範囲に位置します。ただし、リポジトリへの変更は depth のすべての設定で機能する原理的なものである必要があります。

## CPU / MPS での実行

[runs/runcpu.sh](../runs/runcpu.sh) は CPU や Apple Silicon で実行する非常にシンプルな例を示しています。学習する LLM のサイズを大幅に縮小し、数十分の学習に収まるようにしています。この方法では強い結果は得られません。

## 精度 / dtype

nanochat は `torch.amp.autocast` を使用しません。代わりに、`nanochat/common.py` で定義されるグローバルな `COMPUTE_DTYPE` により精度を明示的に管理します。デフォルトはハードウェアに基づいて自動検出されます：

| ハードウェア | デフォルト dtype | 理由 |
|----------|--------------|-----|
| CUDA SM 80+ (A100, H100, ...) | `bfloat16` | ネイティブ bf16 テンソルコア |
| CUDA SM < 80 (V100, T4, ...) | `float32` | bf16 非対応；`NANOCHAT_DTYPE=float16` で fp16 利用可（GradScaler 使用） |
| CPU / MPS | `float32` | 低精度テンソルコアなし |

`NANOCHAT_DTYPE` 環境変数でデフォルトをオーバーライドできます：

```bash
NANOCHAT_DTYPE=float32 python -m scripts.chat_cli -p "hello"   # fp32 を強制
NANOCHAT_DTYPE=bfloat16 torchrun --nproc_per_node=8 -m scripts.base_train  # bf16 を強制
```

仕組み：モデルの重みは fp32 で保存されます（オプティマイザの精度を保つため）が、カスタム `Linear` レイヤーがフォワードパスで `COMPUTE_DTYPE` にキャストします。埋め込みは直接 `COMPUTE_DTYPE` で保存しメモリを節約します。これにより autocast と同じ混合精度のメリットが得られますが、どの演算がどの精度で実行されるかを完全に明示的に制御できます。

注意：`float16` の学習では `base_train.py` で `GradScaler` が自動的に有効になり、勾配アンダーフローを防ぎます。SFT もこれに対応していますが、RL は現時点では対応していません。fp16 での推論はどこでも正常に動作します。

## ガイド

参考になるガイドを公開しています（新しい順）：

- [2026年2月1日：100ドル以下で GPT-2 を超える：nanochat の旅](https://github.com/karpathy/nanochat/discussions/481)
- [1月7日 miniseries v1](https://github.com/karpathy/nanochat/discussions/420) は nanochat の最初のモデルミニシリーズを文書化しています。
- nanochat に新しい能力を追加するには [ガイド：strawberry の r を数える（および一般的な能力追加方法）](https://github.com/karpathy/nanochat/discussions/164) を参照。
- nanochat をカスタマイズするには [ガイド：nanochat にアイデンティティを注入する](https://github.com/karpathy/nanochat/discussions/139) を参照。合成データ生成とそのデータを SFT ステージに混ぜることで、nanochat のパーソナリティを調整する方法が説明されています。
- [2025年10月13日：nanochat 紹介記事](https://github.com/karpathy/nanochat/discussions/1) nanochat の初回紹介ですが、一部非推奨情報を含み、モデルは現在の master よりも古い（結果も劣る）ものです。

## ファイル構造

```
.
├── LICENSE
├── README.md
├── dev
│   ├── gen_synthetic_data.py       # アイデンティティ用合成データ例
│   ├── generate_logo.html
│   ├── nanochat.png
│   └── repackage_data_reference.py # 事前学習データシャード生成
├── nanochat
│   ├── __init__.py                 # 空
│   ├── checkpoint_manager.py       # モデルチェックポイントの保存/読み込み
│   ├── common.py                   # 各種小規模ユーティリティ、QOL改善
│   ├── core_eval.py                # ベースモデル CORE スコア評価（DCLM論文）
│   ├── dataloader.py               # トークン化分散データローダー
│   ├── dataset.py                  # 事前学習データのダウンロード/読取ユーティリティ
│   ├── engine.py                   # KVキャッシュ付き効率的モデル推論
│   ├── execution.py                # LLM による Python コード実行（ツール）
│   ├── gpt.py                      # GPT nn.Module Transformer
│   ├── logo.svg
│   ├── loss_eval.py                # ビット/バイト評価（損失の代わり）
│   ├── optim.py                    # AdamW + Muon オプティマイザ、1GPU・分散対応
│   ├── report.py                   # nanochat レポート出力ユーティリティ
│   ├── tokenizer.py                # GPT-4 スタイルの BPE トークナイザーラッパー
│   └── ui.html                     # nanochat フロントエンド HTML/CSS/JS
├── pyproject.toml
├── runs
│   ├── miniseries.sh               # ミニシリーズ学習スクリプト
│   ├── runcpu.sh                   # CPU/MPS での実行例
│   ├── scaling_laws.sh             # スケーリング則実験
│   └── speedrun.sh                 # ≈$48 nanochat d24 学習
├── scripts
│   ├── base_eval.py                # ベースモデル：COREスコア、BPB、サンプル
│   ├── base_train.py               # ベースモデル：学習
│   ├── chat_cli.py                 # チャットモデル：CLI対話
│   ├── chat_eval.py                # チャットモデル：タスク評価
│   ├── chat_rl.py                  # チャットモデル：強化学習
│   ├── chat_sft.py                 # チャットモデル：SFT学習
│   ├── chat_web.py                 # チャットモデル：WebUI対話
│   ├── tok_eval.py                 # トークナイザー：圧縮率評価
│   └── tok_train.py                # トークナイザー：学習
├── tasks
│   ├── arc.py                      # 多肢選択式科学問題
│   ├── common.py                   # TaskMixture | TaskSequence
│   ├── customjson.py               # 任意の JSONL 会話からタスクを作成
│   ├── gsm8k.py                    # 8K 小学校算数問題
│   ├── humaneval.py                # 誤称；シンプルな Python コーディングタスク
│   ├── mmlu.py                     # 幅広いトピックの多肢選択問題
│   ├── smoltalk.py                 # HF の SmolTalk 複合データセット
│   └── spellingbee.py              # スペル・文字カウントを教えるタスク
├── tests
│   └── test_engine.py
└── uv.lock
```

## コントリビューション

nanochat のゴールは、1,000ドル以下の予算でエンドツーエンドにアクセスしやすいマイクロモデルの最先端を改善することです。アクセシビリティとは全体的なコストだけでなく、認知的複雑さにも関わります。nanochat は網羅的に設定可能な LLM「フレームワーク」ではありません。巨大な設定オブジェクト、モデルファクトリー、if-then-else のモンスターはコードベースにありません。単一の、凝集した、最小限の、読みやすい、ハックしやすい、最大限にフォーク可能な「強力なベースライン」コードベースであり、最初から最後まで実行して会話可能な ChatGPT モデルを生成するよう設計されています。現在最も興味深いのは、GPT-2 への到達レイテンシの高速化（つまり CORE スコアを 0.256525 以上にすること）です。現在は約3時間かかりますが、事前学習ステージの改善によりさらに短縮可能です。

現在の AI ポリシー：情報開示。PR 提出時には、LLM の貢献が大きい部分や、自分で書いていない・完全に理解していない部分を申告してください。

## 謝辞

- nanochat という名前は、以前のプロジェクト [nanoGPT](https://github.com/karpathy/nanoGPT)（事前学習のみをカバー）に由来しています。
- nanochat は [modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt) にも触発されています。nanoGPT リポジトリを明確な指標とリーダーボードでゲーミフィケーションし、その多くのアイデアと一部の実装を事前学習に取り入れています。
- [HuggingFace](https://huggingface.co/) に fineweb と smoltalk を提供いただいたことに感謝します。
- [Lambda](https://lambda.ai/service/gpu-cloud) にプロジェクト開発に使用した計算資源をご提供いただいたことに感謝します。
- チーフ LLM ウィスパラー 🧙‍♂️ Alec Radford のアドバイス/ガイダンスに感謝します。
- リポジトリ担当の Sofie [@svlandeg](https://github.com/svlandeg) に nanochat の Issue、PR、Discussions の管理にご協力いただいたことに感謝します。

## 引用

研究で nanochat が役立った場合は、以下のように引用してください：

```bibtex
@misc{nanochat,
  author = {Andrej Karpathy},
  title = {nanochat: The best ChatGPT that \$100 can buy},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/karpathy/nanochat}
}
```

## ライセンス

MIT
