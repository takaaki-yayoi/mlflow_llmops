# MLflowで実践するLLMOps――生成AIアプリケーションの実験管理と品質保証 サンプルコード

[![CI](https://github.com/takaaki-yayoi/mlflow_llmops/actions/workflows/ci.yml/badge.svg)](https://github.com/takaaki-yayoi/mlflow_llmops/actions/workflows/ci.yml)

MLflow を活用した LLM アプリケーションの開発・運用 (LLMOps) を学ぶための書籍「[MLflowで実践するLLMOps――生成AIアプリケーションの実験管理と品質保証](https://gihyo.jp/book/2026/978-4-297-15573-5)」のサンプルコードリポジトリです。

| 項目 | 内容 |
| --- | --- |
| 書名 | エンジニア選書 MLflowで実践するLLMOps――生成AIアプリケーションの実験管理と品質保証 |
| 著者 | 弥生隆明、渡辺祐貴、大内山浩、平田東夢、河村春孝 |
| 出版社 | 技術評論社 |
| 発売日 | 2026年4月20日 |
| ISBN | 978-4-297-15573-5 |
| 書籍ページ | https://gihyo.jp/book/2026/978-4-297-15573-5 |

**本文中のコードと差分がある場合、本リポジトリを優先してください。**

本リポジトリのコードは書籍本文のコードとは完全に一致しません。書籍本文のコードは紙面の都合で抜粋・簡略化されています。動作する完全なコードは本リポジトリを正としてください。MLflow のバージョンアップに追従するため、リポジトリ側は継続的に更新されます。

# リポジトリ全体のドキュメント

| ドキュメント | 内容 |
| --- | --- |
| [docs/external-refs.md](docs/external-refs.md) | 本書の脚注 / 注釈で参照されている MLflow 公式 URL の要約集。本書の流れを止めずに該当ページの要点を把握できます。 |
| [docs/why/](docs/why/README.md) | 章別「なぜこの機能が嬉しいのか」サマリ。各章を読む前後に、現場のどんな課題に効くのかを補強します。 |

# 章別の対応表 / 差分ノート (CHAPTER_NOTES.md)

リポジトリと本書本文で挙動や出力が異なる箇所、本書中で言及されていてもリポジトリには未収録の機能、応用編の意図的な未収録などについては、各章の `CHAPTER_NOTES.md` で詳細を解説しています。

| 章 | 対応表 / 差分ノート | なぜ嬉しいのか |
| --- | --- | --- |
| 第3章 | [ch3/CHAPTER_NOTES.md](ch3/CHAPTER_NOTES.md) | [docs/why/ch3.md](docs/why/ch3.md) |
| 第4章 | [ch4/CHAPTER_NOTES.md](ch4/CHAPTER_NOTES.md) | [docs/why/ch4.md](docs/why/ch4.md) |
| 第5章 | [ch5/CHAPTER_NOTES.md](ch5/CHAPTER_NOTES.md) | [docs/why/ch5.md](docs/why/ch5.md) |
| 第6章 | [ch6/CHAPTER_NOTES.md](ch6/CHAPTER_NOTES.md) | [docs/why/ch6.md](docs/why/ch6.md) |
| 第7章 | [ch7/CHAPTER_NOTES.md](ch7/CHAPTER_NOTES.md) | [docs/why/ch7.md](docs/why/ch7.md) |
| 第8章 | [ch8/CHAPTER_NOTES.md](ch8/CHAPTER_NOTES.md) | [docs/why/ch8.md](docs/why/ch8.md) |
| 第9章 | [ch9/CHAPTER_NOTES.md](ch9/CHAPTER_NOTES.md) | [docs/why/ch9.md](docs/why/ch9.md) |

本書記載と挙動が合わない箇所、上記ドキュメントに未記載の差分などを発見された場合は、GitHub Issues で `errata` ラベルを付けて報告いただければ、随時 `CHAPTER_NOTES.md` を更新します。「なぜ嬉しいのか」への補足や反論は `why-discussion` ラベルでフィードバックを歓迎します。

## 各章の概要

| 章 | テーマ | 内容 |
|----|--------|------|
| [ch3](ch3/) | MLflowのインストールと初期設定 | LangGraphを使用したRAG対応QAエージェントのセットアップと実行 |
| [ch4](ch4/) | 可観測性の確保 | MLflow Tracingによるトレーシングと可視化 |
| [ch5](ch5/) | 改善サイクルを加速する | MLflow GenAIの評価機能による品質の体系的評価 |
| [ch6](ch6/) | プロンプトエンジニアリング | Prompt Registryによるバージョン管理、評価、自動最適化 |
| [ch7](ch7/) | 本番環境で動かす | Agent Server、AI Gateway、本番デプロイ |
| [ch8](ch8/) | 監視と運用 | トレーシング、コスト管理、フィードバック、OpenTelemetry連携 |
| [ch9](ch9/) | 実践ケーススタディ | 文書情報抽出、エージェント型RAG、マルチエージェントの実践ノートブック |

## 動作確認済みの MLflow バージョン

| 時点 | 動作確認した版 | 備考 |
| --- | --- | --- |
| 2026年4月 (本書発行時) | MLflow 3.9 | 本書の対象版 |
| 2026年11月 | MLflow 3.17.2 | ch9 のノートブックはこの版で実行確認 |
| 2027年1月 | MLflow 3.19.0 | ch4〜ch8 の `uv.lock` を更新。Python 3.11 以上では 3.19.0、Python 3.10 では 3.18.2 が入る |

各章の `pyproject.toml` の下限は本書の対象版 (`mlflow>=3.9.0`) のままにしており、3.9 でも動く形で修正しています。3.9 から 3.17 までの変更への対応内容と補足サンプルの説明は、各章の `CHAPTER_NOTES.md` の末尾 (2026年11月の項) に書いています。3.10 から 3.17 までの変更をバージョン順にたどった解説は、Qiita 記事「[『MLflowで実践するLLMOps』の出版後、MLflow 3.10〜3.17で変わったことをサンプルコードを直しながらなぞる](https://qiita.com/taka_yayoi/items/e38da57b6ae0baa17bb9)」にまとめています。

### 本書のコードを MLflow 3.10 以降で動かすとき

本書のコードを書き写して動かす場合や、`pip install mlflow` で最新版を入れた環境で動かす場合は、次の箇所がそのままでは動かないか、警告が出ます。本リポジトリのコードはいずれも対応済みです。

| 章 | 本書の箇所 | 起きること | 対処 | 変わった版 |
| --- | --- | --- | --- | --- |
| 第6章 | 6.3.4 項、リスト6.11 (GEPA による最適化) | `ModuleNotFoundError: No module named 'litellm'` | `litellm` を別途インストールする | 3.11 |
| 第7章 | 7.4 節 (Legacy 方式の AI Gateway) | `mlflow gateway start` で `FutureWarning` (非推奨) が出る。動作はする | 7.4 節の新方式 (Tracking Server 統合型) を使う | 3.17.2 で確認 |
| 第8章 | リスト8.9 (トークン使用量の取得) | `mlflow.get_trace()` が None を返す | `mlflow.get_trace()` の前に `mlflow.flush_trace_async_logging()` を呼ぶ | 3.12 |
| 第8章 | リスト8.10 (フィードバックの記録) | LLM の呼び出し直後に記録すると `Trace with ID '...' not found` | `mlflow.log_feedback()` の前に `mlflow.flush_trace_async_logging()` を呼ぶ | 3.12 |
| 第9章 | リスト9.3、リスト9.11、9.3.5 項 | `log_model` の `artifact_path` で非推奨の警告が出る | `artifact_path="model"` を `name="model"` に読み替える | 3.0 |

それぞれの詳しい理由は、各章の `CHAPTER_NOTES.md` の2026年11月の項を参照してください。

このほか、Claude Code などのコーディングエージェントからスクリプトを実行すると、MLflow 3.16 以降では `import mlflow` のときに MLflow のスキルを案内するログが1行出ます。エージェント向けの案内で、処理には影響しません。人がターミナルで実行するときは出ません。各章の `Makefile` では `MLFLOW_DISABLE_AGENT_HINT=1` を設定して、このログを止めています。

### 本書以降の新機能の補足サンプル

本書の発行後に MLflow に追加された機能のうち、各章の内容に関係するものを補足サンプルとして追加しています。いずれも本書の対象版 (3.9) では動きません。

| 章 | 機能 | 必要な版 | 実行 |
| --- | --- | --- | --- |
| 第4章 | スパンのログレベル | 3.13以降 | `make log-level` |
| 第5章 | `@mlflow.test` による評価のリグレッションテスト | 3.14以降 | `make test-regression` |
| 第8章 | トレースに記録される組み込みのコスト (`trace.info.cost`) | 3.10以降 | `make cost-builtin` |
| 第8章 | OpenTelemetry GenAI セマンティック規約でのエクスポート | 3.11以降 | `make otel-semconv` |
| 第8章 | 問題検出 (Issue detection) | 3.11以降 | MLflow UI の「Detect Issues」([ch8/CHAPTER_NOTES.md](ch8/CHAPTER_NOTES.md) に手順) |

## 前提条件

- Python 3.10以上（ch8, ch9は3.11以上）。MLflow 3.19.0 以降は Python 3.11 以上が必要なため、Python 3.10 では MLflow 3.18.2 までが入ります
- [uv](https://docs.astral.sh/uv/)（パッケージマネージャー）
- OpenAI APIキー（チャット用モデルを他プロバイダーに変更した場合も、ドキュメント検索の埋め込みモデルで使用します。詳細は [ch3/CHAPTER_NOTES.md](ch3/CHAPTER_NOTES.md) の3.4節の項を参照）
- Exa APIキー（Web検索機能を使用する場合）

## 環境設定

### 初回セットアップ

1. リポジトリルートで `.env` を作成し、APIキーを設定します（初回のみ）。

```bash
cp .env.template .env
```

`.env` を編集して API キーを入力してください。

```
OPENAI_API_KEY=your-api-key-here
EXA_API_KEY=your-exa-api-key-here
```

2. 作業する章のディレクトリにコピーします。

```bash
cp .env ch3/.env
```

3. 各章のディレクトリに移動し、依存関係をインストールします。

```bash
cd ch3
make install
```

### 別の章に進むとき

ルートの `.env` を再度コピーするだけで済みます。APIキーの再設定は不要です。

```bash
cp .env ch4/.env
cp .env ch5/.env
```

各章のフォルダには章固有の `.env.template` も用意されていますので、そちらを使用することもできます。

### MLflow Tracking Server（第4章以降）

第4章以降では MLflow Tracking Server が必要です。各章の作業前に別ターミナルで起動してください。

```bash
cd chX
uv run mlflow server --host 0.0.0.0 --port 5000
```
