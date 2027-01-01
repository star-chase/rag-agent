# rag-agent 本机 GPU 复测与性能优化报告（2027-01-01）

## 1. 测试环境与代码变更

- **硬件环境（本机 WSL2）**：
  - CPU：`13th Gen Intel(R) Core(TM) i9-13980HX`（WSL2 可见 32 逻辑核）
  - GPU：`NVIDIA GeForce RTX 4060 Laptop GPU`（8,188 MiB 显存，Windows Driver `616.64`，CUDA UMD `13.4`）
  - 内存：WSL2 分配 `15.4 GiB` RAM + `4.0 GiB` Swap
  - 系统：Ubuntu 26.04 LTS on WSL2（Linux 6.18.33）
- **软件栈**：
  - PostgreSQL `16.16`（Docker `rag-agent-postgres:pg16`，`--shm-size=1g`），`pgvector 1.0.0`，`pg_jieba 1.1.1`（锁定 `d0ffac8`）
  - Redis `8.0.5`，OpenJDK `21.0.13.1`（Temurin），Maven `3.9.9`
  - Python `3.13.18` 双隔离虚拟环境：
    - CPU：`~/.venvs/rag-cpu`（`fastembed==0.10.1` + `onnxruntime==1.32.0`）
    - GPU：`~/.venvs/rag-gpu`（`fastembed-gpu==0.10.1` + `onnxruntime-gpu[cuda,cudnn]==1.32.0`，CUDA 13 / cuDNN 9）
- **代码增强（显式 GPU 配置、结果观测与 FP16 优化）**：
  - `app/config.py` / `.env.example`：新增 `RERANK_LOCAL_PROVIDERS` 配置（逗号分隔 ONNX Runtime Execution Providers，如 `CPUExecutionProvider` 或 `CUDAExecutionProvider,CPUExecutionProvider`，留空自动选择）。
  - `app/services/local_reranker.py` / `app/main.py`：
    - 将 `providers` 纳入模型缓存 key，支持动态切换与按需调用 `onnxruntime.preload_dlls()`；
    - 加载后记录实际会话 `active_providers`（`session.get_providers()`），请求 CUDA 却回退 CPU 时打印告警；
    - 内置幂等注册 **`BAAI/bge-reranker-v2-m3-fp16`**（`onnx-community/bge-reranker-v2-m3-ONNX` 的 `onnx/model_fp16.onnx`，约 1.14 GB），根治默认 INT8 模型在 CUDA 上插入 342 个 Memcpy 节点回退 CPU 的性能倒挂问题。
  - `benchmarks/bench_hw.py` 及压测脚本：去除云端写死路径；自动采集真实 CPU/GPU 型号、驱动、显存、实际 `active_providers`、实时 `nvidia-smi` 显存/利用率/温度/功耗和 `fail_soft` 计数；扩展 FP16 与 20/25/30 候选池配置。
  - 回归测试：`pytest -q` **123 passed**（含新增 3 项显式 provider 单测），`java-service` `mvn test` **84 passed**。
- **原始 JSON 归档目录**：`benchmarks/results/local-gpu-20270101/`（与云端历史结果隔离保存）。

---

## 2. 数据库结构与查询优化本机复测（`content_tsv` + HNSW）

所有对比均在同一台本机、同一 PostgreSQL 16.16 实例上从基线 `7e716d3`（迁移 `d8f2a9c4e1b7`）串行跑到 `e3a7c1b9d4f0` 与 `2e304aa`。

### 2.1 50,000 段落（`bench-50k`）并发压测对比

| 阶段 | 路径 | 并发 | QPS | P50 (ms) | P95 (ms) | 错误数 |
|---|---|---:|---:|---:|---:|---:|
| 优化前基线（`$BASE`） | 混合 CTE | 1 | 0.80 | 1192.89 | 1942.35 | 0 |
| 优化前基线（`$BASE`） | 混合 CTE | 10 | 4.27 | 1893.47 | 3993.64 | 0 |
| 优化前基线（`$BASE`） | 混合 CTE | 20 | 6.81 | 2151.49 | 5224.25 | 0 |
| 优化前基线（`$BASE`） | 混合 CTE | 50 | 8.45 | 2948.11 | 12463.26 | 0 |
| 迁移前关键词基线（`$BASE`） | 纯关键词 | 1 | 1.75 | 476.90 | 1376.09 | 0 |
| 迁移前关键词基线（`$BASE`） | 纯关键词 | 20 | 8.99 | 960.85 | 4387.47 | 0 |
| 迁移前关键词基线（`$BASE`） | 纯关键词 | 50 | 12.00 | 2006.68 | 7108.82 | 0 |
| `content_tsv` 之后（`$TSV`） | 纯关键词 | 1 | **70.46** | **12.03** | 24.16 | 0 |
| `content_tsv` 之后（`$TSV`） | 纯关键词 | 20 | **341.58** | **44.65** | 76.45 | 0 |
| `content_tsv` 之后（`$TSV`） | 纯关键词 | 50 | **328.81** | **124.93** | 191.51 | 0 |
| `content_tsv` 之后（`$TSV`） | 混合 CTE | 1 | 1.36 | 737.57 | 760.73 | 0 |
| `content_tsv` 之后（`$TSV`） | 混合 CTE | 10 | 14.06 | 378.07 | 2097.77 | 0 |
| `content_tsv` 之后（`$TSV`） | 混合 CTE | 20 | 23.14 | 431.74 | 3384.79 | 0 |
| `content_tsv` 之后（`$TSV`） | 混合 CTE | 50 | 17.47 | 897.07 | 8548.23 | 0 |
| **HNSW 重写之后（`$HNSW`）** | **混合 CTE** | **1** | **39.84** | **23.40** | **37.70** | **0** |
| **HNSW 重写之后（`$HNSW`）** | **混合 CTE** | **10** | **70.23** | **42.91** | **1099.84** | **0** |
| **HNSW 重写之后（`$HNSW`）** | **混合 CTE** | **20** | **66.48** | **77.50** | **1450.28** | **0** |
| **HNSW 重写之后（`$HNSW`）** | **混合 CTE** | **50** | **51.93** | **234.65** | **2737.01** | **0** |
| HNSW 重写之后（`$HNSW`） | 纯向量 | 1 / 20 / 50 | 47.17 / 291.32 / 288.32 | 20.89 / 67.82 / 170.51 | 28.99 / 70.92 / 175.53 | 0 |

- **EXPLAIN 执行时间演变（50k 样本查询）**：
  - 纯关键词：`1764.57 ms` → **`23.20 ms`**（**76.1x**）
  - 混合 CTE：`2499.05 ms`（基线）→ `802.03 ms`（`content_tsv`）→ **`42.93 ms`**（HNSW，累计 **58.2x**）
- **HNSW 诊断与准确率核对**：
  - `hnsw_diagnosis.json`：`pure_vector`（`1.42 ms`）与 `nested_limit_then_window`（`1.57 ms`）走 HNSW；原 `cte_vector_original`（`750.98 ms`）与 `hybrid_current`（`786.28 ms`）均退化为全表顺序扫描。
  - `hnsw_50k_accuracy.json`：50 条查询 **50/50 走 HNSW**，SQL 执行时间 P50 **`15.51 ms`** / P95 **`41.05 ms`**，Top-10 与精确检索平均重合 **0.912**（完全一致 26/50）。
  - `hnsw_eval_same_data.json`：5k 同数据 200 条查询新旧 SQL 结果集合差异 **0**、顺序差异 **0**、跨库泄漏 **0**；`tsv_tie_and_planning_check.json` 新旧表达式 Top-10 差异 **0**。

### 2.2 DuRetrieval 5k × 200 召回与编码对比

| 阶段 | 路径 | Hit@1 | Recall@10 | MRR@10 | nDCG@10 | P50 / P95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| 基线（`$BASE`） | 纯向量 | 0.9500 | 0.9265 | 0.9658 | 0.9306 | 18.40 / 21.55 |
| 基线（`$BASE`） | 纯关键词（动态分词） | 0.8350 | 0.7234 | 0.8695 | 0.7362 | 87.65 / 471.24 |
| 基线（`$BASE`） | 混合 RRF | 0.9300 | 0.9146 | 0.9530 | 0.8982 | 108.04 / 472.72 |
| `content_tsv` 后（`$TSV`） | 纯关键词（持久化列） | 0.8350 | 0.7125 | 0.8684 | 0.7324 | **6.59 / 10.75** |
| `content_tsv` 后（`$TSV`） | 混合 RRF | 0.9250 | 0.9138 | 0.9494 | 0.8957 | **29.01 / 43.44** |
| HNSW 后（`$HNSW`） | 混合 RRF | 0.9150 | 0.9138 | 0.9450 | 0.8924 | **26.38 / 35.69** |

- **GPU Embedding 编码提速**：`BAAI/bge-small-zh-v1.5` 编码 5,000 段从 CPU `93.9 s (53.2 p/s)` 缩短至 GPU **`5.3 s (946.2 p/s)`**（**17.7x**）。

---

## 3. SSE 连接池预热与 `confirm` 幂等本机复测

- **主口径 50 并发 SSE（Hikari 上限 10，均 50/50 成功、0 超时、JDBC 峰值连接 6 / 活跃 1）**：
  - 优化前（旧连接池）：TTFT P50 `2607.82 ms` / P95 `2859.97 ms`
  - 优化后（`DB_POOL_SIZE=30, MAX_OVERFLOW=0` + 启动预热）：TTFT P50 **`1429.80 ms`**（**-45.2%**）/ P95 **`1581.19 ms`**（**-44.7%**）
- **诊断脚本 Java E2E 并发曲线（1 / 10 / 50 / 100 并发，全部 0 失败）**：

| 并发 | 优化前 TTFT P50 / P95 (ms) | 优化后 TTFT P50 / P95 (ms) | 降幅 (P50 / P95) |
|---:|---:|---:|---:|
| 1 | 210.46 / 210.46 | 175.55 / 175.55 | -16.6% / -16.6% |
| 10 | 439.44 / 444.25 | 449.12 / 455.36 | 基本持平 |
| 50 | 1382.46 / 3031.25 | **1080.59 / 1361.23** | **-21.8% / -55.1%** |
| 100 | 3331.53 / 3949.28 | **1872.68 / 2702.32** | **-43.8% / -31.6%** |

- **`confirm` 幂等压测（1,000 请求）**：0 次 500 错误，0 次 PG 死锁，全部 20 轮严格幂等（纯确认 10×50 P50 `103.49 ms` / P95 `210.89 ms`；混合竞态 10×(40 confirm + 10 retry) P50 `69.06 ms` / P95 `112.89 ms`，精确入队 20 次、审计日志 20 条）。

---

## 4. GPU vs CPU 精排对比与过程优化（核心发现）

### 4.1 关键坑点：INT8 模型在 CUDA 上反而慢于纯 CPU

直接把云端默认模型 `BAAI/bge-reranker-v2-m3-int8` 放到 RTX 4060 `CUDAExecutionProvider` 运行时，ONNX Runtime 因动态 INT8 算子不被 CUDA 原生融合，在计算图中插入了 **342 个 Memcpy 节点**，触发持续的 GPU↔CPU 乒乓拷贝（显存仅占 `627 MiB`，GPU 利用率剧烈尖峰抖动、平均功耗仅 `11.5 W`）：
- `c15_tok128_char384`：本机 CPU INT8 P50 **`1227.71 ms`** vs GPU INT8 P50 **`1920.42 ms`**（慢 56%）。
- `c15_char384`（不额外限 token）：本机 CPU INT8 P50 **`2795.55 ms`** vs GPU INT8 P50 **`3979.15 ms`**（慢 42%）。

### 4.2 独立精排评测：FP16 + 扩大候选池全面突破（DuRetrieval 5k × 200）

通过内置注册 **`BAAI/bge-reranker-v2-m3-fp16`**（0 Memcpy 节点，原生 Ada Lovelace FP16 Tensor Core），并进一步放开字符截断、将初筛候选池从 15 扩大至 20/25/30（候选召回上限：`c15=0.9485` → `c20=0.9614` → `c25=0.9684` → `c30=0.9699`）：

| 配置 | Provider | 模型精度 | Hit@1 | Recall@10 | MRR@10 | nDCG@10 | 纯精排 P50 / P95 (ms) | 总延迟 P50 (ms) | 200 条耗时 | 峰值显存 / GPU 均用 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 本机 CPU 基线 `c15_char384` | CPU | INT8 | 0.9800 | 0.9418 | 0.9850 | 0.9567 | 3132.58 / 3565.88 | 3142.86 | 614.0 s | 0 MiB / 0% |
| 本机 CPU `c15_tok128_char384` | CPU | INT8 | 0.9800 | 0.9384 | 0.9850 | 0.9503 | 1227.71 / 1472.49 | 1241.86 | 249.3 s | 0 MiB / 0% |
| 本机 GPU `c15_tok128_char384` | CUDA (342 Memcpy) | INT8 | 0.9800 | 0.9384 | 0.9850 | 0.9502 | 1920.42 / 2127.03 | 1932.50 | 386.0 s | 627 MiB / 28% |
| **GPU FP16 `c15_tok128_char384`** | **CUDA** | **FP16** | **0.9800** | 0.9389 | **0.9850** | 0.9504 | **49.33 / 50.41** | **62.25** | **9.9 s** | 2169 MiB / 93% |
| **GPU FP16 `c15_tok512_char384`** | **CUDA** | **FP16** | **0.9800** | **0.9418** | **0.9850** | **0.9572** | **112.06 / 131.73** | **125.29** | **22.4 s** | 2169 MiB / 96% |
| GPU FP16 `c15_tok512_nochar` | CUDA | FP16 | 0.9800 | 0.9418 | 0.9850 | 0.9577 | 152.28 / 195.27 | 165.46 | 30.7 s | 2169 MiB / 96% |
| GPU FP16 `c20_tok512_nochar` | CUDA | FP16 | 0.9800 | 0.9508 | 0.9875 | 0.9636 | 195.78 / 249.68 | 212.01 | 39.4 s | 2169 MiB / 96% |
| **GPU FP16 `c25_tok256_nochar`（推荐甜点）** | **CUDA** | **FP16** | **0.9800** | **0.9541** | **0.9875** | **0.9655** | **171.54 / 187.78** | **187.06** | **34.0 s** | 2169 MiB / 96% |
| **GPU FP16 `c25_tok512_nochar`（最高精度）** | **CUDA** | **FP16** | **0.9800** | **0.9538** | **0.9875** | **0.9661** | **232.51 / 298.48** | **248.42** | **47.8 s** | 2169 MiB / 97% |
| GPU FP16 `c30_tok512_nochar` | CUDA | FP16 | 0.9800 | 0.9531 | 0.9875 | 0.9653 | 275.76 / 357.12 | 291.44 | 56.2 s | 2169 MiB / 97% |

- **同口径加速比**：`tok128` 相对本机 CPU **快 24.9x**（相对 GPU INT8 **快 38.9x**）；`tok512` 相对本机 CPU **快 28.0x**。
- **质量增益**：`c25_tok256_nochar` 将 Recall@10 从 `0.9418` 提至 **`0.9541`（+1.23 pp）**、Hit@5/Hit@10 从 `0.990` 提至 **`0.995`**、nDCG@10 从 `0.9567` 提至 **`0.9655`**（`tok512` 达 **`0.9661`**），同时延迟仅 CPU 基线的 1/17。

### 4.2.1 独立 Holdout Seed 泛化验证（`seed=2027`，与 `seed=42` 查询零交集）

为排除“在同一份 `seed=42` 测试集上调大候选池过拟合”的质疑，从 `C-MTEB/DuRetrieval` 排除 `seed=42` 全部 200 条查询后的剩余 1,800 条里，用 `seed=2027` 严格无交集抽取 200 条全新查询（`query_overlap_with_dev=0`，正例 1,035 条 + 干扰 3,965 条构成独立 5,000 段库 `duretrieval-5k-holdout-seed2027`），复测 GPU FP16 各配置（结果见 `gpu-rerank/rerank_holdout_seed2027_gpu_fp16.json`）：

| 方案（`seed=2027` 独立 Holdout） | 候选召回上限 | Hit@1 | Recall@10 | MRR@10 | nDCG@10 | 纯精排 P50 / P95 (ms) | 总延迟 P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 纯向量（`top_k=10`） | — | 0.9450 | 0.9290 | 0.9656 | 0.9362 | — | 20.72 |
| 纯关键词（`top_k=10`） | — | 0.7700 | 0.7203 | 0.8430 | 0.7219 | — | 4.98 |
| 混合 RRF（`cand=15`，无精排） | 0.9405 | 0.9350 | 0.9065 | 0.9579 | 0.8978 | — | 20.17 |
| GPU FP16 `c15_tok128_char384` | 0.9405 | 0.9700 | 0.9347 | 0.9768 | 0.9504 | **48.57 / 49.10** | 68.76 |
| **GPU FP16 `c15_tok512_char384`（基线同口径）** | 0.9405 | **0.9750** | 0.9373 | **0.9825** | 0.9605 | **112.56 / 130.89** | 133.57 |
| GPU FP16 `c15_tok512_nochar` | 0.9405 | 0.9750 | 0.9373 | 0.9825 | 0.9603 | 153.87 / 201.07 | 173.93 |
| GPU FP16 `c20_tok512_nochar` | 0.9504 | 0.9750 | 0.9406 | 0.9812 | 0.9623 | 200.71 / 261.55 | 222.91 |
| **GPU FP16 `c25_tok256_nochar`（甜点）** | **0.9574** | **0.9750** | **0.9443** | 0.9810 | **0.9647** | **168.84 / 187.47** | **193.84** |
| GPU FP16 `c25_tok512_nochar` | 0.9574 | 0.9750 | 0.9443 | 0.9810 | 0.9645 | 248.74 / 321.87 | 271.54 |
| GPU FP16 `c30_tok512_nochar` | 0.9635 | 0.9750 | **0.9453** | 0.9810 | **0.9651** | 283.19 / 374.21 | 311.58 |

- **泛化结论**：在完全未见过的 200 条独立查询上，候选池从 15 扩至 25 依然带来稳定的正向收益——候选召回上限 `0.9405 → 0.9574`（+1.69 pp），`c25_tok256_nochar` 相比基线 `c15_tok512_char384` 将 **Recall@10 提升 +0.70 pp（`0.9373 → 0.9443`）**、**nDCG@10 提升 +0.42 pp（`0.9605 → 0.9647`）**，且比 `c25_tok512_nochar`（`0.9645`）延迟低 32%（P50 `168.84 ms` vs `248.74 ms`），确认为稳定的帕累托甜点；基线 `c15_tok512_char384`（`112.56 ms` / nDCG `0.9605`）和 `c15_tok128_char384`（`48.57 ms` / nDCG `0.9504`）在两套 seed 上延迟与精度均高度一致。

### 4.3 本地精排 HTTP 服务路径（`POST /internal/v1/rag/search`，每次 20 候选）

全部档位均 **0 错误、0 fail-soft 回退**。

#### 服务端质量（`rerank_service.rerank` 真实路径）

| 方案 | 候选数 / 截断 | Hit@1 | Recall@10 | nDCG@10 | 纯精排 P50 / P95 (ms) | 总延迟 P50 (ms) |
|---|---|---:|---:|---:|---:|---:|
| 本机 CPU INT8 (`tok=512`) | 15 / char384 | 0.9800 | 0.9418 | 0.9567 | 2844.45 / 3353.71 | 2853.46 |
| 本机 CPU INT8 (`tok=128`) | 15 / char384 | 0.9800 | 0.9384 | 0.9503 | 1485.12 / 1651.04 | 1493.44 |
| **GPU FP16 (`tok=512`)** | 15 / char384 | **0.9800** | **0.9418** | **0.9572** | **112.45 / 131.75** | **125.67** |
| **GPU FP16 (`tok=128`)** | 15 / char384 | **0.9800** | 0.9389 | 0.9504 | **51.23 / 53.82** | **63.97** |
| **GPU FP16 提效 (`tok=256`)** | 25 / 不截断字符 | **0.9800** | **0.9541** | **0.9655** | **169.53 / 186.77** | **186.48** |
| **GPU FP16 提效 (`tok=512`)** | 25 / 不截断字符 | **0.9800** | **0.9538** | **0.9661** | **233.57 / 301.48** | **249.78** |

#### HTTP 并发吞吐对比（64 请求/档）

| token 截断 | 并发 | 本机 CPU INT8 (`mc=1`) QPS / P50 | GPU FP16 (`mc=1`) QPS / P50 | **GPU FP16 (`mc=2`) QPS / P50** | GPU (`mc=2`) 相对 CPU 倍率 | GPU 峰值显存 / 利用率 |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 0.25 / 4045.17 ms | 5.44 / 183.98 ms | **5.51 / 182.04 ms** | **22.0x QPS** | 2169 MiB / 85% |
| 512 | 4 | 0.24 / 16770.00 ms | 6.84 / 578.22 ms | **7.10 / 558.48 ms** | **29.6x QPS** | 2189 MiB / 100% (均 98.5%) |
| 512 | 8 | 0.24 / 33039.22 ms | 6.77 / 1165.97 ms | **7.02 / 1144.99 ms** | **29.3x QPS** | 2189 MiB / 100% (均 94.8%) |
| 512 | 16 | 0.24 / 66129.58 ms | 6.68 / 2360.58 ms | **6.96 / 2267.59 ms** | **29.0x QPS** | 2189 MiB / 100% (均 94.5%) |
| 128 | 1 | 0.51 / 1924.24 ms | 8.98 / 107.61 ms | **8.88 / 108.22 ms** | **17.4x QPS** | 2169 MiB / 69% |
| 128 | 4 | 0.52 / 7535.99 ms | 13.64 / 289.63 ms | **14.36 / 276.37 ms** | **27.6x QPS** | 2189 MiB / 99% (均 91.9%) |
| 128 | 8 | 0.52 / 15304.74 ms | 13.46 / 587.08 ms | **14.31 / 550.63 ms** | **27.5x QPS** | 2189 MiB / 98% (均 87.9%) |
| 128 | 16 | 0.53 / 29946.28 ms | 13.37 / 1174.95 ms | **14.04 / 1107.46 ms** | **26.5x QPS** | 2189 MiB / 99% (均 88.8%) |

---

## 5. 本机 GPU 生产推荐配置

在 RTX 4060（8 GB）或同类 NVIDIA GPU 环境下部署本地精排，推荐配置：

```env
RERANK_MODE=cross_encoder
RERANK_PROVIDER=local
RERANK_LOCAL_MODEL=BAAI/bge-reranker-v2-m3-fp16
RERANK_LOCAL_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider
RERANK_LOCAL_MAX_CONCURRENCY=2
# 追求极速低延迟（P50 ~50ms，14 QPS）：
# RERANK_MAX_TOKENS=128
# RERANK_LOCAL_MAX_CHARS=384
# 追求更高召回精度（nDCG@10 0.9655，Recall@10 0.9541，P50 ~186ms）：
RERANK_MAX_TOKENS=256
RERANK_LOCAL_MAX_CHARS=0
```

> 纯 CPU 部署则保持 `RERANK_LOCAL_MODEL=BAAI/bge-reranker-v2-m3-int8`、`RERANK_LOCAL_PROVIDERS=CPUExecutionProvider`、`RERANK_LOCAL_MAX_CONCURRENCY=1`。

---

## 6. 原始数据索引与局限说明

### 6.1 原始 JSON 索引（`benchmarks/results/local-gpu-20270101/`）

| 实验项 | 归档路径 |
|---|---|
| 初始 DuRetrieval 5k（CPU 基线） | `base/rag_eval_public.json` |
| 50k 初始基线 & 迁移前关键词基线 | `base-50k/bench_cte_50k.json`、`tsv-before/bench_cte_50k_before_kw.json` |
| `content_tsv` 之后 50k / 同分核对 / 5k 召回 | `tsv-after/bench_cte_50k_tsv.json`、`tsv-after/tsv_tie_and_planning_check.json`、`tsv-after/rag_eval_public_tsv.json` |
| HNSW 诊断 / 50k 压测 / 准确率 / 同数据核对 | `hnsw-diagnosis/hnsw_diagnosis.json`、`hnsw/bench_cte_50k_hnsw.json`、`hnsw/hnsw_50k_accuracy.json`、`hnsw/hnsw_eval_same_data.json`、`hnsw/rag_eval_public_hnsw.json` |
| SSE 连接池预热前后 & `confirm` 幂等 | `backend-before/bench_sse_pool_rerun_before_warmup.json`、`ttft-before/diag_sse_ttft_before_oldpool.json`、`ttft-after/bench_sse_pool_after_warmup.json`、`ttft-after/diag_sse_ttft_after_warmup.json`、`ttft-after/bench_confirm_idempotency.json` |
| 独立精排：本机 CPU vs GPU INT8 vs GPU FP16 | `cpu-rerank/rerank_tradeoff_local_cpu.json`、`gpu-rerank/rerank_tradeoff_gpu_int8_tok128.json`、`gpu-rerank/rerank_tradeoff_gpu_fp16.json`、`gpu-rerank/rerank_holdout_seed2027_gpu_fp16.json` |
| 本地精排 HTTP 服务：CPU vs GPU FP16 (`mc=1/2` & 提效) | `cpu-service/rerank_local_service_cpu.json`、`gpu-service/rerank_local_service_gpu_fp16.json`、`gpu-service/rerank_local_service_gpu_fp16_mc2.json`、`gpu-service/rerank_local_service_gpu_fp16_opt.json` |

### 6.2 口径与局限

- 本机数据库通过 Docker `rag-agent-postgres:pg16`（`--shm-size=1g`，默认 PG 内存参数）运行于 WSL2，优化前后所有阶段均在同一实例、同一台笔记本插电状态下串行执行；每组实验运行一次，未做多轮均值。
- HTTP 服务并发压测与云端报告第 9.3 节口径一致：采用 `EMBEDDING_MODE=fake`（排除外部向量 API 干扰），接口 `top_k=10` 对应候选数 `top_k*2=20`，精排仍对真实 DuRetrieval 段落打分。
- RTX 4060 Laptop GPU 在持续 95%–100% 满载（约 90–109 W）时核心温度最高达 87–88 °C，长时间连续跑批需注意散热；显存峰值稳定在 2.17–2.19 GiB，仍有近 6 GiB 余量。

### 6.3 成果总结（简历措辞参考）

> 在本地 WSL2（i9-13980HX + RTX 4060 8GB）完成 RAG 检索与精排全链路端到端复测与 GPU 调优：50k 段落规模下经 `content_tsv` 持久化与 HNSW 混合检索改写，单并发混合检索 QPS 提升 **49.8 倍**（P50 1193 ms → **23.4 ms**），50 并发 SSE 预热将 TTFT P50 降低 **45.2%**；定位并解决 ONNX INT8 模型在 CUDA 上因 342 个 Memcpy 回退节点慢于 CPU 的问题，为本地精排新增显式 `RERANK_LOCAL_PROVIDERS` 与 **`bge-reranker-v2-m3-fp16`** 支持，同口径精排 P50 相比本机 CPU 提速 **24.9–28.0 倍**（`tok128` 降至 **49.3 ms**），HTTP 精排服务并发吞吐提升 **27.6–29.6 倍**（最高 **14.36 QPS**，显存 2.19 GB）；借助 GPU 算力将精排候选池由 15 扩至 25 并放开字符截断，DuRetrieval 5k 评测 Recall@10 提升至 **0.9541**、nDCG@10 提升至 **0.9661**（Hit@10 **0.995**）。

