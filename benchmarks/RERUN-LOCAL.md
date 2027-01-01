# rag-agent 本机重跑手册（Windows + WSL2）

编写日期：2027-01-01（UTC+8）。对应代码：`feat/cpu-rerank-ttft`，`5eb2d3a`。
用户开发环境：Windows + WSL2（Linux）。下文命令除特别注明外，都在 WSL2 的 Ubuntu（建议 24.04）里执行，不要在 Windows 原生 PowerShell 里直接跑 Python 压测脚本。

本手册是按脚本、报告 `benchmarks/REPORT-20261231.md` 和云电脑上的实际环境整理的。云电脑是 Debian 13、8 核 Xeon、15 GiB 内存、无 GPU。**整套步骤没有在用户的 WSL2 和 RTX 4060 上实测过**，尤其是第 2 节的安装步骤。

本手册里的全部实验都使用本地公开数据集、本地模型和本地 mock LLM，**不需要 DEEPSEEK_API_KEY，也不会调用付费 API**。

## 1. 总览

### 1.1 分支和提交

```text
main 7e716d3
  └─ feat/large-scale-eval-and-bench（PR #4，已 push）
       ├─ e3031eb  评测/压测脚本 + content_tsv 持久化
       ├─ b49dea5  补充 tsv 同分排序核对脚本和报告
       └─ 2e304aa  混合检索向量分支走 HNSW
            └─ feat/cpu-rerank-ttft（截至本文编写时未 push）
                 ├─ 7d9b69c  CPU 精排取舍实验 + SSE 首字延迟修复
                 └─ 5eb2d3a  本地精排接入服务
                       └─ 本手册所在的后续文档提交
```

**用户本机从 GitHub 拉不到没有 push 的提交。** `7d9b69c`、`5eb2d3a` 和本手册都还只在云电脑本地。只拉 `feat/large-scale-eval-and-bench` 能跑报告第一到第六节，跑不了第七到第九节。先二选一：

- 方案 A：先由云端把 `feat/cpu-rerank-ttft` 分支 push 到 GitHub（本次没有 push），然后本机执行：

```bash
mkdir -p ~/projects && cd ~/projects
git clone https://github.com/star-chase/rag-agent.git
cd rag-agent
git switch feat/cpu-rerank-ttft
```

- 方案 B：不想 push，就用 git bundle 传文件。云电脑上生成完整 bundle：

```bash
cd /workspace/work/rag-agent-bench
git bundle create /tmp/rag-agent-cpu.bundle feat/cpu-rerank-ttft feat/large-scale-eval-and-bench
```

  把文件复制到 E 盘后，本机克隆：

```bash
mkdir -p ~/projects && cd ~/projects
git clone -b feat/cpu-rerank-ttft "/mnt/e/AI Tools/rag-agent/rag-agent-cpu.bundle" rag-agent
cd rag-agent
git branch --track feat/large-scale-eval-and-bench origin/feat/large-scale-eval-and-bench 2>/dev/null || \
  git branch feat/large-scale-eval-and-bench 2e304aa
git remote set-url origin https://github.com/star-chase/rag-agent.git
```

不要用浅克隆（`--depth 1`）：`run_hnsw_eval_same_data.py` 会执行 `git show b49dea5:app/services/rag_service.py`。核对：

```bash
git log --oneline -7
git cat-file -e 5eb2d3a^{commit} && echo "5eb2d3a ok"
```

### 1.2 各阶段的工作目录

`main` 上没有评测脚本，所以要复现最初的基线，需要把最新的评测脚本放到旧版本的应用代码上运行。下面用独立的 git worktree，互不覆盖结果。

| 阶段 | 目录变量 | 应用代码提交 | rag_agent_bench 的迁移版本 |
|---|---|---|---|
| 优化前基线 | `$BASE` | `7e716d3` | `d8f2a9c4e1b7` |
| content_tsv 之后、HNSW 之前 | `$TSV` | `b49dea5`（诊断和 SSE 旧连接池也用它） | `e3a7c1b9d4f0` |
| HNSW 之后、连接池预热之前 | `$HNSW` | `2e304aa` | `e3a7c1b9d4f0` |
| 最新 | `$REPO` | `feat/cpu-rerank-ttft` | `e3a7c1b9d4f0` |

SSE 旧代码基线可以用 `$HNSW`，但 `$TSV` 和 `$HNSW` 的连接池都是旧实现。

### 1.3 推荐执行顺序

报告章节编号和最佳执行顺序不完全一样。建议按下面的顺序串行跑，**任何时刻只跑一个实验**：

1. 基线 `$BASE`：4.1 初始 DuRetrieval 评测 → 4.3 初始 50k 压测 → 4.4 迁移前关键词基线。迁移前也可以先跑 4.2。
2. 两个数据库升级到 head。
3. `$TSV`：4.4 tsv 之后的 50k 和同分核对 → 4.3 之后的 HNSW 诊断（4.6）。
4. `$HNSW`：4.5 HNSW 50k 压测 → 4.6 准确率和同数据对照。
5. 4.2 SSE 连接池 / confirm，以及 4.8 首字延迟前后对比。
6. 4.7 精排取舍 → 4.9 本地精排服务路径。
7. 以上全部用 CPU 环境；最后再做第 5 节的 GPU 对照。

全部跑完，云电脑上主要耗时在精排：16 个精排配置的打分循环合计约 84.5 分钟，本地精排 HTTP 并发测试约 14.6 分钟。完整跑一遍建议预留 **3–4 小时以上**，下载模型和安装依赖另算。只想快速复现核心结论，可以先跑 4.1、4.3 到 4.6，以及 4.7 的两个核心配置。

## 2. 环境搭建（WSL2 Ubuntu）

### 2.1 存储位置和取舍

- `/mnt/e/AI Tools/...` 是从 WSL 访问 Windows 的 E 盘。大量小文件、随机读写经过这层会慢很多；Hugging Face 缓存还依赖符号链接和硬链接，Windows 挂载盘上更容易出问题。fastembed 0.10.1 在加载模型失败时也会提示使用支持硬链接的可写缓存目录。
- 所以**仓库、Python 虚拟环境、模型缓存、PostgreSQL 数据和正在写入的日志，建议放在 WSL 自己的 ext4 文件系统**（例如 `~` 下）。跑完后再把结果和日志归档到 `"/mnt/e/AI Tools/rag-agent/..."`。
- 如果只把缓存放在 WSL ext4 中，而 WSL 的虚拟磁盘 `ext4.vhdx` 仍在 C 盘，这些数据最终还是会占 C 盘。要让运行时速度快、又不占 C 盘，**把整个 WSL 发行版的 vhdx 迁到 E 盘**。

迁移前先停止 PG 和 Redis，并做好备份。在 Windows PowerShell 中：

```powershell
wsl -l -v
wsl --version
wsl --shutdown
# 新版 WSL（2.5 及以上）支持 wsl --manage；如果没有 --move，用下面的导出/导入方式
wsl --help
wsl --manage Ubuntu --move "E:\AI Tools\WSL\Ubuntu"
```

不支持 `--move` 时，可以用 `wsl --export` 导出到 E 盘，再用 `wsl --import` 导入为新发行版（导入前保留原发行版，确认新发行版可用后再处理旧的；导入后的默认用户需要检查 `/etc/wsl.conf`）。发行版名称以 `wsl -l -v` 显示为准。迁移步骤未在本机验证。

折中办法：暂时不迁移 WSL，就把运行时缓存放在 WSL ext4，只下载必需的两个模型；额外的小模型对照可以少跑几个。云电脑上完整的 fastembed 缓存约 3.9 GB（含全部对照模型），Hugging Face 数据集缓存约 63 MB，`rag_agent_bench` 数据库约 861 MB。建议至少预留 10 GB。

### 2.2 统一环境变量

把下面内容保存到 `~/rag-bench-env.sh`。每次打开新终端先执行 `source ~/rag-bench-env.sh`。路径 `/mnt/e/AI Tools` 含空格，使用时要加引号。

```bash
export REPO="$HOME/projects/rag-agent"
export BASE="$HOME/projects/rag-agent-base"
export TSV="$HOME/projects/rag-agent-tsv"
export HNSW="$HOME/projects/rag-agent-hnsw"
export RAG_VENV="$HOME/.venvs/rag-cpu"
export RAG_STATE="$HOME/rag-bench-state"
export SAVED="$HOME/rag-bench-state/saved"
export HF_HOME="$HOME/rag-bench-cache/huggingface"
export FASTEMBED_CACHE_PATH="$HOME/rag-bench-cache/fastembed"
export PIP_CACHE_DIR="$HOME/rag-bench-cache/pip"
export PATH="/usr/lib/postgresql/16/bin:$PATH"
mkdir -p "$RAG_STATE/pglog" "$RAG_STATE/redis" "$SAVED/logs" "$HF_HOME" "$FASTEMBED_CACHE_PATH" "$PIP_CACHE_DIR"
source "$RAG_VENV/bin/activate" 2>/dev/null || true
unset DATABASE_URL HF_HUB_OFFLINE TESTING DB_POOL_SIZE DB_MAX_OVERFLOW DB_WARM_JIEBA_ON_STARTUP

# 本地精排并发脚本会强制让服务进程使用 /tmp/fastembed_cache，这里把它指到上面的缓存
if [ ! -e /tmp/fastembed_cache ]; then
  ln -s "$FASTEMBED_CACHE_PATH" /tmp/fastembed_cache
fi

runb() {
  local label="$1"; shift
  mkdir -p benchmarks/results/logs
  echo "[run] $(pwd) commit=$(git rev-parse --short HEAD) :: $*"
  ( set -o pipefail; time python -u "$@" 2>&1 | tee "$SAVED/logs/$label.log" )
}

save() {
  local label="$1"; shift
  mkdir -p "$SAVED/$label"
  for f in "$@"; do cp "benchmarks/results/$f" "$SAVED/$label/"; done
  git rev-parse HEAD > "$SAVED/$label/commit-$1.txt"
}
```

第一次创建虚拟环境之前，source 时的激活会静默跳过。缓存变量名是 `FASTEMBED_CACHE_PATH`；不设置时 fastembed 默认用系统临时目录下的 `fastembed_cache`。如果 `/tmp/fastembed_cache` 已经是一个真实目录，`readlink -f /tmp/fastembed_cache` 可以查看它实际指向哪里，需要手动处理，避免下载两份模型。

首次运行需要联网访问 Hugging Face 下载数据集和模型，所以先不要设置 `HF_HUB_OFFLINE=1`。缓存下载完整后可以 `export HF_HUB_OFFLINE=1`。`benchmarks/data/` 不是必需的，脚本直接通过 Hugging Face 下载。

### 2.3 PostgreSQL 16、pgvector、pg_jieba

云电脑没有保留一键安装脚本。它的做法记录在云端的环境测试记录和仓库的 `docker/postgres/Dockerfile` 中：PostgreSQL 16.16 和 pgvector 来自 PGDG apt 包，pg_jieba 从源码编译。下面把同样的做法搬到 Ubuntu，并建立一个只给压测用的独立 PG 实例。

```bash
sudo apt update
sudo apt install -y build-essential cmake git ca-certificates curl \
  python3 python3-venv python3-pip openjdk-21-jdk maven \
  redis-server redis-tools procps util-linux locales
sudo apt install -y postgresql-common
sudo /usr/share/postgresql-common/pgdg/apt.postgresql.org.sh -y
sudo apt install -y postgresql-16 postgresql-client-16 postgresql-16-pgvector \
  postgresql-server-dev-16 libpq-dev

/usr/lib/postgresql/16/bin/postgres --version
/usr/lib/postgresql/16/bin/pg_config --version
```

安装 PostgreSQL 时可能自动创建默认的 `main` 集群。查看 `pg_lsclusters`；如果它占着 5432，在不影响已有数据的前提下停掉它，或者把已有实例换到别的端口。压测脚本写死连接 `127.0.0.1:5432`。

```bash
pg_lsclusters
# 仅在确认默认集群不需要时执行：
# sudo pg_ctlcluster 16 main stop
```

编译 pg_jieba，固定到云电脑使用的提交：

```bash
mkdir -p ~/src && cd ~/src
git clone https://github.com/jaiminpan/pg_jieba.git
cd pg_jieba
git checkout d0ffac8028328b2566a889ff4db3d74ba63d1b42
git submodule update --init --recursive

cmake -S ~/src/pg_jieba -B ~/src/pg_jieba/build \
  -DPostgreSQL_PG_CONFIG=/usr/lib/postgresql/16/bin/pg_config \
  -DPostgreSQL_INCLUDE_DIR=/usr/include/postgresql \
  -DPostgreSQL_TYPE_INCLUDE_DIR=/usr/include/postgresql/16/server \
  -DPostgreSQL_LIBRARY=/usr/lib/x86_64-linux-gnu/libpq.so \
  -DCMAKE_CXX_FLAGS="-Wall -std=c++11"
cmake --build ~/src/pg_jieba/build -j"$(nproc)"
sudo cmake --install ~/src/pg_jieba/build

ls /usr/lib/postgresql/16/lib/pg_jieba.so \
   /usr/share/postgresql/16/extension/pg_jieba.control \
   /usr/share/postgresql/16/extension/pg_jieba--1.1.1.sql \
   /usr/share/postgresql/16/tsearch_data/jieba*
```

- 一定要显式指定 `PostgreSQL_PG_CONFIG`。云电脑上第一次编译时，`/usr/bin/pg_config` 指向了 PG19，pg_jieba 被装进了错误的目录。
- 安装不要提前中断。云电脑上曾因安装中断漏掉 `jieba_user.dict`，导致 `CREATE EXTENSION pg_jieba` 时 PG 崩溃。
- 新版 CMake 如果因为 `cmake_minimum_required(VERSION 2.8.0 ...)` 报兼容错误，可以在 cmake 配置命令后加 `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` 再试。云电脑使用 CMake 3.31.6，没有遇到这个问题。
- 不需要设置 `shared_preload_libraries`。云电脑上会有一条 NOTICE，分词本身可用。
- pgvector 迭代扫描需要 `hnsw.iterative_scan`（pgvector 0.8 起提供）。云电脑本次使用 pgvector 1.0.0。应使用 PGDG 的 `postgresql-16-pgvector`。

初始化专用数据库实例（只做一次）。普通用户执行 `initdb`，不要用 root：

```bash
source ~/rag-bench-env.sh
printf 'rag\n' > "$RAG_STATE/pwfile"
/usr/lib/postgresql/16/bin/initdb -D "$RAG_STATE/pgdata" -U rag \
  --pwfile="$RAG_STATE/pwfile" --auth-local=scram-sha-256 --auth-host=scram-sha-256 \
  --encoding=UTF8 --locale=C.UTF-8
rm "$RAG_STATE/pwfile"

/usr/lib/postgresql/16/bin/pg_ctl -D "$RAG_STATE/pgdata" -l "$RAG_STATE/pglog/postgres.log" \
  -o "-p 5432 -k /tmp -c listen_addresses=127.0.0.1" start
```

这里的 `rag` / `rag` 只是本机压测数据库的固定账号，所有压测脚本都把它写死了。`rag` 是该实例的超级用户，和云电脑一致，迁移时可以创建扩展、读取连接状态。这个实例只监听本机。

如果更想用 Docker，仓库里有 `docker/postgres/Dockerfile`。可以在 `~/projects/rag-agent` 执行 `docker compose build postgres` 和 `docker compose up -d postgres redis`，再用 `docker exec rag-agent-postgres-1 ...` 建库。注意 Docker 方式不能和上面的本机 PG/Redis 同时占用端口，脚本调用的 `psql` 和 `redis-cli` 仍要装在 WSL 里。compose 里的 Redis 是 7，云电脑用的是 8.0.2。

### 2.4 Redis

```bash
source ~/rag-bench-env.sh
ss -ltn | grep -E ':(5432|6379|8000|8010|8080|18081)\b' || true

# apt 安装后如果系统 Redis 已经启动，可停止它，改用下面的专用实例：
# sudo service redis-server stop

redis-server --bind 127.0.0.1 --port 6379 --dir "$RAG_STATE/redis" \
  --daemonize yes --pidfile "$RAG_STATE/redis.pid" --logfile "$RAG_STATE/pglog/redis.log"
redis-cli ping
redis-server --version
```

压测使用 Redis DB 0、1、2。`run_backend_sse_and_confirm_bench.py` 会删除 DB 1 里的 `celery` 队列，所以请用专用 Redis，并且**不要启动 Celery worker**，否则队列计数会对不上。Ubuntu 自带的 Redis 版本可能不是 8.0.2；如果需要完全一致的版本，可以用 Docker 的 `redis:8.0.2`（端口 6379）。这些实验只用到基础命令、Lua 和列表操作。

### 2.5 Python 虚拟环境和依赖

云电脑运行的是 Python 3.13.5；Dockerfile 和 CI 使用 Python 3.12。Ubuntu 24.04 自带 Python 3.12，可以直接用。

```bash
mkdir -p ~/.venvs
python3 -m venv ~/.venvs/rag-cpu
source ~/rag-bench-env.sh
cd "$REPO"
python -m pip install -U pip
python -m pip install -r requirements.txt
# 下面这些评测依赖不在 requirements.txt 里
python -m pip install fastembed==0.10.1 onnxruntime==1.32.0 numpy==2.6.0 pyarrow==27.0.0 \
  huggingface_hub==2.9.0 tokenizers==1.0.1
python --version
python -c "import fastembed, onnxruntime; print(fastembed.__file__); print(onnxruntime.get_available_providers())"
```

可选：诊断脚本的 `--pyspy` 需要 `py-spy`，用到时再执行 `python -m pip install py-spy`。

### 2.6 JDK 和 Maven

云电脑：Java 21.0.13.1（OpenJDK），Maven 3.9.9。`java-service/pom.xml` 要求 Java 21，Spring Boot 3.4.5。

```bash
source ~/rag-bench-env.sh
java -version
mvn -version
cd "$REPO"
mvn -B -f java-service/pom.xml -DskipTests package
ls -l java-service/target/rag-business.jar
```

其他 worktree 的 Java 代码没有差异，可以直接复制 jar，不必重复构建：

```bash
for d in "$BASE" "$TSV" "$HNSW"; do
  [ -d "$d" ] && mkdir -p "$d/java-service/target" && cp "$REPO/java-service/target/rag-business.jar" "$d/java-service/target/"
done
```

脚本会自动启动和关闭 Java（8080）、Python（8000）、mock LLM（18081），并设置数据库、Redis 和内部令牌，不需要手动启动服务。Java 默认配置在 `java-service/src/main/resources/application.yml`，脚本把 HikariCP 覆盖为上限 10、最小空闲 2、超时 5000 ms。Maven 本地仓库默认在 `~/.m2/repository`；要指定位置可加 `-Dmaven.repo.local=...`。

### 2.7 修改云电脑上写死的路径

部分脚本写死了云电脑路径。下面创建各个阶段的 worktree，复制最新脚本，并只在本机工作区里改路径。**这些修改仅供本机运行，不要提交。**

| 文件 | 写死的内容 |
|---|---|
| `benchmarks/run_backend_sse_and_confirm_bench.py` 第 27–28 行 | `/workspace/repos-venv/rag/bin/python`、`/workspace/repos-venv/rag/bin/uvicorn` |
| `benchmarks/diag_sse_ttft.py` 第 33 行 | `/workspace/repos-venv/rag/bin/py-spy`（仅 `--pyspy` 使用） |
| `benchmarks/run_rerank_local_service.py` 第 132 行 | `/workspace/repos-venv/rag/bin/uvicorn` |
| `benchmarks/run_rerank_local_service.py` 第 130 行 | HTTP 服务强制 `FASTEMBED_CACHE_PATH=/tmp/fastembed_cache`，用 2.2 的软链接解决 |
| `benchmarks/run_tsv_tie_check.py` 第 7 行 | `/workspace/work/rag-agent-bench` |
| `benchmarks/patch_50k_explain.py` 第 9、53 行 | `/workspace/work/rag-agent-bench` |

```bash
source ~/rag-bench-env.sh
cd "$REPO"
git worktree add --detach "$BASE" 7e716d3
git worktree add --detach "$TSV" b49dea5
git worktree add --detach "$HNSW" 2e304aa

python - <<'PY'
import os, shutil
from pathlib import Path

repo = Path(os.environ["REPO"])
venv = os.environ["RAG_VENV"]
for name in ["REPO", "BASE", "TSV", "HNSW"]:
    root = Path(os.environ[name])
    dst = root / "benchmarks"
    (dst / "results" / "logs").mkdir(parents=True, exist_ok=True)
    if root != repo:
        for p in (repo / "benchmarks").glob("*.py"):
            shutil.copy2(p, dst / p.name)
    for p in dst.glob("*.py"):
        s = p.read_text(encoding="utf-8")
        t = s.replace("/workspace/repos-venv/rag", venv)
        t = t.replace("/workspace/work/rag-agent-bench", str(root))
        if t != s:
            p.write_text(t, encoding="utf-8")
    print("prepared", root)
PY
```

之后补复制 Java jar：执行 2.6 最后那段复制命令。每次运行后，把结果用 `save` 另存一份；仓库里已提交的原始 JSON 随时可以用 `git show 5eb2d3a:benchmarks/results/<文件名>` 查看。

### 2.8 每次重启 WSL 后

```bash
source ~/rag-bench-env.sh
/usr/lib/postgresql/16/bin/pg_ctl -D "$RAG_STATE/pgdata" status || \
/usr/lib/postgresql/16/bin/pg_ctl -D "$RAG_STATE/pgdata" -l "$RAG_STATE/pglog/postgres.log" \
  -o "-p 5432 -k /tmp -c listen_addresses=127.0.0.1" start
redis-cli ping 2>/dev/null || \
redis-server --bind 127.0.0.1 --port 6379 --dir "$RAG_STATE/redis" \
  --daemonize yes --pidfile "$RAG_STATE/redis.pid" --logfile "$RAG_STATE/pglog/redis.log"
```

停止 PG：`/usr/lib/postgresql/16/bin/pg_ctl -D "$RAG_STATE/pgdata" stop`。停止专用 Redis：`kill "$(cat "$RAG_STATE/redis.pid")"`。

### 2.9 GPU（RTX 4060，8GB）

1. 在 **Windows** 安装或更新 NVIDIA 驱动（CUDA 13 需要较新的驱动）。WSL 里**不要**安装 Linux 版 NVIDIA 显示驱动。
2. 在 WSL 里运行 `nvidia-smi`，应看到 RTX 4060 和驱动版本。
3. 先用 2.5 的 CPU 环境跑完所有 CPU 对照，再建一个单独的 GPU 虚拟环境。`onnxruntime` 和 `onnxruntime-gpu` 都提供同名模块，不要混装。

```bash
python3 -m venv ~/.venvs/rag-gpu
source ~/rag-bench-env.sh
source ~/.venvs/rag-gpu/bin/activate
cd "$REPO"
python -m pip install -U pip
python -m pip install -r requirements.txt
python -m pip install fastembed-gpu==0.10.1 "onnxruntime-gpu[cuda,cudnn]==1.32.0" \
  numpy==2.6.0 pyarrow==27.0.0 huggingface_hub==2.9.0 tokenizers==1.0.1
python -m pip list | grep -E 'onnxruntime|fastembed'
```

`onnxruntime-gpu==1.32.0` 的 `cuda` 和 `cudnn` 附加依赖是 CUDA 13 和 cuDNN 9。如果 Windows 驱动不支持 CUDA 13，先升级 Windows 驱动。如果列表里出现了 `onnxruntime`，用 `python -m pip uninstall -y onnxruntime` 卸载后重新安装 GPU 包。

验证 CUDA：`get_available_providers()` 只能说明编译时带了哪些 provider，还要实际加载模型看会话使用的 provider。

```bash
nvidia-smi
python - <<'PY'
import onnxruntime as ort
from fastembed.rerank.cross_encoder import TextCrossEncoder

print("available:", ort.get_available_providers())
if hasattr(ort, "preload_dlls"):
    ort.preload_dlls()
ce = TextCrossEncoder(
    model_name="BAAI/bge-reranker-v2-m3-int8",
    threads=8,
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)
print(list(ce.rerank("国家法定节假日共多少天", ["法定节假日包括元旦、春节等。"])))
actual = ce.model.model.get_providers()
print("actual session:", actual)
assert actual[0] == "CUDAExecutionProvider", "CUDA 未生效，查看上面的 ONNX Runtime 报错"
PY
```

**当前代码对 GPU 的支持：** `app/services/local_reranker.py` 的 `_load_model()` 只传 `model_name` 和 `threads`，`app/config.py` 和 `.env.example` 都没有 GPU 配置项。fastembed 0.10.1 的 `cuda` 参数默认是 `Device.AUTO`：只要 `CUDAExecutionProvider` 在可用列表里，它就会尝试使用 CUDA。因此装好 GPU 包后，现有代码**可能自动使用 GPU**，但这不是显式配置，服务也不会记录实际 provider；CUDA 初始化失败时可能回退到 CPU。这只是根据源码得出的判断，云电脑没有 GPU，未实测。

要可靠地切换 CPU/GPU，需要（本手册没有改代码）：

- 在 `app/config.py`、`.env.example` 增加例如 `RERANK_LOCAL_PROVIDERS` 的配置，允许 `CPUExecutionProvider` 或 `CUDAExecutionProvider`。
- 在 `local_reranker._load_model()` 中把 `providers=[...]` 传给 `TextCrossEncoder`，把该配置加入模型缓存的 `key`，并记录 `_model.model.model.get_providers()`。
- 独立评测脚本里的 `TextCrossEncoder(...)` 和 `TextEmbedding(...)` 也要分别传入 `providers`，才能单独控制 embedding 和精排。
- 把实际 provider、显卡型号写进结果 JSON。现在 `run_rag_eval.py` 的 `get_cpu_info()` 固定写 `"gpu": None`。

## 3. 建库和迁移

先启动 PG 和 Redis。迁移链：`17925b6e1dbf` → `a8c4e2f91b30` → `c5e1d7a3b9f2` → `d8f2a9c4e1b7` → `e3a7c1b9d4f0`（head）。`app/config.py` 会读取当前目录的 `.env`，默认数据库是 `rag_agent`，所以每次执行 Alembic 都显式传入 `DATABASE_URL`。本手册建议压测目录里不要放 `.env`。

| 数据库 | 用途 |
|---|---|
| `rag_agent_bench` | 主压测库。50k 脚本、后端 SSE 脚本写死使用它 |
| `rag_agent_alembic_chk` | 独立的 5k 召回复核库，对应报告第六节 |
| `rag_agent_test` | pytest 专用。pytest 启动时会删除并重建该库的全部表，结束时再删除；不存在时会自动创建 |

```bash
source ~/rag-bench-env.sh
export PGPASSWORD=rag   # 仅本机压测库

for db in rag_agent_bench rag_agent_alembic_chk rag_agent_test; do
  psql -h 127.0.0.1 -U rag -d postgres -v ON_ERROR_STOP=1 -c "CREATE DATABASE $db OWNER rag;"
  psql -h 127.0.0.1 -U rag -d "$db" -v ON_ERROR_STOP=1 \
    -c "CREATE EXTENSION IF NOT EXISTS vector;" \
    -c "CREATE EXTENSION IF NOT EXISTS pg_jieba;"
done

cd "$REPO"
python -m alembic heads

# 要复现优化前基线：主库先停在 content_tsv 之前
DATABASE_URL=postgresql+asyncpg://rag:rag@127.0.0.1:5432/rag_agent_bench python -m alembic upgrade d8f2a9c4e1b7
DATABASE_URL=postgresql+asyncpg://rag:rag@127.0.0.1:5432/rag_agent_alembic_chk python -m alembic upgrade d8f2a9c4e1b7

psql -h 127.0.0.1 -U rag -d rag_agent_bench \
  -c "SELECT extname, extversion FROM pg_extension;" \
  -c "SELECT * FROM alembic_version;" \
  -c "SELECT to_tsvector('jiebacfg', '国家法定节假日共多少天');"
unset PGPASSWORD
```

只想测最新版本，可以直接把主库 `upgrade head`。基线跑完后升级（在 `$REPO` 执行）：

```bash
cd "$REPO"
for db in rag_agent_bench rag_agent_alembic_chk; do
  time DATABASE_URL=postgresql+asyncpg://rag:rag@127.0.0.1:5432/$db python -m alembic upgrade head
done
```

`e3a7c1b9d4f0` 会新增 `content_tsv` STORED 生成列和 `idx_chunks_content_tsv`，并删除旧的 `idx_chunks_content_jieba`。已有 5 万段数据时，迁移需要重写整张表并重新分词，耗时没有单独记录。

如果已经升级，想回头测基线：先确认主库只是压测数据，再在 `$REPO` 执行带主库 `DATABASE_URL` 的 `python -m alembic downgrade d8f2a9c4e1b7`，然后切到 `$BASE`。

### 回归测试（可选，在最新版本和 head 数据库上）

```bash
source ~/rag-bench-env.sh
cd "$REPO"
python -m pytest -q
mvn -B -f java-service/pom.xml test
```

云电脑最新结果：pytest 120 passed，Java 84 个测试全部通过。

## 4. 各实验复现命令

所有命令默认已经 `source ~/rag-bench-env.sh`。`runb <日志名> benchmarks/<脚本>.py [参数]` 就是 `python -u ...`，同时记录耗时并写日志到 `$SAVED/logs/`。输出文件默认都在当前工作目录的 `benchmarks/results/`。

预计耗时按云电脑 CPU 的记录估算，不含首次下载。本手册的基准数字都从对应 JSON 读取，仅供参考；本机前后对比要用本机数据。

两个数据注意事项：

- 新建的主库上，**第一次运行 `run_rag_eval.py` 会创建 user id=1 和知识库 `duretrieval-5k`，id=1**。`run_rerank_local_service.py concurrency` 写死请求 `kb_id=1, user_id=1`。所以先在主库跑 4.1，之后主库不要再重跑 `run_rag_eval.py` 或 `run_rag_eval_tsv.py`。
- `run_rag_eval.py` 和 `run_rag_eval_tsv.py` 会删除 `bench-eval@example.com` 用户。50k 知识库 `bench-50k` 属于同一个用户，会被级联删除。`run_rag_eval_hnsw.py` 会保留其他知识库，但仍会重建 5k 知识库并改变其 id。后续 5k 召回复核一律指向 `rag_agent_alembic_chk`。
- 运行前确认没有导出会覆盖默认值的变量。多个脚本用 `os.environ.setdefault` 设置数据库和模式，已有的环境变量或 `.env` 会改变行为。

### 4.1 DuRetrieval 评测（报告第一节）

C-MTEB/DuRetrieval + qrels dev，seed 42，5,000 段 × 200 查询。会自动下载数据集、`BAAI/bge-small-zh-v1.5` 和 `BAAI/bge-reranker-v2-m3-int8`。

```bash
cd "$BASE"
runb 01-rag-eval-base benchmarks/run_rag_eval.py
save base rag_eval_public.json
```

- 预计耗时：约 12–20 分钟。编码 5,000 段和写入数据库的时间另计；精排 200 条按 JSON 中精排均值 2116.64 ms 约 7 分钟。
- 产出：`rag_eval_public.json`。
- 云电脑结果（混合 + 精排的纯精排 P50 / P95 为 1473.95 / 4352.90 ms）：

| 文件 | 方案 | Hit@1 | Recall@10 | MRR@10 | nDCG@10 | P50 / P95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| `rag_eval_public.json` | 纯向量 | 0.9500 | 0.9265 | 0.9658 | 0.9306 | 16.65 / 19.11 |
| `rag_eval_public.json` | 纯关键词 | 0.8400 | 0.7230 | 0.8744 | 0.7391 | 122.81 / 632.28 |
| `rag_eval_public.json` | 混合 RRF | 0.9250 | 0.9154 | 0.9502 | 0.8967 | 155.49 / 718.17 |
| `rag_eval_public.json` | 混合 + 精排 | 0.9750 | 0.9390 | 0.9825 | 0.9532 | 1769.73 / 4570.04 |

这个数据集上，不加精排的混合检索不如纯向量检索。

### 4.2 SSE 连接池和 confirm 幂等（报告 2.1、2.3）

一个脚本连续跑两个实验，自动启停三个服务。需要对应目录有 `java-service/target/rag-business.jar`。

```bash
cd "$HNSW"          # 旧连接池，接近最初报告的配置
runb 02-backend-before benchmarks/run_backend_sse_and_confirm_bench.py
save backend-before bench_sse_pool.json bench_confirm_idempotency.json

cd "$REPO"          # 最新代码
runb 02-backend-latest benchmarks/run_backend_sse_and_confirm_bench.py
save backend-latest bench_sse_pool.json bench_confirm_idempotency.json
```

- 预计耗时：每次约 1 分钟，包括启动服务。JSON 中 SSE 阶段墙钟约 3.3–7.9 秒，confirm 阶段只有几秒。
- 产出：`bench_sse_pool.json`、`bench_confirm_idempotency.json`；服务日志在 `benchmarks/results/logs/`。每次运行会新建一个含 3 条 chunk 的知识库，4.6 的 HNSW 诊断需要这样一个知识库。
- 脚本的 Python 健康检查只等 30 秒。新连接池启动时要预热 30 个连接；如果机器较慢导致超时，先看 `benchmarks/results/logs/python_ai.log`。

云电脑结果（`bench_sse_pool.json`，2026-12-31）：50 并发、Hikari 上限 10，50/50 成功；JDBC 总连接峰值 6，活跃峰值 1，idle in transaction 峰值 0，连接超时 0；TTFT P50 / P95 4314.47 / 5472.16 ms。

`bench_confirm_idempotency.json`：共 1,000 次请求，500 错误 0 次，死锁 0 次，全部轮次严格幂等。

| 场景 | 请求 | 状态码 | Celery 入队 | 审计记录 | P50 / P95 / P99 (ms) |
|---|---:|---|---:|---:|---:|
| 纯确认 10×50 | 500 | 200 × 500 | 10 | 10 | 90.46 / 164.82 / 193.85 |
| 混合 10×(40 confirm + 10 retry) | 500 | confirm 200 × 400；retry 409 × 100 | 10 | 10 | 53.62 / 93.29 / 106.06 |

报告 2.3 把混合场景延迟写成 57.92 / 99.37 / 114.32 ms，与 JSON 不一致，以 JSON 为准。报告 1.2 把纯精排 P95 写成 2,824.85 ms，`rag_eval_public.json` 中是 4352.90 ms，也以 JSON 为准。

### 4.3 50k 初始压测（报告 2.2）

依赖主库中已有 `duretrieval-5k`。首次运行写入 50,000 条真实中文段落，向量由 5k 的真实向量加少量噪声生成；之后如果 `bench-50k` 已有 50,000 条就复用。

```bash
cd "$BASE"
runb 03-50k-base benchmarks/run_cte_50k_bench.py
save base-50k bench_cte_50k.json

# 可选：补跑拆分查询、纯向量 c50，并给 bench_cte_50k.json 补 EXPLAIN
runb 03-50k-base-patch benchmarks/patch_50k_explain.py
save base-50k bench_cte_50k.json
```

- 预计耗时：初始压测的负载阶段合计约 236 秒；首次建 5 万段数据和 HNSW 索引另需几分钟（云端没有单独记录这段时间，脚本会打印 `prep_time`）。建议预留 10–15 分钟。补跑约 1 分钟。
- 产出：`bench_cte_50k.json`。仓库提交的这个文件里 `explain_analyze_plan` 是空列表，优化前的执行计划请看 `bench_cte_50k_before_kw.json`。

| 文件 | 路径 | 并发 | QPS | P50 (ms) | P95 (ms) | 错误数 |
|---|---|---:|---:|---:|---:|---:|
| `bench_cte_50k.json` | 混合 CTE | 1 | 0.53 | 1803.87 | 3003.84 | 0 |
| `bench_cte_50k.json` | 混合 CTE | 10 | 3.06 | 2749.71 | 5736.39 | 0 |
| `bench_cte_50k.json` | 混合 CTE | 20 | 3.44 | 4456.61 | 10977.42 | 0 |
| `bench_cte_50k.json` | 混合 CTE | 50 | 3.64 | 10172.43 | 25958.96 | 0 |
| `bench_cte_50k.json` | 混合 CTE（横向对比组） | 1 | 0.55 | 1741.7 | 2939.88 | 0 |
| `bench_cte_50k.json` | 混合 CTE（横向对比组） | 20 | 2.91 | 4833.26 | 12770.01 | 0 |
| `bench_cte_50k.json` | 纯向量（横向对比组） | 1 | 56.51 | 18.0 | 25.74 | 0 |
| `bench_cte_50k.json` | 纯向量（横向对比组） | 20 | 233.79 | 61.92 | 130.89 | 0 |
| `bench_cte_50k.json` | 拆分 2 次查询 + RRF（横向对比组） | 1 | 1.11 | 710.58 | 2160.33 | 0 |
| `bench_cte_50k.json` | 拆分 2 次查询 + RRF（横向对比组） | 20 | 4.26 | 3432.43 | 9412.43 | 0 |
| `bench_cte_50k.json` | 纯向量（横向对比组） | 50 | 229.79 | 157.51 | 385.93 | 0 |

### 4.4 50k：content_tsv 前后（报告第五节）

迁移前：

```bash
cd "$BASE"
runb 04-tsv-before benchmarks/run_cte_50k_tsv_bench.py before
save tsv-before bench_cte_50k_before_kw.json
```

然后按第 3 节把两个数据库升级到 head，再跑迁移后：

```bash
cd "$TSV"
runb 04-tsv-after benchmarks/run_cte_50k_tsv_bench.py after
save tsv-after bench_cte_50k_tsv.json

runb 04-tsv-tie benchmarks/run_tsv_tie_check.py
save tsv-after tsv_tie_and_planning_check.json

DATABASE_URL=postgresql+asyncpg://rag:rag@127.0.0.1:5432/rag_agent_alembic_chk \
  runb 04-tsv-eval benchmarks/run_rag_eval_tsv.py
save tsv-after rag_eval_public_tsv.json
```

- `run_cte_50k_tsv_bench.py` 不带参数时默认 `before`。只有 `before` 写 `bench_cte_50k_before_kw.json`，其他任何参数都会写 `bench_cte_50k_tsv.json`。
- 预计耗时：`before` 负载约 225 秒，`after` 负载约 62 秒；`run_tsv_tie_check.py` 约 1–2 分钟；`run_rag_eval_tsv.py` 仍会跑完整精排，约 10–20 分钟。
- 产出：`bench_cte_50k_before_kw.json`、`bench_cte_50k_tsv.json`（含 EXPLAIN）、`tsv_tie_and_planning_check.json`、`rag_eval_public_tsv.json`。
- `run_tsv_tie_check.py` 会读取 `bench_cte_50k_tsv.json`，所以要在 `after` 之后跑。它的规划时间检查把 `knowledge_base_id` 写死为 6，这只影响那几条规划耗时，不影响同分核对。

| 文件 | 路径 | 并发 | QPS | P50 (ms) | P95 (ms) | 错误数 |
|---|---|---:|---:|---:|---:|---:|
| `bench_cte_50k_before_kw.json` | 混合 CTE | 1 | 0.51 | 1701.5 | 3429.63 | 0 |
| `bench_cte_50k_before_kw.json` | 混合 CTE | 10 | 2.64 | 2868.64 | 7474.19 | 0 |
| `bench_cte_50k_before_kw.json` | 混合 CTE | 20 | 3.27 | 5019.24 | 11845.7 | 0 |
| `bench_cte_50k_before_kw.json` | 混合 CTE | 50 | 3.44 | 10809.21 | 31477.6 | 0 |
| `bench_cte_50k_before_kw.json` | 纯关键词 | 1 | 1.23 | 700.55 | 1925.48 | 0 |
| `bench_cte_50k_before_kw.json` | 纯关键词 | 10 | 6.37 | 945.93 | 3750.06 | 0 |
| `bench_cte_50k_before_kw.json` | 纯关键词 | 20 | 4.89 | 2530.53 | 9185.71 | 0 |
| `bench_cte_50k_before_kw.json` | 纯关键词 | 50 | 4.69 | 6889.22 | 22161.12 | 0 |
| `bench_cte_50k_tsv.json` | 混合 CTE | 1 | 0.96 | 1023.77 | 1119.5 | 0 |
| `bench_cte_50k_tsv.json` | 混合 CTE | 10 | 6.78 | 1300.46 | 3631.38 | 0 |
| `bench_cte_50k_tsv.json` | 混合 CTE | 20 | 8.96 | 1525.42 | 6627.24 | 0 |
| `bench_cte_50k_tsv.json` | 混合 CTE | 50 | 8.89 | 3213.58 | 16630.78 | 0 |
| `bench_cte_50k_tsv.json` | 纯关键词 | 1 | 59.56 | 14.54 | 31.83 | 0 |
| `bench_cte_50k_tsv.json` | 纯关键词 | 10 | 278.25 | 24.71 | 61.31 | 0 |
| `bench_cte_50k_tsv.json` | 纯关键词 | 20 | 265.76 | 49.9 | 89.1 | 0 |
| `bench_cte_50k_tsv.json` | 纯关键词 | 50 | 304.1 | 161.51 | 209.08 | 0 |

EXPLAIN 混合查询执行时间：迁移前 3437.684 ms（`bench_cte_50k_before_kw.json`），tsv 后 1173.008 ms（`bench_cte_50k_tsv.json`）。`tsv_tie_and_planning_check.json`：200 条查询中 161 条的 Top-10 有同分；前 20 条用新旧表达式对比，差异 0 条。

### 4.5 50k：HNSW 之后（报告第六节）

```bash
cd "$HNSW"
runb 05-hnsw-50k benchmarks/run_cte_50k_hnsw_bench.py
save hnsw bench_cte_50k_hnsw.json

DATABASE_URL=postgresql+asyncpg://rag:rag@127.0.0.1:5432/rag_agent_alembic_chk \
  runb 05-hnsw-eval benchmarks/run_rag_eval_hnsw.py
save hnsw rag_eval_public_hnsw.json
```

- 预计耗时：50k 约 1–2 分钟（负载约 21 秒）；5k 评测跳过了精排，约 3–5 分钟。
- 产出：`bench_cte_50k_hnsw.json`、`rag_eval_public_hnsw.json`。

| 文件 | 路径 | 并发 | QPS | P50 (ms) | P95 (ms) | 错误数 |
|---|---|---:|---:|---:|---:|---:|
| `bench_cte_50k_hnsw.json` | 混合 CTE | 1 | 16.22 | 53.49 | 114.94 | 0 |
| `bench_cte_50k_hnsw.json` | 混合 CTE | 10 | 49.81 | 84.9 | 1307.43 | 0 |
| `bench_cte_50k_hnsw.json` | 混合 CTE | 20 | 23.63 | 246.67 | 4030.11 | 0 |
| `bench_cte_50k_hnsw.json` | 混合 CTE | 50 | 15.28 | 973.11 | 9658.74 | 0 |
| `bench_cte_50k_hnsw.json` | 纯关键词 | 1 | 48.24 | 16.18 | 46.5 | 0 |
| `bench_cte_50k_hnsw.json` | 纯关键词 | 10 | 292.95 | 23.86 | 55.58 | 0 |
| `bench_cte_50k_hnsw.json` | 纯关键词 | 20 | 326.01 | 44.05 | 93.6 | 0 |
| `bench_cte_50k_hnsw.json` | 纯关键词 | 50 | 355.07 | 113.76 | 212.71 | 0 |
| `bench_cte_50k_hnsw.json` | 纯向量 | 1 | 37.15 | 26.13 | 40.6 | 0 |
| `bench_cte_50k_hnsw.json` | 纯向量 | 10 | 129.06 | 68.04 | 112.43 | 0 |
| `bench_cte_50k_hnsw.json` | 纯向量 | 20 | 156.96 | 117.75 | 231.01 | 0 |
| `bench_cte_50k_hnsw.json` | 纯向量 | 50 | 131.38 | 322.61 | 506.19 | 0 |

tsv 和 HNSW 两阶段的 DuRetrieval 召回：

| 文件 | 方案 | Hit@1 | Recall@10 | MRR@10 | nDCG@10 | P50 / P95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| `rag_eval_public_tsv.json` | 纯向量 | 0.9500 | 0.9265 | 0.9658 | 0.9306 | 21.42 / 29.01 |
| `rag_eval_public_tsv.json` | 纯关键词 | 0.8350 | 0.7210 | 0.8701 | 0.7351 | 3.91 / 8.26 |
| `rag_eval_public_tsv.json` | 混合 RRF | 0.9200 | 0.9128 | 0.9480 | 0.8943 | 25.31 / 34.72 |
| `rag_eval_public_tsv.json` | 混合 + 精排 | 0.9750 | 0.9385 | 0.9825 | 0.9529 | 2722.84 / 3368.17 |
| `rag_eval_public_hnsw.json` | 纯向量 | 0.9500 | 0.9265 | 0.9658 | 0.9306 | 26.57 / 33.38 |
| `rag_eval_public_hnsw.json` | 纯关键词 | 0.8350 | 0.7207 | 0.8697 | 0.7343 | 3.95 / 8.01 |
| `rag_eval_public_hnsw.json` | 混合 RRF | 0.9200 | 0.9124 | 0.9476 | 0.8927 | 26.86 / 38.43 |

5k 数据上规划器没有选择 HNSW，所以这组召回不能代表 HNSW 的近似损失。

### 4.6 HNSW 诊断和准确率（报告 6.1、6.5、6.6）

前置条件：主库有 `bench-50k` 和 `duretrieval-5k`，并且至少有一个恰好 3 条 chunk 的知识库。诊断脚本会找这种 3 条数据的知识库，没有就会报错，所以先执行一次 4.2（tsvector 迁移之后运行即可）。

```bash
# 如果主库还没有 3 条 chunk 的知识库：
# cd "$TSV" && runb 06-seed-backend benchmarks/run_backend_sse_and_confirm_bench.py

cd "$TSV"
runb 06-hnsw-diagnosis benchmarks/run_hnsw_diagnosis.py
save hnsw-diagnosis hnsw_diagnosis.json

cd "$HNSW"
runb 06-hnsw-accuracy benchmarks/run_hnsw_50k_accuracy.py
save hnsw hnsw_50k_accuracy.json

DATABASE_URL=postgresql+asyncpg://rag:rag@127.0.0.1:5432/rag_agent_alembic_chk \
  runb 06-hnsw-same-data benchmarks/run_hnsw_eval_same_data.py
save hnsw hnsw_eval_same_data.json
```

- 预计耗时：诊断约 1 分钟；准确率约 1–2 分钟（云端 50 条精确检索，未单独记录总时长）；同数据对照约 1–2 分钟。这三项没有精确计时，属于估计。
- 产出：`hnsw_diagnosis.json`、`hnsw_50k_accuracy.json`、`hnsw_eval_same_data.json`。
- 诊断结果里只有 `hybrid_current` 取决于当前代码，其余变体是脚本里写死的 SQL。`run_hnsw_eval_same_data.py` 最后检查通用计划时固定连 `rag_agent_bench`。

| `hnsw_diagnosis.json` 变体 | 走 HNSW | 执行时间 (ms) |
|---|---|---:|
| `pure_vector` | 是 | 3.212 |
| `cte_vector_original` | 否 | 1316.324 |
| `secondary_order_only` | 否 | 272.448 |
| `window_only` | 否 | 1102.907 |
| `nested_limit_then_window` | 是 | 2.782 |
| `hybrid_current`（tsv 阶段） | 否 | 1643.416 |

- `hnsw_50k_accuracy.json`：50 条查询中 50 条走 HNSW；混合 SQL 执行时间 P50 / P95 25.85 / 66.78 ms；Top-10 与精确检索平均重合 0.94，完全一致 29/50。
- `hnsw_eval_same_data.json`：200 条查询新旧 SQL 结果集合和顺序差异均为 0，跨库泄漏 0。强制通用计划 `force_generic_plan` 仍不走 HNSW，执行 1395.295 ms。

### 4.7 精排取舍（报告第七节）

脚本只读主库已有的 `duretrieval-5k`。参数是零个或多个**配置名**，没有其他命令行开关：

```bash
cd "$REPO"

# 核心两组，每个配置单独一个进程
runb 07-rerank-baseline benchmarks/run_rerank_tradeoff_cpu.py baseline_c15_t8_char384
save rerank rerank_tradeoff_ckpt_baseline_c15_t8_char384.json

runb 07-rerank-tok128 benchmarks/run_rerank_tradeoff_cpu.py c15_t8_tok128_char384
save rerank rerank_tradeoff_ckpt_c15_t8_tok128_char384.json

# 可选：依次补跑其他配置，同样每组独立进程
for cfg in c10_t8_char384 c8_t8_char384 c5_t8_char384 \
           c15_t8_tok512_char384 c15_t8_tok256_char384 c15_t8_tok512_nochar \
           c15_t8_char256 c10_t8_tok128_char384 c15_t8_char384_bs1 \
           c15_t4_char384 c15_t2_char384 \
           bge_reranker_base_c15_t8_char384 jina_v2_multilingual_c15_t8_char384 \
           minilm_l6_c15_t8_char384; do
  runb "07-rerank-$cfg" benchmarks/run_rerank_tradeoff_cpu.py "$cfg" || break
  save rerank "rerank_tradeoff_ckpt_$cfg.json"
done
```

用法说明：

- 每个配置完成后写 `rerank_tradeoff_ckpt_<配置名>.json`，里面的明细字段只保留逐查询延迟。
- 指定了配置名时，最后还会写 `rerank_tradeoff_cpu_partial_<配置名用下划线连接后截取前60个字符>.json`。
- 不带参数会在一个进程里跑全部 18 个配置，并只在最后写汇总 `rerank_tradeoff_cpu.json`，同时每个配置仍会写 checkpoint。不推荐这样做：它包含会 OOM 的 `c15_t8_notrunc` 和很慢的 `c15_t1_char384`。
- 脚本不会跳过已有 checkpoint，重复执行会覆盖。写错配置名时不会报错，只会在完成前置检索后得到空结果。
- 云端的汇总文件 `rerank_tradeoff_cpu.json` 是第一次运行的日志转录和后续补跑结果合并而成的。本机对照请看各个 checkpoint。
- 命名：`c15` = 候选数 15，`t8` = 8 线程，`char384` = 送入前截断 384 字符，`tok128` = token 截断 128，`bs1` = batch size 1（默认 64）。
- 每个进程都会先对 15/10/8/5 四种候选数各检索 3 轮，共 2,400 次混合检索，这段时间在精排耗时之外。

预计耗时：核心两组打分约 386 + 162 秒，加上前置检索约 12–15 分钟。全部 16 个有结果的配置，打分合计约 84.5 分钟，加上每个进程的前置检索，建议预留 2 小时左右。

| 配置名 | Hit@1 | Recall@10 | nDCG@10 | 精排 P50 / P95 (ms) | 精排循环耗时 (s) |
|---|---:|---:|---:|---:|---:|
| `baseline_c15_t8_char384` | 0.9750 | 0.9390 | 0.9532 | 1400.95 / 4098.52 | 386.4 |
| `c10_t8_char384` | 0.9750 | 0.9211 | 0.9421 | 1034.04 / 3039.38 | 289.5 |
| `c8_t8_char384` | 0.9850 | 0.8890 | 0.9217 | 823.25 / 2557.88 | 226.6 |
| `c5_t8_char384` | 0.9700 | 0.7788 | 0.8397 | 496.17 / 678.92 | 102.7 |
| `c15_t8_tok512_char384` | 0.9750 | 0.9390 | 0.9532 | 1392.07 / 4326.38 | 402.2 |
| `c15_t8_tok256_char384` | 0.9700 | 0.9390 | 0.9523 | 1162.54 / 3578.44 | 317.3 |
| `c15_t8_tok128_char384` | 0.9750 | 0.9356 | 0.9463 | 597.93 / 1868.78 | 161.6 |
| `c15_t8_tok512_nochar` | 0.9750 | 0.9397 | 0.9541 | 1897.4 / 5779.44 | 516.4 |
| `c15_t8_char256` | 0.9700 | 0.9396 | 0.9511 | 1074.87 / 3130.43 | 278.78 |
| `c10_t8_tok128_char384` | 0.9750 | 0.9211 | 0.9366 | 422.92 / 1347.39 | 146.0 |
| `c15_t8_char384_bs1` | 0.9800 | 0.9390 | 0.9552 | 1549.92 / 4556.66 | 412.55 |
| `c15_t4_char384` | 0.9750 | 0.9390 | 0.9532 | 2080.97 / 2388.01 | 413.49 |
| `c15_t2_char384` | 0.9750 | 0.9390 | 0.9532 | 4155.7 / 4700.71 | 821.51 |
| `bge_reranker_base_c15_t8_char384` | 0.9700 | 0.9354 | 0.9466 | 825.64 / 2484.26 | 225.07 |
| `jina_v2_multilingual_c15_t8_char384` | 0.8000 | 0.8834 | 0.8368 | 1198.89 / 3033.05 | 321.38 |
| `minilm_l6_c15_t8_char384` | 0.6200 | 0.7965 | 0.6956 | 195.11 / 616.44 | 49.24 |
| `c15_t1_char384` | — | — | — | 手动停止，无结果 | — |
| `c15_t8_notrunc` | — | — | — | 两次 OOM，无结果 | — |

### 4.8 SSE 首字延迟（报告第八节）

主口径是原后端脚本的 50 并发结果。每次脚本都会重新启动服务，保持冷启动条件一致。

```bash
# 优化前：旧代码
cd "$HNSW"
runb 08-ttft-before benchmarks/run_backend_sse_and_confirm_bench.py
cp benchmarks/results/bench_sse_pool.json benchmarks/results/bench_sse_pool_rerun_before_warmup.json
save ttft-before bench_sse_pool_rerun_before_warmup.json bench_confirm_idempotency.json

runb 08-diag-before benchmarks/diag_sse_ttft.py before_oldpool --old-pool --concs 1,10,50,100
save ttft-before diag_sse_ttft_before_oldpool.json

# 优化后：新代码默认 DB_POOL_SIZE=30、DB_MAX_OVERFLOW=0、启动预热
cd "$REPO"
runb 08-ttft-after benchmarks/run_backend_sse_and_confirm_bench.py
cp benchmarks/results/bench_sse_pool.json benchmarks/results/bench_sse_pool_after_warmup.json
save ttft-after bench_sse_pool_after_warmup.json bench_confirm_idempotency.json

runb 08-diag-after benchmarks/diag_sse_ttft.py after_warmup --concs 1,10,50,100
save ttft-after diag_sse_ttft_after_warmup.json

# 可选：在最新代码上模拟旧连接池，不切换版本
cd "$REPO"
DB_POOL_SIZE=10 DB_MAX_OVERFLOW=20 DB_WARM_JIEBA_ON_STARTUP=false \
  runb 08-ttft-sim-old benchmarks/run_backend_sse_and_confirm_bench.py
save ttft-sim-old bench_sse_pool.json bench_confirm_idempotency.json
```

`diag_sse_ttft.py` 用法：`diag_sse_ttft.py <label> [--workers N] [--pyspy] [--mock-workers N] [--old-pool] [--concs 1,10,50,100]`。默认并发是 `1,10,50`，要测 100 必须传 `--concs`。`--old-pool` 设置 `DB_POOL_SIZE=10`、`DB_MAX_OVERFLOW=20`、`DB_WARM_JIEBA_ON_STARTUP=false`；旧代码本来就是这个行为。输出 `diag_sse_ttft_<label>.json`。不要用 `--workers` 随意加大：每个 worker 都会建自己的连接池，PG 默认 `max_connections=100`。

- 预计耗时：原脚本每次约 1 分钟；诊断脚本的用例墙钟合计约 30–48 秒，加上启动约 1–2 分钟。全部前后对比约 5–8 分钟。
- 汇总文件 `bench_sse_ttft_opt.json` 没有对应的生成脚本；本机直接比较上面另存的文件即可。其中的词典首次加载探测来自未提交的脚本 `/workspace/work/jieba_conn_probe.py`，云端记录为新连接首次分词 933.3–965.5 ms。

原脚本 50 并发：

| 文件 | 成功 | TTFT P50 (ms) | TTFT P95 (ms) |
|---|---:|---:|---:|
| `bench_sse_pool_rerun_before_warmup.json` | 50/50 | 3375.64 | 4449.5 |
| `bench_sse_pool_after_warmup.json` | 50/50 | 745.62 | 866.45 |

诊断脚本经 Java 的端到端结果：

| 诊断文件 | 并发 | 成功 / 失败 | TTFT P50 (ms) | TTFT P95 (ms) |
|---|---:|---:|---:|---:|
| `diag_sse_ttft_before_oldpool.json` | 1 | 1 / 0 | 144.47 | 144.47 |
| `diag_sse_ttft_before_oldpool.json` | 10 | 10 / 0 | 275.92 | 283.69 |
| `diag_sse_ttft_before_oldpool.json` | 50 | 50 / 0 | 855.99 | 3049.78 |
| `diag_sse_ttft_before_oldpool.json` | 100 | 100 / 0 | 3747.29 | 4192.53 |
| `diag_sse_ttft_after_warmup.json` | 1 | 1 / 0 | 140.5 | 140.5 |
| `diag_sse_ttft_after_warmup.json` | 10 | 10 / 0 | 279.07 | 285.04 |
| `diag_sse_ttft_after_warmup.json` | 50 | 50 / 0 | 723.39 | 857.65 |
| `diag_sse_ttft_after_warmup.json` | 100 | 100 / 0 | 1093.01 | 1486.91 |

诊断脚本在同一进程里依次跑各并发档，前面的用例会预热部分连接，所以它的 50 并发结果和原脚本不同。另有一份最初的 `diag_sse_ttft_baseline.json`，其中 Java 链路有失败请求（1 / 10 / 50 并发分别失败 1 / 1 / 10 条），文件没有记录具体错误信息；前后对比不要用这一份。

### 4.9 本地精排服务路径（报告第九节）

```bash
cd "$REPO"
PGPASSWORD=rag psql -h 127.0.0.1 -U rag -d rag_agent_bench \
  -c "SELECT k.id, k.name, k.owner_id FROM knowledge_bases k WHERE k.name='duretrieval-5k';"

# 该脚本会合并已有 JSON，并发结果会追加到旧的 runs 里。先把仓库自带的旧结果移走。
save cloud rerank_local_service.json
rm -f benchmarks/results/rerank_local_service.json

runb 09-local-quality benchmarks/run_rerank_local_service.py quality
save local-rerank rerank_local_service.json

runb 09-local-concurrency benchmarks/run_rerank_local_service.py concurrency
save local-rerank rerank_local_service.json
```

- 只有参数为 `quality` 时跑效果评测，**其他任何参数都会跑并发测试**。
- `quality`：15 个候选，依次测 512 和 128 token，直接调用 `rerank_service.rerank`，`RERANK_PROVIDER=local`。
- `concurrency`：启动 8010 端口的 HTTP 服务，请求 `/internal/v1/rag/search`，每次 20 个候选，并发 1/4/8/16，每档 64 个请求。要求上面 SQL 查到的知识库 id 和 owner_id 都是 1。如果不是 1，只想验证接口的话，可以在本机把 `run_rerank_local_service.py` 里记录用的 `"kb_id": 1, "user_id": 1` 和请求体 `body` 中的同名字段改成实际值；不要提交。要严格复现，就重建一个干净的压测库从头跑。
- 并发脚本把线程数固定为 8、同时推理数固定为 1。
- 预计耗时：`quality` 约 8–10 分钟（按两种截断的平均延迟估算）；`concurrency` 的负载合计约 873 秒，约 15–17 分钟。
- 产出：`rerank_local_service.json`；服务日志 `benchmarks/results/logs/local_rerank_server_tok512.log` 和 `local_rerank_server_tok128.log`。日志里如果出现 `rerank scorer failed` 或 `fail-soft`，说明退回了 RRF，结果不能当作精排结果。
- 正常启动服务时启用本地精排，需要 `RERANK_MODE=cross_encoder` 和 `RERANK_PROVIDER=local`；默认仍是远程精排。

| token 截断 | Hit@1 | Recall@10 | nDCG@10 | 精排 P50 / P95 (ms) | 检索 + 精排 P50 (ms) |
|---:|---:|---:|---:|---:|---:|
| 512 | 0.9750 | 0.9390 | 0.9532 | 1499.25 / 4363.76 | 1521.41 |
| 128 | 0.9750 | 0.9356 | 0.9463 | 520.04 / 1518.31 | 545.02 |

| token 截断 | HTTP 并发 | 请求数 | 错误数 | QPS | P50 / P95 (ms) | RSS 峰值 (MB) |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 64 | 0 | 0.53 | 1668.47 / 4321.53 | 1335.9 |
| 512 | 4 | 64 | 0 | 0.36 | 7085.52 / 19353.97 | 1341.1 |
| 512 | 8 | 64 | 0 | 0.44 | 13625.42 / 34439.6 | 1340.6 |
| 512 | 16 | 64 | 0 | 0.42 | 30709.11 / 55062.18 | 1348.6 |
| 128 | 1 | 64 | 0 | 1.04 | 854.04 / 1857.55 | 1252.3 |
| 128 | 4 | 64 | 0 | 0.59 | 8001.0 / 9697.44 | 1257.0 |
| 128 | 8 | 64 | 0 | 1.23 | 6528.26 / 6710.1 | 1261.7 |
| 128 | 16 | 64 | 0 | 1.13 | 13106.03 / 13696.87 | 1269.9 |

`quality` 进程的峰值内存为 1799.2 MB（含 embedding 和数据集）；HTTP 服务进程峰值约 1.25–1.35 GB。
## 5. 注意事项

### 5.1 内存

- 云电脑有 15 GiB 内存、没有 swap，仍然发生过两次 OOM，PG 和 Redis 也被连带停止。第一次是精排全量扫描，同时还有另一个约 10.8 GB 的 Python 进程；第二次是补跑完全不截断的配置。
- HTTP 服务中，8 线程本地精排进程稳定占用约 1.25–1.35 GB；`quality` 进程峰值约 1.8 GB。50k 数据准备时 PG 会用到 `maintenance_work_mem=256MB`，HNSW 索引约 430 MB。
- 笔记本建议给 WSL2 至少分配 8 GB 内存（机器总内存允许的话），并配置 swap。可在 Windows 用户目录的 `%UserProfile%\.wslconfig` 中设置，例如下面的值要根据实际内存调整，修改后在 Windows 执行 `wsl --shutdown`：

```ini
[wsl2]
memory=8GB
swap=4GB
swapFile=E:\AI Tools\rag-agent\wsl-swap.vhdx
```

- 如果 `memory=8GB` 对你的笔记本太大，就减少分配并继续串行运行。压测时用 `free -h` 观察。被 OOM 杀掉后，先按 2.8 重启 PG 和 Redis，再重跑对应实验。
- 每个精排配置单独一个进程。不要跑 `c15_t8_notrunc`。不要随意提高 `RERANK_LOCAL_MAX_CONCURRENCY`。

### 5.2 笔记本压测噪声

- 插上电源，Windows 电源模式设为高性能或厂商控制软件的性能模式，关闭省电和自动睡眠。注意散热，连续跑精排后可能降频。
- 关闭游戏、视频、大量浏览器标签、下载、同步和扫描等后台程序；压测期间不要同时编译或跑另一个实验。
- 前后两组紧接着跑，重要的对比至少重复 3 次，建议交替顺序（前、后、后、前），记录每次结果。
- 云电脑也曾出现代码未改、纯向量检索慢约 30% 的情况。HNSW 后 c20、c50 的尾延迟波动较大，不要只凭一次结果下结论。

### 5.3 换机器后重新测前后两组

本手册中的云电脑数据只用来判断结果是否在合理范围内。**到了笔记本上，必须在同一台笔记本、同一套环境里把优化前和优化后都重新测一遍**，延迟和 QPS 的提升只能用本机的两组数据计算。召回、nDCG 这类效果指标可以直接对照，同分排序造成的千分之几差异是正常的。

### 5.4 GPU 对照怎么测

1. 先完成全部 CPU 实验，保留 CPU 结果作为本机基线。
2. 建一个单独的 GPU worktree，并把该目录脚本中的虚拟环境路径改成 GPU 环境。CPU 主目录保持不变。

```bash
source ~/rag-bench-env.sh
export GPU="$HOME/projects/rag-agent-gpu"
git -C "$REPO" worktree add --detach "$GPU" 5eb2d3a
source ~/.venvs/rag-gpu/bin/activate
python - <<'PY'
import os
from pathlib import Path
root = Path(os.environ["GPU"])
for p in (root / "benchmarks").glob("*.py"):
    s = p.read_text(encoding="utf-8")
    t = s.replace("/workspace/repos-venv/rag", str(Path.home() / ".venvs/rag-gpu"))
    t = t.replace("/workspace/work/rag-agent-bench", str(root))
    if t != s:
        p.write_text(t, encoding="utf-8")
PY
cd "$GPU"
mkdir -p benchmarks/results/logs

runb gpu-rerank-baseline benchmarks/run_rerank_tradeoff_cpu.py baseline_c15_t8_char384
save gpu rerank_tradeoff_ckpt_baseline_c15_t8_char384.json
runb gpu-rerank-tok128 benchmarks/run_rerank_tradeoff_cpu.py c15_t8_tok128_char384
save gpu rerank_tradeoff_ckpt_c15_t8_tok128_char384.json

rm -f benchmarks/results/rerank_local_service.json
runb gpu-local-quality benchmarks/run_rerank_local_service.py quality
runb gpu-local-concurrency benchmarks/run_rerank_local_service.py concurrency
save gpu rerank_local_service.json
```

3. GPU 耗时未知，以本机 `time` 输出为准。当前默认精排模型是 INT8，量化模型在 GPU 上不一定最快。可以另测 `BAAI/bge-reranker-v2-m3`（fastembed 登记大小约 2.27 GB）：在 `quality` 阶段设置 `RERANK_LOCAL_MODEL=BAAI/bge-reranker-v2-m3`，并发阶段会继承这个环境变量。换模型前把上一份 `rerank_local_service.json` 另存并删除，结果文件本身不记录模型名。RTX 4060 只有 8 GB，逐步观察显存。
4. 比较顺序：先保持同一模型、同样的 200 条查询、候选 15、字符截断 384，比较 CPU 与 GPU 的 512 / 128 token。默认并发上限仍为 1。要测更高的同时推理数，需要修改 `run_rerank_local_service.py` 中写死的 `RERANK_LOCAL_MAX_CONCURRENCY`，并记录显存和错误。
5. 每次运行都记录：
   - git 提交、日期时间（UTC+8）、是否插电及电源模式；
   - `nvidia-smi` 中的 GPU 型号、Windows 驱动版本、显存总量；
   - Python、fastembed / fastembed-gpu、onnxruntime、CUDA、cuDNN 版本；
   - **实际会话**的 provider（`ce.model.model.get_providers()`），不能只看安装了哪个包；
   - 模型名、token 截断、字符截断、候选数、batch size、线程数、并发档位和同时推理上限；
   - 首次加载和预热耗时（与正式计时分开）、P50 / P95 延迟、QPS、错误数和回退次数；
   - Hit@1、Recall@10、nDCG@10，以及和本机 CPU 结果的差值；
   - 运行期间的显存峰值、GPU 利用率、温度、进程内存。

可以在另一个终端记录 GPU 状态：

```bash
source ~/rag-bench-env.sh
nvidia-smi --query-gpu=timestamp,name,driver_version,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw \
  --format=csv -l 1 > "$SAVED/logs/gpu-monitor.csv"
```

WSL 下 `nvidia-smi` 的部分字段可能显示不可用，这时至少保留可用字段。现有结果 JSON 不会自动保存这些 GPU 信息，需要和结果文件一起另存。

### 5.5 结束后归档

```bash
source ~/rag-bench-env.sh
mkdir -p "/mnt/e/AI Tools/rag-agent"
cp -a "$SAVED" "/mnt/e/AI Tools/rag-agent/saved-$(date +%Y%m%d-%H%M%S)"
```

归档后如不再需要，再清理 WSL 内不用的模型缓存。不要把本机修改过的脚本路径或新的压测结果误提交到仓库。

## 6. 成果总表

以下均为云电脑 CPU 数据。JSON 位于 `benchmarks/results/`。

| 项目 | 优化前 | 优化后 | JSON 文件 | 提交 |
|---|---|---|---|---|
| DuRetrieval 5k 加精排（效果） | 混合 RRF：Hit@1 0.925，nDCG@10 0.8967 | 混合 + 精排：Hit@1 0.975，nDCG@10 0.9532 | `rag_eval_public.json` | `e3031eb`（记录初始评测） |
| content_tsv：5k 关键词 P50 | 122.81 ms | 3.91 ms | `rag_eval_public.json` → `rag_eval_public_tsv.json` | `e3031eb`、`b49dea5` |
| content_tsv：50k 关键词 c1 | QPS 1.23，P50 700.55 ms | QPS 59.56，P50 14.54 ms | `bench_cte_50k_before_kw.json` → `bench_cte_50k_tsv.json` | `e3031eb` |
| content_tsv：50k 关键词 c20 | QPS 4.89，P50 2530.53 ms | QPS 265.76，P50 49.90 ms | 同上 | `e3031eb` |
| content_tsv：50k 混合 c1 | QPS 0.53，P50 1803.87 ms（初始那轮）；补充基线 QPS 0.51，P50 1701.50 ms | QPS 0.96，P50 1023.77 ms | `bench_cte_50k.json`、`bench_cte_50k_before_kw.json` → `bench_cte_50k_tsv.json` | `e3031eb` |
| content_tsv：50k 混合 c20 | QPS 3.44，P50 4456.61 ms（初始那轮） | QPS 8.96，P50 1525.42 ms | `bench_cte_50k.json` → `bench_cte_50k_tsv.json` | `e3031eb` |
| HNSW：50k 混合 c1 | QPS 0.96，P50 1023.77 ms，P95 1119.50 ms | QPS 16.22，P50 53.49 ms，P95 114.94 ms | `bench_cte_50k_tsv.json` → `bench_cte_50k_hnsw.json` | `2e304aa` |
| HNSW：50k 混合 c20 | QPS 8.96，P50 1525.42 ms，P95 6627.24 ms | QPS 23.63，P50 246.67 ms，P95 4030.11 ms | 同上 | `2e304aa` |
| HNSW：50k 混合 c50 | QPS 8.89，P50 3213.58 ms，P95 16630.78 ms | QPS 15.28，P50 973.11 ms，P95 9658.74 ms | 同上 | `2e304aa` |
| HNSW：混合 SQL EXPLAIN | 1173.008 ms | 77.203 ms | `bench_cte_50k_tsv.json` → `bench_cte_50k_hnsw.json` | `2e304aa` |
| HNSW：近似召回 | 5k 同数据旧 SQL：Recall@10 0.9124 | 新 SQL：Recall@10 0.9124；50k Top-10 与精确检索重合 0.94 | `hnsw_eval_same_data.json`、`hnsw_50k_accuracy.json` | `2e304aa` |
| SSE 连接池预热：50 并发 TTFT | P50 3375.64 ms，P95 4449.5 ms，50/50 成功 | P50 745.62 ms，P95 866.45 ms，50/50 成功 | `bench_sse_pool_rerun_before_warmup.json` → `bench_sse_pool_after_warmup.json`，汇总 `bench_sse_ttft_opt.json` | `7d9b69c` |
| SSE 连接池预热：100 并发 TTFT | P50 3747.29 ms，P95 4192.53 ms | P50 1093.01 ms，P95 1486.91 ms | `diag_sse_ttft_before_oldpool.json` → `diag_sse_ttft_after_warmup.json` | `7d9b69c` |
| 独立脚本精排：基线 → 128 token | 精排 P50 1400.95 ms，nDCG@10 0.9532 | 精排 P50 597.93 ms，nDCG@10 0.9463 | `rerank_tradeoff_cpu.json` | `7d9b69c` |
| 服务内本地精排：512 → 128 token | 精排 P50 1499.25 ms，P95 4363.76 ms，nDCG@10 0.9532 | 精排 P50 520.04 ms，P95 1518.31 ms，nDCG@10 0.9463 | `rerank_local_service.json` | `5eb2d3a` |
| 服务内本地精排：HTTP c1 | QPS 0.53，P50 1668.47 ms | QPS 1.04，P50 854.04 ms | `rerank_local_service.json` | `5eb2d3a` |
| confirm 幂等（验证，无前后优化） | — | 1,000 次请求，0 次 500，0 次死锁；20 轮对应 20 次入队和 20 条审计 | `bench_confirm_idempotency.json` | `e3031eb`（记录压测） |
