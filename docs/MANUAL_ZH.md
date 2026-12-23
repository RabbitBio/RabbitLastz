# RabbitLastz 中文用户手册

**版本：** 1.1.2（兼容上游整数评分 `lastz 1.04.60`，`score_type=I`）  
**代码仓库：** https://github.com/RabbitBio/RabbitLastz  
**English Manual:** [docs/MANUAL.md](MANUAL.md)

---

## 目录

1. [工具组件概览](#1-工具组件概览)
2. [系统环境要求与多指令集编译](#2-系统环境要求与多指令集编译)
   - [2.1 支持的硬件架构与指令集档位](#21-支持的硬件架构与指令集档位)
   - [2.2 编译命令与编译器选择](#22-编译命令与编译器选择)
   - [2.3 安装与 `dropin/` 无缝替换软链](#23-安装与-dropin-无缝替换软链)
3. [单机双序列比对（`rabbitlastz`）详细指南](#3-单机双序列比对rabbitlastz详细指南)
   - [3.1 基本命令语法](#31-基本命令语法)
   - [3.2 多线程参数（`-t` / `--threads`）与严格确定性](#32-多线程参数-t----threads与严格确定性)
   - [3.3 输入格式、`.gz`/`bgzip` 直读与序列修饰符](#33-输入格式gzbgzip-直读与序列修饰符)
   - [3.4 常用比对参数速查表](#34-常用比对参数速查表)
   - [3.5 输出格式说明](#35-输出格式说明)
   - [3.6 加速快路径范围与自动回退机制](#36-加速快路径范围与自动回退机制)
4. [全基因组共线性空隙填充（`rabbitlastz-fill`）详细指南](#4-全基因组共线性空隙填充rabbitlastz-fill详细指南)
   - [4.1 命令语法与参数说明](#41-命令语法与参数说明)
   - [4.2 输入区间格式与输出 `PAF:wfmash` 格式](#42-输入区间格式与输出-pafwfmash-格式)
   - [4.3 分步运行 `FastGA + alngap + rabbitlastz-fill`](#43-分步运行-fastga--alngap--rabbitlastz-fill)
   - [4.4 一键全流程脚本（`scripts/run_fastga_lastz_paf.sh`）](#44-一键全流程脚本scriptsrun_fastga_lastz_pafsh)
5. [在 Progressive Cactus 中集成使用](#5-在-progressive-cactus-中集成使用)
   - [5.1 零配置即插即用步骤](#51-零配置即插即用步骤)
   - [5.2 任务调度建议与确定性复现（`PYTHONHASHSEED=0`）](#52-任务调度建议与确定性复现pythonhashseed0)
6. [性能调优、阶段剖析与结果一致性核验](#6-性能调优阶段剖析与结果一致性核验)
7. [常见问题解答（FAQ）](#7-常见问题解答faq)

---

## 1. 工具组件概览

RabbitLastz 面向现代多核 CPU 对高灵敏度序列比对工具 LASTZ 进行了系统重构与向量化加速，同时严格保持与原版 `lastz 1.04.60` 的输出一致性。默认编译会生成以下组件：

| 组件名称 | 路径 | 功能定位 |
|---|---|---|
| **`rabbitlastz`** | `./rabbitlastz` | 独立命令行比对主程序，100% 兼容 `lastz 1.04.60` 全部参数、输入/输出格式与序列动作，新增确定性多线程（`-t`/`--threads`）与内存级 `.gz`/`bgzip` 直读。 |
| **`rabbitlastz-fill`** | `./rabbitlastz-fill` | 面向 `FastGA + alngap` 混合全基因组比对流程的单进程、NUMA 感知空隙填充引擎（替代原版 `alnfill`）。 |
| **`dropin/lastz`** | `./dropin/lastz` | 指向 `../rabbitlastz` 的软链接，供 Progressive Cactus 等写死 `lastz` 命令的外部流程通过 `PATH` 零改动挂载。 |
| **`dropin/alnfill`** | `./dropin/alnfill` | 指向 `../rabbitlastz-fill` 的软链接，供调用 `alnfill` 的外部脚本无缝替换。 |
| **`run_fastga_lastz_paf.sh`** | `./scripts/run_fastga_lastz_paf.sh` | 一键串联 `FastGA -> alngap -> rabbitlastz-fill -> PAF`（及可选 UCSC Chain/Net/MAF 转换）的全基因组比对脚本。 |

---

## 2. 系统环境要求与多指令集编译

### 2.1 支持的硬件架构与指令集档位

- **操作系统：** Linux（推荐 x86-64 多核服务器；标量模式支持任意 POSIX 架构）。
- **外部依赖：** **零外部第三方库依赖**（仅使用标准 `-lm -lpthread`，内部已内嵌 MIT 协议的 `libdeflate v1.22`）。
- **三种编译指令集档位（`ISA=`）：**
  1. `ISA=native`（默认）：自动检测当前机器支持的最高指令集（`-march=native`）。在 Intel Ice Lake / Sapphire Rapids 及更新架构、AMD Zen 4+ 上自动启用完整的 `AVX-512`（`BW`、`VBMI`、`VBMI2`、`BITALG`、`VNNI`）与 `BMI2`/`POPCNT` 加速内核。
  2. `ISA=avx2`（高可移植 `x86-64-v3` 构建）：显式使用 `AVX2 + BMI2 + FMA` 并禁用 `AVX-512`。适合在集群登录节点编译一次、分发到不同代际的计算节点（Haswell / Skylake / Zen 2 / Zen 3 等）运行。
  3. `ISA=scalar`（纯标量基线构建）：不依赖 SIMD 指令集，可在任意架构 CPU 上运行，同时保留并行 `.gz`/`bgzip` 解压、`[multiple]` 多分区并行扩展及 32 位精确标量动态规划。

### 2.2 编译命令与编译器选择

支持 `gcc`（推荐 `>= 9`）、`clang`（`>= 11`）和 Intel `icx`。建议显式指定 `CC=gcc`：

```bash
# 默认本机最高指令集构建（推荐）
make clean && make CC=gcc -j

# 跨节点通用 AVX2 可移植构建
make clean && make CC=gcc ISA=avx2 -j

# 纯标量构建
make clean && make CC=gcc ISA=scalar -j
```

### 2.3 安装与 `dropin/` 无缝替换软链

```bash
# 安装 rabbitlastz 和 rabbitlastz-fill 到指定前缀目录（例如 ~/.local/bin 或 Conda 环境）
make install PREFIX=$HOME/.local

# 单独重新生成 dropin/ 软链接目录
make dropin
```

采用 `rabbitlastz` 主程序名配合 `dropin/lastz` 软链接的设计，既避免了安装到系统或 Conda 环境时覆盖原版 `lastz`，又能随时通过 `export PATH=/path/to/RabbitLastz/dropin:$PATH` 无侵入接入下游工作流。

---

## 3. 单机双序列比对（`rabbitlastz`）详细指南

### 3.1 基本命令语法

```text
rabbitlastz <目标序列[[起始..终止]]][动作修饰符] [<查询序列[[起始..终止]]][动作修饰符]] [参数选项]
```

### 3.2 多线程参数（`-t` / `--threads`）与严格确定性

| 参数 | 默认值 | 说明 |
|---|---|---|
| `-t <N>`, `--threads=<N>` | `1` | 并行工作线程数（`1..64`）。种子搜索与无缺口 X-drop 窗口最多使用 32 线程，`[multiple]` 多目标 contig 有缺口扩展最多使用 64 线程。 |

- **100% 逐字节确定性保证：** 无论指定 `-t 1`、`-t 8` 还是 `-t 32`，`rabbitlastz` 的输出均与单线程及原版 `lastz 1.04.60` **逐字节完全一致（`cmp -s` 通过）**。
- **草图组装使用提示：** 种子搜索阶段的多线程是在**单条查询序列内部**（长度 `>= 64 kbp` 时启用，达到 `N × 16 kbp` 时跑满 `N` 线程）切分窗口并行的。若比对两个含大量短 scaffold 的草图文件，建议将短 scaffold 较多的一端加上 `[multiple]` 放在 `<目标序列>` 位置，将连续性更好的一端放在 `<查询序列>` 位置。

### 3.3 输入格式、`.gz`/`bgzip` 直读与序列修饰符

- **支持格式：** FASTA、FASTQ、UCSC `.2bit`（支持 `hg38.2bit/chr1` 单染色体读取）、`.nib`、`.hsx`、`.qdna`。
- **原生 `.gz` 与多线程 `bgzip` 内存直读：** 可直接传入 `.fa.gz`、`.fq.gz`、`.2bit.gz` 或标准输入 `-`，且完全支持在 `.gz` 文件名后追加序列动作修饰符（原版 `lastz` 接管道时无法使用 `[multiple]` 等修饰符）：
  ```bash
  ./rabbitlastz -t 32 "target.fa.gz[multiple]" "query.fa.gz[1..10000000]" --format=maf > out.maf
  ```
- **常用序列修饰符（紧跟文件名，Shell 中请加引号）：**
  - `[start..end]`：截取 1-based 闭区间子序列；
  - `[multiple]`：将多条目标 FASTA 记录合并到同一目标缓冲区中联合建索引并支持跨 contig 并行扩展；
  - `[unmask]`：忽略小写字母软掩蔽（RepeatMasker），将全序列视为大写参与建种子；
  - `[revcomp]`：比对前先取反向互补链；
  - `[nameparse=darkspace]`：在第一个空白字符处截断序列名（Progressive Cactus 与 FastGA 常用）。

### 3.4 常用比对参数速查表

完整上游参数可通过 `./rabbitlastz --help=full` 查看，核心常用参数如下：

| 类别 | 参数选项 | 默认值 | 功能说明 |
|---|---|---|---|
| **线程** | `-t <N>`, `--threads=<N>` | `1` | 设置并行线程数。 |
| **种子与步长** | `--seed=12of19` | `12of19` | 默认 19 bp 间隔种子（权重 12，24-bit 键值，自动启用 3 MiB L3 紧凑 CSR 索引）。 |
| | `--seed=14of22` | — | 高特异性重种子（权重 14，28-bit 键值，自动启用缓存分块连接，峰值内存比原版低 `6–13×`）。 |
| | `--seed=<pattern>` | — | 自定义种子模式串（由 `1`、`T`、`0` 组成，快路径支持长度 `2..31`）。 |
| | `--[no]transition` | 允许 1 处转换 | 允许任意一个 `1` 位点发生嘌呤/嘧啶内转换（`A<->G`、`C<->T`），或禁用转换。 |
| | `--step=<N>` | `1` | 目标序列每隔 `N` bp 采样提取一个种子。 |
| **链方向** | `--strand=both\|plus\|minus` | `both` | 搜索正负双链、仅正链或仅负链。 |
| **打分与模糊碱基** | `--scores=<file>` | `HOXD70` | 从文件加载替换矩阵与罚分参数。 |
| | `--match=<R>,<P>` | — | 简单匹配得分 `+R` 与错配罚分 `-P`。 |
| | `--gap=<open,extend>` | `400,30` | 仿射空位开启（open）与延伸（extend）罚分。 |
| | `--ambiguous=iupac[,<pen>]` | 默认拒绝 | 允许序列中包含 IUPAC 简并碱基（如 `R,Y,S,W,K,M,N`）。 |
| | `--ambiguous=n[,<pen>]` | 默认切分 | 将 `N` 视为模糊碱基评分，而非在此处切断序列。 |
| **延伸与阈值** | `--xdrop=<S>` | `910` (`HOXD70`) | 无缺口延伸 X-drop 分数回落截断阈值。 |
| | `--hspthresh=<S>` | `3000` | 无缺口高分片段对（HSP）最低保留分数阈值。 |
| | `--[no]chain[=<d,a>]` | 关闭 | 在有缺口延伸前执行共线性 HSP 链化。 |
| | `--[no]gapped` | 开启 | 开启或关闭有缺口 Y-drop 动态规划延伸。 |
| | `--ydrop=<S>` | `9400` (`HOXD70`) | 有缺口延伸 Y-drop 剪枝阈值。 |
| | `--gappedthresh=<S>` | 同 `hspthresh` | 有缺口比对最低输出分数阈值。 |
| | `--[no]entropy` | 开启 | 基于碱基组成熵修正 HSP 得分以抑制低复杂度假阳性。 |
| **数量截断** | `--queryhspbest=<N>` | 关闭 | 每条查询序列仅保留得分最高的前 `N` 个 HSP。 |
| | `--self` / `--[no]mirror` / `--notrivial` | 关闭 | 自比对模式（`v1.1` 原生支持上三角 CSR 二分剪枝与多线程加速，含镜像与对角线自身剔除）。 |
| **在线软掩蔽** | `--red-mask[=vanilla]` | 关闭 | 针对未做软掩蔽的原始组装（raw assembly），在内存中单遍 IO 完成多线程 + SIMD `Red` 重复序列软掩蔽（默认启用 Cactus `v4.0.0` 的 `-cap 99.8 -sketch 1` 增强模式，`=vanilla` 为标准 Red）。 |
| **远同源神经救援** | `--[no]neural-rescue`, `-N`, `--neural-min-prob=<P>` | 关闭 (`0.90`) | 在共线锚点夹持的 `40 bp–16 Kbp` 微空洞内启用内置零依赖 `INT8` 1D 空洞膨胀卷积 + 局部 GC 自适应偏置残差带状 DP 与 Gumbel EVD 后验门控（默认 `P >= 0.90`，`FDR <= 0.2%`）；救回的 PAF 记录末尾附带 `nr:i:1` 标签。 |

### 3.5 输出格式说明

通过 `--format=<格式>`（及 `--output=<文件>`）控制：
- `lav`（默认）：经典 BLASTZ/LASTZ `.lav` 格式；
- `maf` / `maf-`：UCSC 多序列比对 MAF 格式（带或不带文件头）；
- `paf` / `paf:wfmash`：PAF 格式（`paf:wfmash` 附带 `AS:i:` 比对分与区分精确匹配 `=` / 错配 `X` 的 `cg:Z:` 扩展 CIGAR，可直接用于 FastGA 与 Progressive Cactus）；
- `sam` / `softsam`、`cigar`、`axt`、`gfa`、`blastn`、`general[:字段列表]`。

### 3.6 加速快路径范围与自动回退机制

- **原生加速快路径：** 全面覆盖常规双序列比对与 `--self` 序列自比对（支持单序列及 `[multiple]` 多序列联合自比对、默认有缺口或 `--nogapped`、对称镜像或 `--nomirror`），支持长度 `2..31` 且 `RY <= 15` 位、`AG <= 15` 位的任意间隔/精确/转换种子（如 `12of19`、`14of22`、`111111011111` 等）与常规 DNA 评分矩阵。
- **自动无缝回退：** 对于极少数特殊诊断/小众模式（如 `--band` 窄带自比对、`--infer` 矩阵推断、`--targetcapsule`、`--segments`、`--twins`、`--trans=2`、`--noytrim`、动态词频掩蔽 `--masking`、`qdna` 量子序列、负开口罚分/零延伸罚分或超出 16 位动态重定基安全范围的极端自定义矩阵），`rabbitlastz` 会自动切换到内嵌的原版 `lastz 1.04.60` 代码路径或 32 位精确标量 DP 执行，**无需用户手动干预，保证 100% 功能覆盖与结果准确**。
- **单序列长度上限：** 多序列 `[multiple]` 与全基因组模式总碱基数可超过 `4 Gbp`；但受 LASTZ 31 位有符号坐标约定限制，**单条连续染色体/序列**长度需小于 `2.14 Gbp`（`2^31 - 11` bp）。

---

## 4. 全基因组共线性空隙填充（`rabbitlastz-fill`）详细指南

### 4.1 命令语法与参数说明

```text
rabbitlastz-fill [选项] <ref.fa[.gz]> <qry.fa[.gz]> <intervals.txt[.gz]>
```

> **位置参数顺序提示：** 与 `FastGA` / `alnfill` 一致，第 1 个位置参数 `ref.fa` 为 **目标（target）基因组**，第 2 个位置参数 `qry.fa` 为 **查询（query）基因组**，第 3 个参数为 `alngap` 生成的待填充区间文件。

| 选项 | 默认值 | 说明 |
|---|---|---|
| `-t INT` | 当前可用全部核数 | 并行比对线程数（自动跨 NUMA 节点绑核并按节点克隆 2 MiB 透明大页序列池）。 |
| `-o FILE` | 标准输出 `stdout` | 输出 `PAF:wfmash` 文件路径。 |
| `-p FILE` | 无 | 在加载 FASTA 的同时，通过内核零拷贝 `copy_file_range` 并发将 `FastGA` 骨架 `PAF[.gz]` 合并至输出文件头部。 |
| `-R`, `--red-mask` | 关闭 | 针对未软掩蔽的原始组装（raw assembly），在 `seq_pool` 加载完成后、NUMA 克隆前原地完成全基因组多线程 + SIMD `Red` 软掩蔽（单遍读 IO、零临时磁盘文件）。 |
| `-N`, `--neural-rescue`, `--neural-min-prob=FLOAT` | 关闭 (`0.90`) | 对 `alngap` 共线微空洞（`40 bp–16 Kbp`）执行二阶段内置 `INT8` 1D 卷积远同源救援（经 Gumbel EVD 后验概率门控 `>= 0.90`），救回的 PAF 行附加 `nr:i:1` 标签。 |
| `-P` | 关闭 | 向 `stderr` 输出五阶段 CPU 秒剖析（`prep`、`postab`、`seed+xdrop`、`gapped`、`output`）及各线程负载均衡统计。 |
| `-w STR` / `-z STR` | 忽略 | 为兼容原版 `alnfill` 命令行参数保留的占位选项（单进程内存执行无需临时目录或外部路径）。 |
| `-V` / `-h` | — | 打印版本号 / 帮助信息。 |

### 4.2 输入区间格式与输出 `PAF:wfmash` 格式

- **输入 `intervals.txt[.gz]`：** `alngap` 生成的 6 列空白分隔文本（0-based 左闭右开坐标）：
  `<qry_name> <qry_beg> <qry_end> <ref_name> <ref_beg> <ref_end>`
- **输出：** 与 `alnfill` 100% 等价的 `PAF:wfmash` 记录（经面积加权 LPT 降序调度并对 `>= 6.4x10^7 bp^2`（如 `8 kbp x 8 kbp`）重型区间拆分正负链独立并发任务）。

### 4.3 分步运行 `FastGA + alngap + rabbitlastz-fill`

```bash
# 1. 运行 FastGA 提取高相似度共线性骨架 PAF
FastGA -pafx -T32 qry.fa ref.fa > backbone.paf

# 2. 运行 alngap 提取未比对的共线性空隙区间
alngap -t32 -e0 backbone.paf > intervals.txt

# 3. 使用 rabbitlastz-fill 72 核完成空隙比对并同步合并骨架 PAF
./rabbitlastz-fill -t 72 -P -p backbone.paf -o whole_genome.paf ref.fa.gz qry.fa.gz intervals.txt
```

### 4.4 一键全流程脚本（`scripts/run_fastga_lastz_paf.sh`）

```bash
# 直接从两个 FASTA(.gz) 生成完整合并 PAF：
./scripts/run_fastga_lastz_paf.sh -t 72 ref.fa.gz qry.fa.gz whole_genome.paf

# 若输入为未做过 RepeatMasker/Red 的原始全大写组装（raw assembly），加上 -R 即可单遍 IO 内存软掩蔽并补洞：
./scripts/run_fastga_lastz_paf.sh -R -t 72 raw_ref.fa.gz raw_qry.fa.gz whole_genome.paf

# 同时调用 UCSC Chain/Net 工具链生成共线性 MAF（需 PATH 中已安装 faToTwoBit、chainNet、axtToMaf 等）：
./scripts/run_fastga_lastz_paf.sh -t 72 -m syntenic.maf ref.fa.gz qry.fa.gz whole_genome.paf
```

可通过 `-b <DIR>`（或环境变量 `FASTGA_BIN_DIR`）指定 `FastGA` 与 `alngap` 所在目录，`-w <DIR>` 指定临时索引目录，`-k` 保留中间文件。

---

## 5. 在 Progressive Cactus 中集成使用

### 5.1 零配置即插即用步骤

Progressive Cactus（`v4.0.0` 及以上）默认通过环境变量 `PATH` 查找并调用单线程 `lastz`。只需将 `dropin/` 目录前置到 `PATH` 即可完成替换，无需修改任何 Cactus 代码或 XML 配置：

```bash
# 1. 编译生成 rabbitlastz 与 dropin/lastz
cd /path/to/RabbitLastz && make CC=gcc -j

# 2. 激活 Cactus 虚拟环境后，将 dropin/ 前置加入 PATH
source /path/to/cactus-bin-v4.0.0/venv/bin/activate
export PATH="/path/to/RabbitLastz/dropin:${PATH}"
which lastz   # 应输出 /path/to/RabbitLastz/dropin/lastz

# 3. 按官方原命令直接运行 Cactus 与 MAF 导出
cactus ./jobStore ./seqFile.txt ./birds.hal --maxCores 72 --consCores 24
cactus-hal2maf ./jobStore ./birds.hal ./birds.maf.gz --refGenome galGal6 --noAncestors
```

### 5.2 任务调度建议与确定性复现（`PYTHONHASHSEED=0`）

- **保持默认 `cpu=1` 并发模式：** 在多物种全基因组（尤其是含大量短 scaffold 的草图组装）上，Cactus 会生成数千个 `lastz` 分块任务（如 10 种鸟全基因组共 4,250 个任务），保持默认的单核多任务并发能将 72 核槽位全部填满，避免短序列上的核槽位闲置。
- **跨运行严格复现提示：** Cactus 内部在拆分外群序列时遍历了 Python `set` 集合；若需多次运行得到 100% 逐字节一致的 HAL 与 MAF 文件，请在启动 `cactus` 前设置 `export PYTHONHASHSEED=0`。

---

## 6. 性能调优、阶段剖析与结果一致性核验

- **开启阶段耗时剖析：**
  - `rabbitlastz-fill`：添加 `-P` 参数查看各阶段 CPU 秒占比与线程负载均衡度；
  - `rabbitlastz`：设置环境变量 `RABBITLASTZ_PROFILE=1 ./rabbitlastz ...` 打印文件解压、建索引、种子+X-drop、有缺口延伸耗时与锚点数。
- **验证输出完全一致性：**
  - 内置自动回归测试套件：运行 `make test`（或 `TEST_ALL_ISAS=1 make test` 同时覆盖 `scalar`、`avx2` 与 `native` 构建），自动校验边界参数、回溯内存上限、`--self` 及 `rabbitlastz-fill` 的跨线程 SHA-256 一致性；
  - 单机模式（`rabbitlastz`）：直接运行 `cmp -s lastz_out.paf rabbitlastz_out.paf`（各线程数下逐字节相同）；
  - 全基因组空隙填充（`rabbitlastz-fill`）：因动态窃取任务导致输出行顺序随线程变化，排序后比对哈希：`LC_ALL=C sort out.paf | sha256sum` 与原版 `alnfill` 100% 一致。

---

## 7. 常见问题解答（FAQ）

- **Q：在集群计算节点运行时报 `Illegal instruction (core dumped)`？**  
  **A：** 说明编译节点支持 `AVX-512`（默认 `ISA=native`），而实际调度的旧计算节点仅支持 `AVX2`。请使用 `make clean && make CC=gcc ISA=avx2 -j` 重新编译通用版本。
- **Q：为什么运行 `./rabbitlastz --version` 返回退出码 `1` 并显示 `lastz (version 1.04.60 ...)`？**  
  **A：** 这是上游 `lastz` 的原生行为，且 Progressive Cactus 等外部框架会解析该版本字符串以校验兼容性，因此故意保持完全一致。
- **Q：输入序列含有 `N` 或 `R/Y/W/S` 等简并碱基时报错退出怎么办？**  
  **A：** 与原版 `lastz` 默认策略一致，遇到简并碱基默认报错以提醒用户显式指定处理策略；请在命令行添加 `--ambiguous=iupac`（及 `--ambiguous=n`）。
