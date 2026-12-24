# LayPipe 核心原理、图提取与双后端实现技术文档

> [!NOTE]
> 本文档面向系统开发者与论文撰写，完整剖析 **LayPipe** 的**核心算法流程（`laypipe/core/`）**、**双前端计算图提取细节（`laypipe/frontends/`）**、**TileLang 与 Triton/Gluon 双后端零侵入确定性 Lowering（`laypipe/backends/`）** 以及 **共享运行时基础设施（`laypipe/runtime/`）**。
> 所有数据结构、数学判据、剪枝规则与代码路径均直接对应当前仓库实现（`TILELANG_DIRTY = 0`、`TRITON_DIRTY = 0`）。

---

## 目录

1. [系统总体架构与端到端处理流](#1-系统总体架构与端到端处理流)
2. [核心表示层：扁平 IR 与 $\mathbb{F}_2$ 代数引擎](#2-核心表示层扁平-ir-与-mathbbf_2-代数引擎)
3. [布局核心求解：冲突推断、传播吸收、多冲突联立与静态验证](#3-布局核心求解冲突推断传播吸收多冲突联立与静态验证)
4. [流水线与联调核心：条件流水线合成与 `ptxas`-First 联合调优](#4-流水线与联调核心条件流水线合成与-ptxas-first-联合调优)
5. [双前端计算图提取细节（TileLang TIR & Triton TTIR）](#5-双前端计算图提取细节tilelang-tir--triton-ttir)
6. [双后端零侵入支持与确定性 Lowering（TileLang & Triton/Gluon）](#6-双后端零侵入支持与确定性-loweringtilelang--tritongluon)
7. [共享运行时基础设施与跨架构扩展机制](#7-共享运行时基础设施与跨架构扩展机制)

---

## 1. 系统总体架构与端到端处理流

LayPipe 的设计遵循三条核心工程原则：
1. **核心 100% DSL 无关与跨架构参数化**：[`laypipe/core/`](../laypipe/core/) 不导入任何 `tilelang`、`triton`、`tvm` 或 `torch` 模块，所有硬件能力差异通过数据驱动的 `ArchSpec` 与 `MmaAtomSpec` 参数化表达（已覆盖 NVIDIA Hopper `sm_90a`、Ampere `sm_80`，并预留 AMD CDNA2 `gfx90a` / CDNA3 `gfx942` 抽象）。
2. **零上游源码侵入**：不修改 TileLang 或 Triton 的任何一行 C++/Python 源码，纯 Python 实现从图提取到确定性代码生成的全闭环。
3. **契约驱动的布局 × 流水线联合求解**：布局求解输出携带精确硬件属性与作用域的 `CarrierContract`，流水线合成严格以该契约为唯一真相源，从根源避免盲目笛卡尔积爆炸与解耦相位锁定陷阱。

### 1.1 端到端数据流全景

```mermaid
flowchart TD
    U1["TileLang @T.prim_func"] --> F1["TileLang 前端归一化与图提取<br/>frontends/tilelang.py"]
    U2["Triton @triton.jit"] --> F2["Triton TTIR 文本解析与图提取<br/>frontends/triton.py"]

    F1 --> G["统一扁平计算图 Graph<br/>(Node, Edge+view_matrix, LoopInfo, HbmBoundary)"]
    F2 --> G

    G --> S1["Stage 1: 集合透传双表推断与二维正交冲突检测<br/>core/infer.py (O(|V|+|E|))"]
    S1 --> S2["Stage 2a/2b: 方向可控 BFS 传播 + 闭环四级吸收 Mech 0-3<br/>core/axis_rules.py + core/propagate.py"]
    S2 --> S3["Stage 2c/2d: 足迹连通分量联立 (Rule A/B) + 9D 帕累托<br/>+ 无冲突双域物化 + 6 项独立不变量校验<br/>core/compose.py + core/verify.py"]

    S3 --> P1["Stage 3: 契约驱动条件流水线合成 + 4 道零 GPU 物理硬门控<br/>core/pipeline.py"]
    P1 --> T1["Stage 4: 分层短名单 + IR SHA-256 去重<br/>+ ptxas-First 单调悬崖剪枝 + R 摊销<br/>core/tuner.py"]

    T1 --> B1["TileLang 后端 Lowering (Route B1 + T.WSSchedule)<br/>backends/tilelang/{lower,pipeline_lower,driver}.py"]
    T1 --> B2["Triton/Gluon 后端 Lowering (@gluon.jit 绕过 make_ttgir)<br/>backends/triton/{repack,lower,pipeline_lower,driver}.py"]

    B1 --> RT["共享运行时: GF(2) 离线重排 + 版本锁 StaticWeightCache + ptxas 遥测<br/>runtime/{repack,cache,ptxas}.py"]
    B2 --> RT
```

### 1.2 代码分层与模块职责总表

| 层次 | 模块文件 | 核心职责 | 主要数据结构 / 入口 |
| :--- | :--- | :--- | :--- |
| **统一入口** | [`laypipe/__init__.py`](../laypipe/__init__.py), [`backends/__init__.py`](../laypipe/backends/__init__.py) | 导出公共 API，按函数类型自动分发 `@laypipe.optimize(...)` | `optimize` |
| **Core IR 与代数** | [`core/ir.py`](../laypipe/core/ir.py), [`core/f2_core.py`](../laypipe/core/f2_core.py) | 扁平 IR、跨架构 `ArchSpec`、4+1 个 $\mathbb{F}_2$ 线性代数原语 | `F2Matrix`, `Layout`, `HbmBoundary`, `Graph`, `solve_right_T`, `solve_left_pi`, `factorize_filtration`, `synthesize_swizzle`, `derive_intra_tile_pack_matrix` |
| **Core 布局求解** | [`core/infer.py`](../laypipe/core/infer.py), [`core/axis_rules.py`](../laypipe/core/axis_rules.py), [`core/propagate.py`](../laypipe/core/propagate.py), [`core/compose.py`](../laypipe/core/compose.py), [`core/verify.py`](../laypipe/core/verify.py) | 双表冲突推断、轴等变传播、四级吸收、多冲突联立、9D 帕累托与 6 项独立复查 | `infer_conflicts`, `apply_axis_equivariance`, `try_wgmma_bilinear_dual`, `solve_conflict`, `compose_and_verify`, `verify_plan`, `select_graph_warp_policies` |
| **Core 流水与调优** | [`core/pipeline.py`](../laypipe/core/pipeline.py), [`core/tuner.py`](../laypipe/core/tuner.py) | `SchedGraph` 投影、4 道物理硬门控、1G / 2-Role / 3-Role WS 条件合成、分层抽样、`ptxas`-First 单调剪枝与分段 $R$ 摊销 | `materialize_sched_graph`, `check_hard_gates`, `synthesize_pipelines`, `stratified_shortlist`, `ptxas_guided_tune`, `build_piecewise_r_schedule` |
| **双前端图提取** | [`frontends/tilelang.py`](../laypipe/frontends/tilelang.py), [`frontends/triton.py`](../laypipe/frontends/triton.py) | 将 TileLang TIR 与 Triton TTIR 无损标准化为同构扁平 `Graph` | `normalize_tilelang_prim_func`, `extract_tilelang_graph`, `make_ttir_text`, `extract_ttir_graph` |
| **TileLang 后端** | [`backends/tilelang/lower.py`](../laypipe/backends/tilelang/lower.py), [`pipeline_lower.py`](../laypipe/backends/tilelang/pipeline_lower.py), [`driver.py`](../laypipe/backends/tilelang/driver.py) | 7 步 TIR 布局重写 + Route B1 `layout_map` 锁死 + 1G/`T.WSSchedule` 流水线 Lowering + 编译调优驱动 | `lower_tilelang_layout_plan`, `lower_tilelang_pipeline_plan`, `lower_and_compile`, `tune_tilelang_kernel`, `TileLangOptimizedKernel` |
| **Triton/Gluon 后端** | [`backends/triton/repack.py`](../laypipe/backends/triton/repack.py), [`lower.py`](../laypipe/backends/triton/lower.py), [`pipeline_lower.py`](../laypipe/backends/triton/pipeline_lower.py), [`driver.py`](../laypipe/backends/triton/driver.py) | 直接生成 `@gluon.jit` 源码并走 `gluon_to_ttgir -> make_llir -> make_ptx -> make_cubin`，100% 绕过原生 `make_ttgir` | `lower_triton_to_gluon`, `emit_1group_kernel`, `emit_ws_consumer_kernel`, `emit_ws_prep_offload_kernel`, `emit_ampere_1group_kernel`, `tune_triton_kernel`, `TritonOptimizedKernel` |
| **共享运行时** | [`runtime/repack.py`](../laypipe/runtime/repack.py), [`runtime/cache.py`](../laypipe/runtime/cache.py), [`runtime/ptxas.py`](../laypipe/runtime/ptxas.py) | 通用 GF(2) 离线重排（含 sub-byte W4/W2）、版本锁权重缓存、PTX/`ptxas`/AMDGCN 硬件遥测解析 | `make_f2_2d_repacker`, `make_f2_axis_repacker`, `StaticWeightCache`, `parse_ptx_and_log`, `parse_amdgcn_and_log` |

---

## 2. 核心表示层：扁平 IR 与 $\mathbb{F}_2$ 代数引擎

LayPipe 的代数根基在于**把「几何坐标映射」、「片上存储域/同步契约」与「片外整数地址边界」三个维度彻底正交拆解**：

- 传统张量编译器（如 Triton TTGIR 的 `BlockedEncoding`/`NvidiaMmaEncoding`/`SharedEncoding`）把存储层次、线程几何映射与 Swizzle 揉进同一个属性对象中，导致跨算子传播不得不写满 `O(|Ops| × |Encodings|)` 条特判规则，也无法在统一框架下推理「把冲突移到 HBM 预排」或「换成 WGMMA 双线性对偶」；
- LayPipe 则只用 **5 个正交扁平结构体**（[`laypipe/core/ir.py`](../laypipe/core/ir.py)）和 **4+1 个纯 $\mathbb{F}_2$ 线性代数原语**（[`laypipe/core/f2_core.py`](../laypipe/core/f2_core.py)），就能把片上线程映射、寄存器重命名、Warp SHFL、SMEM Bank Conflict、Swizzle 合成与离线 HBM 重排全部纳入同一个闭式代数求解体系。

---

### 2.1 正交数据结构与位序约定（[`laypipe/core/ir.py`](../laypipe/core/ir.py)）

#### 2.1.1 位掩码 $\mathbb{F}_2$ 矩阵 `F2Matrix` 与小端轴位约定（[`ir.py#L14-L98`](../laypipe/core/ir.py#L14-L98)）

`F2Matrix(rows: tuple[int, ...], n_cols: int)` 用整数元组按行存储二元矩阵：行 `r` 的第 `c` 位为 `1` 当且仅当 $M_{r,c} = 1$。
- **矩阵乘法 `matmul_f2(A, B)`**：对 `A` 的每一行 `row_a`，通过 `lsb = bits & -bits` 抽取置位索引 `idx`，将 `B.rows[idx]` 连续按位异或（XOR），无浮点开销且天然适合 10–20 维逻辑坐标空间；
- **小端轴位约定（Little-Endian per Axis）**：对于 C-连续行主序逻辑形状 $(d_0, d_1, \dots, d_{r-1})$（各 $d_i = 2^{b_i}$），**最内层轴 $r-1$ 占据最低逻辑比特 `0 .. b_{r-1}-1`**，向最外层轴 $0$ 递增排列。

> **具体实例（2D 转置视图矩阵 `axis_perm_view_matrix`）**：
> 设输入 Tile 形状为 `(64, 128)`（`row` 占 6 bit，`col` 占 7 bit，总计 13 bit）：
> - 输入位排布：`[col_0 .. col_6]` 在 bit `0..6`，`[row_0 .. row_5]` 在 bit `7..12`；
> - 施加转置 `perm = (1, 0)` 后，输出形状为 `(128, 64)`，最内轴变为原 `row`（6 bit），外轴变为原 `col`（7 bit）；
> - `axis_perm_view_matrix((64, 128), (1, 0))` 构造 $13 \times 13$ 置换阵 $V$：前 6 行 `rows[0..5] = 1 << (7+0..5)`，后 7 行 `rows[6..12] = 1 << (0..6)`。
> - 当视图折叠进 `Edge.view_matrix` 后，正向推布局只需左乘 $M' = V M$，反向拉布局只需左乘 $M' = V^{-1} M$，**多级 `reshape + transpose` 链通过一次矩阵连乘零拷贝折叠完毕**。

#### 2.1.2 纯几何双层扩展线性布局 `Layout`（[`ir.py#L315-L322`](../laypipe/core/ir.py#L315-L322)）

$$\text{Layout}(M, b, \text{dims}, \text{repeat}): \quad y = L(h) = M h \oplus b \in \mathbb{F}_2^{m}$$

其中硬件索引向量 $h \in \mathbb{F}_2^{n_{\text{slot}} + n_{\text{reg}} + n_{\text{lane}} + n_{\text{warp}}}$ 严格按 4 级物理硬件层级拼接为直和空间：

```text
列索引 c:   [ 0 .. n_slot-1 | n_slot .. n_f0-1 | n_f0 .. n_f1-1 | n_f1 .. total-1 ]
硬件层级:   |    V_slot     |      V_reg       |     V_lane     |     V_warp      |
            |<--- 线程内空间 F0 (0 通信) ----->|<-- Warp内 F1 ->|<-- CTA 内 ----->|
硬件代价:      prmt / shift    0 指令重命名       shfl.sync        SMEM + barrier
```

- **亚 32-bit 槽位 $V_{\text{slot}}$**：`n_slot = log2(32 / elem_bits)`（FP32 为 0、FP16/BF16 为 1、FP8/INT8 为 2、FP4/INT4 为 3），将单个 32-bit 寄存器内打包的多个窄元素纳入同一线性空间；精度转换 `cast`（如 FP32 $\to$ FP8）只需调用 `repack_cast_layout` 重划 `(n_slot, n_reg)` 切分点，保持 $F_0$ 总维数与矩阵 $M$ 不动（零数据搬运）；
- **零列自然编码广播副本（核空间 $\ker(M)$）**：若 $M$ 的某列全为 `0`（例如 1D 向量或 `mma.lhs` 沿 `n_warp` 复制），该硬件比特属于 $\ker(M)$，意味着多个线程/寄存器持有相同逻辑坐标的副本，无需引入额外 `replicate` 字段；
- **非 2 次幂奇数因子 `repeat`**：通过 `factor_shape_pow2(shape)` 把每个维度分解为 `d = (d & -d) * odd_rep`（如 `96 = 32 * 3`），$M$ 仅编码 $2^k$ 原子空间，奇数重复倍数记录在 `repeat` 中，并由 Guard 2 严格保护；
- **零存储域标签 `d`**：`Layout` 不含 `"reg"` 或 `"shared"` 标记，存储域完全交由边契约 `CarrierContract` 与端口表 `ArchSpec.port_allowed_scopes` 独立表达。

#### 2.1.3 片外整数边界 `HbmBoundary` 与两级折叠守卫（[`ir.py#L325-L416`](../laypipe/core/ir.py#L325-L416)）

`HbmBoundary` 严格挂接在 `load` / `store` 节点上，用 `bit_strides`（由 `build_hbm_bit_strides` 生成，记录每个逻辑比特对应的字节步长）、`base_bytes`、`valid_shape` 与 `mutability`（`"static_weight" | "dynamic" | "output_abi"`）描述片外整数地址空间，并通过两道守卫控制 $\mathbb{Z} \to \mathbb{F}_2$ 的合法边界：

1. **Guard 1：`can_fold_to_f2()`**（[`ir.py#L337-L353`](../laypipe/core/ir.py#L337-L353)）
   - 要求 `base_bytes == 0`、`valid_shape` 全正；
   - 若为 sub-byte 类型（`0 < elem_bits < 8` 且整除 8，如 INT4/FP4/INT2），先校验最内 `sub_bits = log2(8 / elem_bits)` 个字节内槽位的步长全为 `0` 且第 `sub_bits` 位步长为 `1`（1 字节），剥离后剩余步长 `rem` 必须全为正 2 次幂且互不相同（保证无位混叠）。
2. **Guard 1b：`can_tile_g2s_tma()`**（[`ir.py#L355-L416`](../laypipe/core/ir.py#L355-L416)）
   - 是 `can_fold_to_f2()` 的严格超集，专门支持 **LLM 非 2 次幂全局张量维度**（例如 Llama3-70B FFN 权重 `W[4096, 14336]`，其中 `N = 14336 = 112 × 128` 并非 2 次幂，行步长 `14336 B` 无法通过 Guard 1）下的合法 TMA / `cp.async` 搬运与片内 `PrepackHBM`：
     1. `base_bytes == 0` 且片上 `valid_shape` 的每一维均为正 2 次幂（片上 Tile 盒是精确 $\mathbb{F}_2^m$）；
     2. 每个活跃 Tile 轴内部的 `bit_strides` 满足 2 倍线性倍增（允许连续轴携带 `sub_bits` 个 0-byte 亚字节槽位）；
     3. 将所有活跃轴按最小位步长升序排列：最内轴位步长必须是 2 次幂；每个外层轴的字节步长 `outer_s` 必须同时满足 **16-byte TMA 对齐**（`outer_s % 16 == 0`）且**整除其内层 Tile 字节跨度**（`outer_s >= prev_span` 且 `outer_s % prev_span == 0`，保证切块无越界、无重叠）。
   - **实例检验（Llama3-70B `W[4096, 14336]` INT8，Tile `(64, 128)`）**：`valid_shape = (64, 128)` 全为 2 次幂；内轴 `N` 位步长 `[1, 2, 4, 8, 16, 32, 64]`（跨度 `128 B`）；外轴 `K` 位步长 `[14336, 28672, ...]`；`14336 % 16 == 0` 且 `14336 % 128 == 0`（恰好 `112` 块）$\Rightarrow$ 合法通过 Guard 1b！

#### 2.1.4 数据驱动硬件原子 `MmaAtomSpec` 与 `ArchSpec`（[`ir.py#L105-L312`](../laypipe/core/ir.py#L105-L312)）

核心层完全不含 `if arch == "H100"` 散落分支，全部通过 `MmaAtomSpec` 与 `ArchSpec` 表格化驱动：

| 字段 | `NVIDIA_WGMMA_M64N8` (`H100`) | `NVIDIA_MMA_M16N8` (`A100`) | `AMD_MFMA_CDNA2_16X16` (`MI250`) | `AMD_MFMA_16X16` (`MI300`) |
| :--- | :--- | :--- | :--- | :--- |
| `(m_atom, n_atom, lane_bits)` | `(16, 8, 5)` (wave32) | `(16, 8, 5)` (wave32) | `(16, 16, 6)` (wave64) | `(16, 16, 6)` (wave64) |
| `acc_lane_map` | `(col1, col2, row0, row1, row2)` | `(col1, col2, row0, row1, row2)` | `(col0..3, row2, row3)` | `(col0..3, row2, row3)` |
| `a16_lane_map` / `a8_lane_map` | `(col1..2, row0..2)` / `(col2..3, row0..2)` | 同左 | 均为 `(row0..3, col2..3)` | `a16`: `(row0..3, col2..3)`<br>`a8`: `(row0..3, col3..4)` |
| `acc/a16/a8_f0_prefix` | `acc/a16`: `(col0, col3, row3)`<br>`a8`: `(col0, col1, row3)` | 同左 | `acc`: `(row0, row1)`<br>`a16/a8`: `(col0, col1)` | `acc`: `(row0, row1)`<br>`a16`: `(col0..1)`, `a8`: `(col0..2)` |
| `port_allowed_scopes` (GEMM) | `lhs:{reg,shared}`, `rhs:{shared}`, `acc:{reg}` | `lhs/rhs/acc:{reg}` | `lhs/rhs/acc:{reg}` | `lhs/rhs/acc:{reg}` |
| `supports_tma` / `supports_ws` | `True` / `True` | `False` / `False` | `False` / `False` | `False` / `False` |
| `supports_2d_warp_grid` / `ldmatrix` | `False` / `True` | `True` / `True` | `True` / `False` | `True` / `False` |
| `smem_cap` / `2cta_cliff` / `reg_file` | `227 KiB` / `116,224 B` / `65,536` | `163 KiB` / `83,456 B` / `65,536` | `64 KiB` / `32 KiB` / `131,072` | `64 KiB` / `32 KiB` / `131,072` |
| 硬件特例约束 | `wgmma_mn_major_bits={16}`（FP8 禁 MN-major）<br>`ws_reg_profiles=((40,232),(40,160),(24,240))` | `ldsm_trans_bits={16}` | `ldsm_trans_bits=∅` | `ldsm_trans_bits=∅` |

---

### 2.2 五大 $\mathbb{F}_2$ 代数原语算法详解（[`laypipe/core/f2_core.py`](../laypipe/core/f2_core.py)）

#### 原语 1：4 级硬件成本排序右逆 `solve_right_T(L_s, L_d)`（[`f2_core.py#L294-L398`](../laypipe/core/f2_core.py#L294-L398)）

- **问题定义**：给定同维度源布局 $L_s(h) = M_s h \oplus b_s$ 与目标布局 $L_d(h) = M_d h \oplus b_d$，求硬件搬运映射 $h_{\text{src}} = T h_{\text{dst}} \oplus t$ 满足 $L_s(T h \oplus t) = L_d(h)$，即：
  $$M_s T = M_d, \qquad M_s t = b_d \oplus b_s$$
- **为什么需要成本排序右逆？**
  当源张量存在跨线程/跨 Warp 广播副本（$\ker(M_s) \neq \{0\}$）时，每个目标逻辑坐标在源端有多个物理位置可读，方程 $M_s T = M_d$ 存在多解。若随意求解，可能从另一个 Warp（走 SMEM）读取本来就在当前线程寄存器里的副本！
- **逐步算法**：
  1. 构造列遍历序 `col_order`：
     $$[\underbrace{n_{\text{slot}} \dots n_{f_0}-1}_{V_{\text{reg}}\text{（优先 0 指令重命名）}},\; \underbrace{0 \dots n_{\text{slot}}-1}_{V_{\text{slot}}\text{（prmt/shift）}},\; \underbrace{n_{f_0} \dots n_{f_1}-1}_{V_{\text{lane}}\text{（SHFL）}},\; \underbrace{n_{f_1} \dots n_{\text{tot}}-1}_{V_{\text{warp}}\text{（SMEM）}}]$$
     *细节：`V_reg` 严格排在 `V_slot` 之前，确保在线程内 $F_0$ 内部优先采用零指令的寄存器编号重排，而不是发射 `prmt`/移位指令。*
  2. 按 `col_order` 依次将列向量 $v = M_s[:, c]$ 插入高位阶梯基 `_insert_echelon_basis`：若线性无关，记录 `y_basis.append(v)`、`x_basis.append(1 << c)`；
  3. 检验可解充要条件：$\forall c,\; M_d[:, c] \in \mathrm{span}(\text{y\_basis})$ 且 $(b_d \oplus b_s) \in \mathrm{span}(\text{y\_basis})$；否则返回 `None`；
  4. 调用 `_build_right_inverse_f2` 将 `y_basis` 用标准基补全至 $\mathbb{F}_2^{n_{\text{out}}}$（补齐向量映射到 `0`），求逆得到单射右逆 $J^* = X_{\text{full}} Y_{\text{full}}^{-1}$ 满足 $M_s J^* v = v$（对任意 $v \in \mathrm{im}(M_s)$）；
  5. 闭式输出：
     $$T = I \oplus J^*(M_d \oplus M_s), \qquad t = J^*(b_d \oplus b_s)$$
     验证：$M_s T = M_s \oplus M_s J^*(M_d \oplus M_s) = M_s \oplus (M_d \oplus M_s) = M_d$，且对于已经对齐的列（$M_d[:, c] = M_s[:, c]$），增量项为 `0`，自动保持单位映射 $T[:, c] = e_c$！
- **6 级硬件分类 `classify_right_T(T, t, dims)`**（[`f2_core.py#L341-L364`](../laypipe/core/f2_core.py#L341-L364)）：
  令 $\Delta = T \oplus I$，按最高活跃行区段自顶向下判定：
  1. $\Delta = 0 \land t = 0$ $\Rightarrow$ `identity`；
  2. $V_{\text{warp}}$ 行有非零 $\Delta$ 或 $t$ $\Rightarrow$ `cross_warp_smem`；
  3. $V_{\text{lane}}$ 行有非零 $\Delta$ 或 $t$ $\Rightarrow$ `intra_warp_shfl`；
  4. $V_{\text{slot}}$ 行有非零 $\Delta$ 或 $t$ $\Rightarrow$ `intra_thread_slot`；
  5. 仅 $V_{\text{reg}}$ 行非零，但依赖非 $V_{\text{reg}}$ 列（例如按 `lane` 选寄存器）$\Rightarrow$ `intra_thread_select`；
  6. 仅 $V_{\text{reg}}$ 行依赖 $V_{\text{reg}}$ 列 $\Rightarrow$ `zero_reg_rename`（**零运行时指令，编译期直接重排寄存器索引**）。
- **精确最小蝶形 SHFL 轮数 `extract_bfly_shfl_rounds(T, dims, t)`**（[`f2_core.py#L367-L403`](../laypipe/core/f2_core.py#L367-L403)）：
  - 抽取子矩阵 $A = T[V_{\text{lane}} \leftarrow F_0]$（线程内比特对目标 lane 比特的耦合），每条线性无关的主元列对应 1 轮 `shfl.sync.bfly` 交换，其列掩码即蝶形异或掩码，共 $r_{F_0} = \mathrm{rank}(A)$ 轮；
  - **边界补丁**：若存在某个 lane 行 $i$ 未被 $A$ 触及（$A[i, :] = 0$），但它在 $T[V_{\text{lane}} \leftarrow V_{\text{lane}}]$ 上不是单位行或 $t_{\text{lane}}[i] = 1$（纯 lane-to-lane 置换），则总轮数再 $+1$（当 $r_{F_0} = 0$ 时若非恒等也记为 `1` 轮 `shfl.sync.idx`/`bfly`）。

#### 原语 2：可逆仿射左传播 `solve_left_pi(L_s, L_d)`（[`f2_core.py#L405-L421`](../laypipe/core/f2_core.py#L405-L421)）

- **问题定义**：求可逆仿射变换 $\pi(y) = Py \oplus c$（$P \in \mathrm{GL}(n, \mathbb{F}_2)$），使 $\pi(L_d(h)) = L_s(h)$，即：
  $$P M_d = M_s, \qquad c = b_s \oplus P b_d$$
- **充要定理**：存在满秩可逆矩阵 $P \in \mathrm{GL}(n, \mathbb{F}_2)$ 满足 $P M_d = M_s$，**当且仅当** $\ker(M_s) = \ker(M_d)$（且维度、`repeat` 相同）。
  - *直观理解*：左乘可逆阵只重排逻辑坐标，绝不改变哪些硬件线程共享同一数据副本（核空间不变）；如果一方有广播而另一方没有，任何可逆逻辑置换都无法消除该差异，必须由右乘搬运或广播/归约算子处理。
- **算法步骤**：
  1. 用 `kernel_basis_f2` 分别计算 $M_s, M_d$ 的核空间基，并对基向量矩阵再做一次 RREF 规范化（确保相同子空间产出**比特级完全一致的元组**），不等则立即返回 `None`；
  2. 取 $M_d$ 的主元列索引 `pivots = pivot_col_indices_f2(M_d)`，令 `src_cols = [M_d[:, c]]`、`dst_cols = [M_s[:, c]]`（由于核空间相同，两者同为线性无关集）；
  3. 调用 `extend_to_invertible_f2`：分别用标准基 $e_0, \dots, e_{n-1}$ 把 `src_cols` 与 `dst_cols` 补齐为两组 $n$ 维满秩基 $S, D$，计算 $P = D S^{-1}$；
  4. 严格校验 `matmul_f2(P, L_d.M) == L_s.M`（防止传播方向写反引发闭环错误），令 $c = b_s \oplus P b_d$ 返回 `(P, c)`。

#### 原语 3：Law 2 滤链最小基替换 `factorize_filtration(...)`（[`f2_core.py#L469-L561`](../laypipe/core/f2_core.py#L469-L561)）

- **问题定义**：给定寄存器目标布局 $L_{\text{reg}}$ 与硬件 128-bit 连续向量所需的逻辑比特集合 $V_{\text{vec}} = \{b_0, \dots, b_{k-1}\}$（例如 FP16 的 8 个元素 = 最低 3 bit，INT8 的 16 个元素 = 最低 4 bit），构造中间过渡布局 $L_{\text{mid}}$，使：
  1. $V_{\text{vec}} \subseteq \mathrm{span}(M_{\text{mid}}[:, F_0])$（单线程 1 条 128-bit `LDG/STG/LDS.128` 向量访存完成）；
  2. $L_{\text{mid}} \leftrightarrow L_{\text{reg}}$ 仅需 Warp 内最小轮数 SHFL（0 SMEM、0 跨 Warp）。
- **充要条件**：$|V_{\text{vec}}| \le \dim(F_0)$ 且 $\forall b \in V_{\text{vec}},\; e_b \in \mathrm{span}(M_{\text{reg}}[:, F_1])$（所有向量比特都在同一 Warp 内可得）。
- **最小基替换算法（消除虚假 lane 移位）**：
  1. **构造 `mid_f0`**：先把 $V_{\text{vec}}$ 填入新 $F_0$，再顺序扫原 `f0_cols`，能线性无关装入 `mid_f0` 的保留，装不下且不在 `span(mid_f0)` 内的记入 `evicted_f0`；
  2. **原地保位填充 `mid_lane`**：扫描原 `lane_cols[i]`（$i = 0 \dots n_{\text{lane}}-1$）：
     - 若 `lane_cols[i]` 与新 `mid_f0` 线性无关，**钉死在原槽位 `mid_lane[i]` 不动**；
     - 若已被 `mid_f0` 吸收（相关），将该槽位记入 `vacated_slots`；
     - 将 `evicted_f0` 中与当前 $F_1$ 线性无关的向量**直接塞入 `vacated_slots`**（若仍有空槽说明原 lane 列本身是广播副本，原样保留）；
  3. **保持 `warp_cols` 绝对不变**，拼成 $L_{\text{mid}}$，调用 `solve_right_T(L_mid, L_reg)`（load）或 `solve_right_T(L_reg, L_mid)`（store），拒绝 `cross_warp_smem` 及 `rounds > max_rounds`；
  4. **精确 Bank Conflict 评估 `eval_bank_conflict_way`**（[`f2_core.py#L436-L466`](../laypipe/core/f2_core.py#L436-L466)）：若为 SMEM 路径（提供 `smem_addr_mat`），把 `n_lanes = 2^{n_lane}` 按子波前相位切片（每相 `lanes_per_wave = min(n_lanes, smem_banks // (access_bytes // 4))`，例如 32-bank 16B 访存为 8 lanes/相，兼容 NVIDIA wave32 与 AMD wave64），对每个 bank 用 `set` 统计不重复的 32-bit word 地址数（自动忽略同字广播），取各相位最大路数。
- **理论最优性**：由于未受影响的 lane 列全部留在原索引，交换轮数精确达到理论下界 $\dim\big(V_{\text{vec}} / (V_{\text{vec}} \cap \mathrm{span}(F_0))\big)$。

#### 原语 4：Law 1 多读口联合 XOR Swizzle 合成 `synthesize_swizzle(...)`（[`f2_core.py#L568-L629`](../laypipe/core/f2_core.py#L568-L629)）

- **Swizzle 矩阵定义 `make_xor_swizzle_f2(num_bits, B, M, S)`**：构造 $n \times n$ 可逆对合矩阵 $S_{B,M,S}$（$S^2 = I$），对 $k \in [0, B)$ 令行 `M + k` 叠加位 `M + S + k`：
  $$\text{phys\_bit}[M + k] = \text{log\_bit}[M + k] \oplus \text{log\_bit}[M + S + k]$$
- **合法候选集 `legal_swizzles_for_dtype(elem_bits, num_bits, tma_restricted)`**：
  - 16B 原子基位 $M_{\text{atom}} = \log_2(128 / \text{elem\_bits})$（FP32=2, FP16=3, FP8=4），4B 词原子基位 $M_{\text{word}} = \log_2(32 / \text{elem\_bits})$；
  - `tma_restricted=True`（Hopper TMA）仅允许 $M = M_{\text{atom}}$ 且 $B \in \{0, 1, 2, 3\}$（对应 None / 32B / 64B / 128B Swizzle 盒）、任意合法行移位 $S \in [B,\; \text{num\_bits} - M - B]$；`tma_restricted=False` 额外开放 $M_{\text{word}}$ 且 $B \le 5$；
- **多读口联合极小化**：对给定读口列表 `[(Phi_1, dims_1), ..., (Phi_r, dims_r)]`，计算 $\sum_{j=1}^r \text{eval\_bank\_conflict\_way}(S \cdot \Phi_j)$，选取总冲突路数最小的 $(B, M, S)$；一旦总和等于 $r$（所有读口同时达到 1-way 零冲突）立即早停返回。

#### 原语 5：通用任意位宽 128b/256b 片内打包推导 `derive_intra_tile_pack_matrix(...)`（[`f2_core.py#L636-L908`](../laypipe/core/f2_core.py#L636-L908)）

在低比特权重量化（W8A16、W4A16、W2A16 等）场景中，如果直接把未重排的 INT8/INT4 权重放进 SMEM 再反量化到 MMA 寄存器，线程需要跨不连续地址发射大量标量 `ld.shared.u8`（或 4-bit 移位解包）且引发严重 Bank Conflict。LayPipe 通过纯 $\mathbb{F}_2$ 推导自动离线生成**片内合并打包双射**，零硬编码适配任意位宽与架构：

1. **筛选条带级 $F_0$ 与 `lane` 向量**：找到所有 `lane` 向量触及的最高行位 `atom_max_r`，收集位于单个 Warp 原子条带行高以内的线程内比特 `strip_f0_cols`，并按 `mma_f0_sort_key(role, mma_isa)` 排序：
   - NVIDIA `wgmma_a`：`[k_vec 位, row_3, 剩余 k_atom 位, 高 row, 高 col]`；
   - NVIDIA `mma_b`（Ampere TileLang）：`[k_vec 位, 剩余 k_atom 位, row_3, 高 row, 高 col]`；
   - NVIDIA `mma_b_k_major`（Ampere Gluon `DotOperandLayout(1, v2)`）：`[k_vec 位, 全 K 位, 全 N 位]`；
   - AMD `mfma`：操作数按 64-bit `k_vec` 连续 K 块排序，累加器按 `row[0..1]` 排序。
2. **选取目标打包宽度 $k$**：根据源位宽 `eb = src_elem_bits` 依次尝试 `prefer_lane_bits=256`（`k = log2(256/eb)`）和 `min_lane_bits=128`（`k = log2(128/eb)`），若 Tile 极小（如 wave64 256 线程 64×64 UINT4 每线程仅 64 bit）则回退至 `len(strip_f0_vecs)`（$\ge 32$ bit）。
3. **验证原子条带满秩双射**：令 `strip_vecs = chosen_f0[:k] + lane_vecs`，求其覆盖的最小矩形 `strip_shape = (2^{strip_bh}, 2^{strip_bw})`；校验 `len(strip_vecs) == strip_bh + strip_bw`、`k <= strip_bw` 且 $\mathrm{rank}(\text{strip\_vecs}) = \text{strip\_bh} + \text{strip\_bw}$。
4. **构造全 Tile 双射 `P_tile`、逆矩阵 `P_tile_inv` 与原子条带双射 `P_strip`**：
   - 将 `chosen_f0` 置于打包内维最低 `0..k-1` 位，紧接 `lane_vecs[:strip_bw - k]` 填满条带列，条带外高位 `strip_bw..bw-1` 与 `strip_bh..bh-1` 保持**恒等映射**；
   - **硬件效果**：在打包后的 SMEM/HBM 中，每个线程的 `2^k` 个源元素物理地址完全连续（128-bit/256-bit `ld.shared.v4` 一次取齐、零标量加载、1-way 零 Bank Conflict），而高位保持恒等意味着可对**任意满足 `N % strip_H == 0, K % strip_W == 0` 的全局大矩阵**分条带离线预排！
   - 例如 Hopper W8A16 `(64, 64)` `wgmma_a`：推导得 `k = 5`（32×INT8 = 256b/线程）或 `k = 4`（16×INT8 = 128b/线程），条带 `strip_shape = (16, 64)`，后端只需按 `P_strip` 预排权重，并在 TileLang 中发射 `f2_perm_2d_to_tir_expr(P_tile_inv)` 或在 Gluon 中发射 `f2_matrix_to_shared_linear_bases(P_tile)` 即可全自动对齐。

---

## 3. 布局核心求解：冲突推断、传播吸收、多冲突联立与静态验证

Stage 1 + Stage 2 的完整入口为 `solve_graph_layouts(graph, arch)`（[`compose.py#L624-L639`](../laypipe/core/compose.py#L624-L639)），按四个严格解耦的子阶段执行：

```mermaid
flowchart TD
    G["扁平计算图 Graph"] --> I["Stage 1: infer_conflicts<br/>前向/反向双表透传 + 循环尾检 + 二维正交冲突提取"]
    I -->|"Conflict 列表 (fwd_bwd / bwd_bwd / fwd_fwd)"| P["Stage 2a/2b: solve_conflict (逐冲突独立求解)<br/>方向可控 BFS + Einsum 轴等变 + 双硬件对偶 + 闭环 Mech 0-3"]
    P -->|"per_conflict_plans (局部帕累托候选)"| C1["Stage 2c-1: find_footprint_components<br/>按共享边 / node_pis / 共享非MMA节点切分连通分量"]
    C1 --> C2["Stage 2c-2: 分量内增量折叠 + Rule A/B1/B2<br/>+ 9D 循环分账帕累托 + _balanced_cap"]
    C2 --> C3["Stage 2c-3: 分量间组合 + materialize_unconflicted_edges<br/>(RS/SS & G2R/G2S 双域展开 + 2D Warp 策略)"]
    C3 --> V["Stage 2d: verify_plan<br/>6 项独立静态不变量校验 -> 全图帕累托 LayoutPlan 集合"]
```

---

### 3.1 Stage 1：双表集合透传与二维正交冲突检测（[`laypipe/core/infer.py`](../laypipe/core/infer.py)）

#### 3.1.1 两类基础几何种子构造

1. **128-bit 合并软种子 `make_128b_coalesced_layout`**（[`infer.py#L385-L426`](../laypipe/core/infer.py#L385-L426)）— 用于 `load` 前向软种子与 `store` 反向硬锚点：
   - 通过 `_contiguous_axis_from_node` 从 `elem_strides`（或 `HbmBoundary.bit_strides` 最小正步长）识别物理连续轴 `c_ax`，把该轴所有逻辑位排在位池 `avail` 最前，其余轴由内向外依次排后；
   - 按 5 步分配硬件位：
     1. 从 `avail` 头部取 `n_slot` 位入 $V_{\text{slot}}$；
     2. 计算 128-bit 向量所需位数 `vec_bits = log2(128 / elem_bits)`，在**保证 `len(avail) > n_lane + n_warp`（不饿死线程和 Warp 并发）**的前提下，把 `vec_bits - n_slot` 位取入低 $V_{\text{reg}}$；
     3. 从 `avail` 头部取 `n_lane` 位入 $V_{\text{lane}}$（使同 Warp 32/64 线程沿物理连续轴合并访存）；
     4. 从 `avail` **尾部（最外轴高位）**取 `n_warp` 位入 $V_{\text{warp}}$（使不同 Warp 干净切分外层行）；
     5. 剩余逻辑位全部并入 $V_{\text{reg}}$。
2. **参数化 MMA 几何布局 `_mma_rowcol_layout`**（[`infer.py#L429-L511`](../laypipe/core/infer.py#L429-L511)）— 用于 `wgmma`/`mma` 硬件硬种子：
   - 依据 `arch.mma_atom` 和端口（`acc` / `lhs` / `rhs`）查表填充 `f0_recipe` 与 `lane_recipe`；
   - **1D Warpgroup 模式（`warp_split=None`，Hopper WGMMA）**：`n_warp` 位全部分配给行轴 `row_all[warp_row_start + w]`；
   - **2D Warp 网格模式（`warp_split=(mw_bits, nw_bits)`，Ampere/CDNA）**：
     - `acc`：低 `mw_bits` 切分 $M$ 轴，高 `nw_bits` 切分 $N$ 轴；
     - `lhs` `(M, K)`：低 `mw_bits` 切分 $M$ 轴，高 `nw_bits` 填 `-1`（沿 `n_warp` 维度广播复制进 $\ker(M)$）；
     - `rhs` `(N, K)`：低 `mw_bits` 填 `-1`（沿 `m_warp` 维度广播复制进 $\ker(M)$），高 `nw_bits` 切分 $N$ 轴。
   - 特别注意：`get_hardware_port_layout` 为 `wgmma.rhs` 播种 `contiguous_axis=0`（即 $B[K, N]$ 中 $K$ 轴连续的规范 K-major 布局）。在 DeepSeek-V3 MLA 中，共享 `KV` 缓冲同时喂给 `QK`（`transpose_B=True`，反拉后行连续）与 `PV`（`transpose_B=False`，反拉后列连续），这一规范锚点立刻精确暴露出 `bwd_bwd` 扇出冲突！

#### 3.1.2 降维投影与广播一致性判定（消除在线 Softmax 假冲突）

- **`project_rows_layout`**（[`infer.py#L569-L611`](../laypipe/core/infer.py#L569-L611)）：对 `reduce` 输出仅保留 `kept_axes` 对应的行，随后**压缩掉所有归约后变全零的 $F_0$ 列**，同时完整保留 $V_{\text{lane}}$ 与 $V_{\text{warp}}$ 列（含零列）。于是 FlashAttention 中 `reduce(acc_s (64,64), dim=1)` 与 `proj(acc_o (64,128), kept=(0,))` 产出位级完全相同的 1D `(64,)` 布局（`n_reg=1`，每线程 2 个 FP32 寄存器），避免误报冲突。
- **`_layouts_agree_with_broadcast`**（[`infer.py#L614-L633`](../laypipe/core/infer.py#L614-L633)）：检查 2D 全秩操作数经 `project_rows_layout` 投影后，与 1D 广播源在 `b`、`dims[2:]`、全部 `V_lane + V_warp` 列上逐位相等，且非零 $F_0$ 列**集合相等**（线程内寄存器编号顺序自由）。

#### 3.1.3 三遍 $O(|V| + |E|)$ 扫描与循环尾检（[`infer.py#L755-L1093`](../laypipe/core/infer.py#L755-L1093)）

1. **Pass 1（前向拓扑扫描 + 循环体尾检）**：
   - `topo = graph.topo_order()`（忽略 `is_loop_carried=True` 回边）；
   - `load` $\to$ 128-bit 软种子；`wgmma`/`mma` $\to$ `acc` 硬种子；`reduce` $\to$ `project_rows_layout`；`broadcast` $\to$ 写入 `bcast_fwd_info[eid] = (src_l, free_axes)`；
   - `elem`/`cast`/`phi` 调用 `_merge_fwd_inputs`：将所有非广播入边推过 `view_matrix`（`cast` 再做 `repack_cast_layout`），若唯一去重布局集 $|S_{\text{fwd}}| = 1$ 且所有广播入边均通过 `_layouts_agree_with_broadcast`，则向所有出边透传；否则停止透传并记录 `join_stops[node.id] = mapped`；
   - **循环体尾检**：若存在已播种的 `is_loop_carried` 回边，对 `only_in_loop=True` 再扫一遍循环体，使 `const_init` 的 `phi` 布局向下流透并精准捕获 `init` vs `back` 汇合失配。
2. **Pass 2（反向拓扑扫描 + 循环体尾检）**：
   - `wgmma`/`mma`/`store` 对全部入边写入硬锚点 `bwd[eid]`；`reduce`/`broadcast` 不跨秩反推；
   - `elem`/`cast`/`phi` 将所有已播种出边经 `apply_view_backward`（`cast` 反向 `repack_cast_layout`）拉回，若 $|S_{\text{bwd}}| \ge 2$ 记入 `fork_stops[node.id]`，若 $|S_{\text{bwd}}| = 1$ 则向所有入边反推；随后执行对称的循环体尾检（用 `setdefault` 防止覆写已有锚点）。
3. **Pass 3（二维正交冲突提取与波前链连通分量去重）**：
   - **3.1 `bwd_bwd`（Fork 冲突）**：候选节点为 `fork_stops` $\cup$ 所有出度 $\ge 2$ 且 $\text{src\_sc} \cap \bigcap_{e \in \text{out}} \text{dst\_sc}(e) = \emptyset$ 的节点；认领其全部出边写入 `claimed_edges`；
   - **3.2 `fwd_fwd`（Join 冲突）**：候选节点为（`join_stops` 中下游无唯一 `bwd` 覆盖者）$\cup$ 所有入度 $\ge 2$ 且多源存储域总交集为空的 `elem`/`phi` 节点（不误伤双端口 `wgmma`/`mma`）；认领其全部入边；
   - **3.3 `fwd_bwd`（单边与直通链）**：遍历未认领边，正交判定 `geom_bad`（`l_s != l_d` 或广播保留轴失配）与 `scope_bad`（`src_sc & dst_sc == ∅`）：
     - **规则 3.3a（纯 Scope 冲突不折叠）**：若 `scope_bad and not geom_bad`（例如 Marlin 反量化后寄存器喂入 Hopper `wgmma.rhs{"shared"}`），立即单独发射，绝不被相邻几何链吃掉；
     - **规则 3.3b（几何波前链去重）**：将穿过透明直通节点（`kind ∈ {elem, cast, phi}` 且不在 `join_stops`/`fork_stops`）的相邻几何冲突边归为同一连通分量 `comp`，每条分量仅发射 1 个代表冲突（有唯一汇边选汇边，有唯一源边选源边），并将整条链存入 `chain_edges`，同时把分量内是否存在任意 `scope_bad` 合并进代表冲突。

#### 3.1.4 跨架构 2D Warp/Wavefront 网格策略（[`infer.py#L172-L382`](../laypipe/core/infer.py#L172-L382)）

对于 `arch.supports_2d_warp_grid == True` 的架构（Ampere `mma.sync`、AMD CDNA `mfma`），`compute_warp_partition(m_dim, n_dim, num_warps, arch, policy)` 精确匹配硬件分块：
- `FullRow (1)`：在 $m_w n_w = N_w$ 且 $(m_w k_m \mid M,\; n_w k_n \mid N)$ 下取**最大 $m_w$**（最小化 `n_warp`，使整行归约或级联 GEMM 留在本 Warp 内）；
- `FullCol (2)`：取**最大 $n_w$**（最小化 `m_warp`，使 `mma.rhs` 反量化权重仅做 1× 计算、消除多 Warp 重复）；
- `Square (0)`：最小化长宽比失衡度 $\big|\frac{M/(m_w k_m)}{N/(n_w k_n)} - \frac{M}{N}\big|$。

`select_graph_warp_policies` 在 Stage 2c 物化全图计划时按 4 条确定性拓扑规则自动决策：
1. 若 GEMM 涉及 `paired_contraction_k`、其寄存器输出直喂下游 `mma.lhs`（级联双 GEMM / FlashAttention QK$\to$PV）、或存在行归约 `reduce(dim=1)` 消费者 $\Rightarrow$ `FullRow (1)`；
2. 否则若 `mma.rhs` 经寄存器 `elem`/`cast` 消费了低精度权重（`load.elem_bits < rhs.elem_bits` 或 `PrepackHBM`）$\Rightarrow$ `FullCol (2)`；
3. 若多个兄弟 GEMM 的输出汇入同一个下游 `elem` 融合算子（如 SwiGLU 中 `silu(Cg) * Cu` 且仅部分预排），只要其一选了 `FullCol` 或 `FullRow`，同组默认 `Square` 兄弟自动继承相同策略，确保累加器 Warp 布局完全对齐；
4. 其余沿用默认 `Square (0)`，且若某策略不整除 Tile 尺寸则自动安全回退至 `Square (0)`。

---

### 3.2 Stage 2a：单定律轴等变传播、守卫体系与双硬件对偶（[`laypipe/core/axis_rules.py`](../laypipe/core/axis_rules.py)）

`apply_axis_equivariance(graph, op, edge, direction, L_s, L_d, fwd, bwd, arch)` 将所有算子统一为**一条 Einsum 轴等变定律**，返回 `(mech0_hits, or_branches)`（OR 列表中的每个元素是一组必须同时满足的 AND `PropStep`）。

#### 3.2.1 左乘仿射映射的方向约定与视图共轭

进入任意中间算子 `op` 时，算法首先把失配转化为该算子端口坐标空间中的可逆仿射置换 $(P_{\text{port}}, c_{\text{port}})$：
- **下行（`direction == "down"`）**：要把算子输入从 $L_d$ 改造成匹配上游的 $L_s$，求解 $\pi_{\text{dn}}(L_d) = L_s$，即 `solve_left_pi(L_s, L_d)`；
- **上行（`direction == "up"`）**：要把算子输出从 $L_s$ 改造成匹配下游的 $L_d$，先求边目标空间中的 $\pi_{\text{raw}}(L_s) = L_d$（`solve_left_pi(L_d, L_s)`），再**跨出边 `view_matrix` $V$ 共轭拉回算子自身输出空间**（`conjugate_pi_across_view(..., forward=False)`）：
  $$P_{\text{port}} = V^{-1} P_{\text{raw}} V, \qquad c_{\text{port}} = V^{-1} c_{\text{raw}}$$
随后立刻执行 **Guard 2（`_check_repeat_guard`）**：若任何带有奇数重复因子 `repeat[ax] > 1` 的轴无法独立块对角提取（`extract_axis_sub_pi is None`），立即终止传播。

#### 3.2.2 四类算子统一传播规则与四大典型算子推演

| 算子 | 方向 | 块对角拆解与精确动作 | 典型真实算子推演 |
| :--- | :---: | :--- | :--- |
| **`broadcast`** | `up` | 直接在算子空间投影 `in_ld = project_rows_layout(ld_op, op.shape, op.free_axes)`；若 `in_ls == in_ld`（变化全在丢弃轴），触发 **Mech 0 `broadcast_dropped_axis_absorb`**；否则发出单步 `bcast_proj_up`。 | 在线 Softmax 中 1D 行最大值 `m_max` 广播到 2D 分数矩阵，列轴重排直接 0 开销吸收。 |
| **`reduce`** | `down` | 要求 `is_block_diagonal_on_axes`；缩并轴变动需 `allow_reduce_reorder=True` 且满足 **Guard 1**（`missing_warp_dims_on_axes(L_s) <= missing_warp_dims_on_axes(L_d)`）。若自由轴未动 $\Rightarrow$ **Mech 0 `reduce_contraction_absorb`**；否则仅将自由轴子置换经 `embed_axis_pis` 下推。 | Softmax 行归约 `max`/`sum` 上游产生 K 轴（列轴）置换时，直接零开销吸收，无需搬运。 |
| **`reduce`** | `up` | 将输出自由轴置换提升为输入空间的 $\mathrm{diag}(\pi_{\text{free}}, I_K)$ 上推。 | 下游要求行轴重排时穿透归约上推。 |
| **`elem` / `cast` / `phi`** | `up` / `down` | 自由轴逐点等变：<br>• `up`：把 `ld_op`（`cast` 经 `repack_cast_layout`）同步推给全部入边形成 AND 子目标（自动跳过保留轴未变的 `broadcast` 兄弟）；<br>• `down`：把 `L_s` 推给全部出边，**同时对其他多输入兄弟入边发射 `*_sibling_up` 向上子目标**。 | Marlin `W_f = Cast(Wq) * Scale`：`W_f` 的 RS 布局上推穿透 `*` 与 `Cast`，`Scale` 沿 `N` 轴对齐，`Wq` 拿到目标布局直达 `Load`。 |
| **`wgmma` / `mma`** | `down` | 将 `lhs(M,K)` 或 `rhs(K,N)` 块对角拆解为 `(sub_k, sub_f)`（拒绝交叉混合 `(m, k^m)`）：<br>• `k_moved`（需 `allow_reduce_reorder`）$\Rightarrow$ 构造 `sib_pi = embed_axis_pis(sib_shape, {sib_k_ax: sub_k})`，**转向兄弟操作数向上回传**（输出 $C$ 纹丝不动！），附带 `rewrite={"kind": "paired_contraction_k", ...}`；<br>• `f_moved` $\Rightarrow$ 把 `sub_f` 嵌入 $C$ 的对应自由轴下推，并同步给 `acc` 发兄弟上推。 | **FP8 FlashAttention / MLA `PairedK`**：`acc_s (FP32) -> cast(FP8) -> PV.lhs` 的 16-token $K$ 轴寄存器位失配向下撞击 `PV`，不经过 `S_s` SMEM 桥，直接通过 `contraction_k_sibling` 转向 `PV.rhs` 上推至 `load_V`，由 `PrepackHBM` 或 `KV` 既有 SMEM 桥免费吸收！ |
| **`wgmma` / `mma`** | `up` | **① GEMM 转置恒等式 $(AB)^\top = B^\top A^\top$**：若 `(P_port, c_port)` 等于 `(V_c_t, 0)` 或目标布局与转置累加器 `ct_in_orig` 仅差 `identity`/`zero_reg_rename`（同时兼容方阵与非方阵 $M \neq N$ Tile），直接生成 **`gemm_transpose_dual`** AND 分支：互换 $B^\top \to \text{lhs}$、$A^\top \to \text{rhs}$ 上推至双输入，并设 `target_scope="shared"`；<br>**② 一般块对角**：拆解 `(sub_m, sub_n)` 分别上推 `lhs`、`rhs`、`acc`。 | **Two-GEMM Transpose (`act(A@B)^T @ D`)**：`GEMM2.lhs` 携带 `view_perm=(1,0)` 上推至 `GEMM1` $\to$ 触发 `gemm_transpose_dual` 翻转 `GEMM1` 为 $B^\top A^\top$，彻底消除两 GEMM 之间的 `S_s` SMEM 转置桥（A100 省 32 KiB SMEM、H100 解锁 `s=3`）。 |

#### 3.2.3 硬件代数例外：Hopper WGMMA 双线性对偶 `try_wgmma_bilinear_dual`（[`axis_rules.py#L685-L756`](../laypipe/core/axis_rules.py#L685-L756)）

Hopper `wgmma.mma_async` 硬件规定 **B 槽强制来自 SMEM（`rhs: {"shared"}`），仅 A 槽允许来自寄存器（`lhs: {"reg", "shared"}`）**，且 FP8 硬件禁止 MN-major B 描述符。当出现：
- 寄存器反量化直喂 B 槽（`elem{"reg"} -> wgmma.rhs{"shared"}`，纯 Scope 冲突），或
- Hopper FP8 非 K-major 权重直喂 B 槽（`load_fp8 -> wgmma.rhs`，无 MN-major 硬件支持）时，

只要另一操作数 `lhs` 允许驻留 SMEM（`"shared" in lhs_out_scopes`），`try_wgmma_bilinear_dual` 立即生成双 AND 子目标重写 `wgmma_bilinear_dual`：
1. **上行 Marlin 推导子目标（`dirs={"up"}, target_scope="reg"`）**：将 $(N, K)$ 空间下的 WGMMA-RS `lhs` 硬件布局经 $V_b^{-1}$ 拉回原 B 边，穿透反量化 `elem`/`cast` 或直达 FP8 `load`，自动推导出 128-bit GF(2) `PrepackHBM`；
2. **下行 $C^\top$ 上浮子目标（`dirs={"down"}`）**：将 $V_c = \text{perm}(1, 0)$ 左乘至所有输出边并推往循环外 Store 处一次性吸收；**关键优化**：遇到 `is_loop_carried=True` 且 `dst.attrs["const_init"] == True` 的零初始化累加器回边直接跳过（因为 $0^\top = 0$ 是循环不变量），避免无意义的循环回边死锁。

---

### 3.3 Stage 2b：方向可控 BFS 传播与闭环四级吸收池（[`laypipe/core/propagate.py`](../laypipe/core/propagate.py)）

#### 3.3.1 `propagate_edge` 方向控制主循环（[`propagate.py#L815-L928`](../laypipe/core/propagate.py#L815-L928)）

队列元素为 8 元组 `(eid, cur_Ls, cur_Ld, dirs, s_sc, t_sc, fp, last_op)`：
1. **有效深度与去重门控**：以 `(eid, cur_Ls, cur_Ld, dirs, s_sc, t_sc)` 去重；限制 `_effective_depth(fp) <= max_depth`（默认 4）且物理步长 `len(fp) <= max(max_depth * 3, 14)`。其中 `_effective_depth` 对不含 `rewrite` 的纯 `elem`/`cast` 透传步计 `0` 跳，确保多步融合激活（如 SiLU/Sigmoid/Softmax）能顺畅穿透；
2. **0 跳原地吸收**：首先调用 `emit_edge_mechanisms` 产出当前边上的全部合法 Mech 0–3 吸收方案，经 `_passes_loop_hoist_guard(p, origin_depth)` 过滤（绝不把循环外冲突以非零循环内代价推入循环内）；若已达到 `zero_reg_rename` 且存储域兼容，停止继续展开该分支；
3. **方向受控展开**：仅遍历 `d ∈ dirs` 且 `op_id != last_op` 的端点，附加三道防爆/防错门控：
   - **Fork 保护**：单边上行（`d == "up"`）遇到多消费者 Fork（`len(out_edges) >= 2`）立即停止，绝不单边擅改破坏兄弟消费者；
   - **HBM 停靠**：遇 `load` 上行或 `store` 下行直接停止（已在第 2 步由边界吸收器完整覆盖）；
   - **纯 Scope 冲突门控**：当 `not scopes_ok`（如 `elem{"reg"} -> wgmma.rhs{"shared"}`）时，**严禁**普通左乘传播绕过存储域边界，仅允许在下行撞击 `wgmma`/`mma` 时尝试 `try_wgmma_bilinear_dual`；对 Hopper FP8 `wgmma.rhs` 也主动尝试 `try_wgmma_bilinear_dual`；
4. **AND 子目标联立 `_solve_and_subgoals`**（[`propagate.py#L774-L812`](../laypipe/core/propagate.py#L774-L812)）：当规则产生多条 AND 子步时，递归调用 `propagate_edge`（每支保留最优前 8 个），对其笛卡尔积调用 `merge_subplans`（即时执行 Rule A 检测，若同节点被赋不同 `node_pis` 立即剪枝）并做局部帕累托修剪。

#### 3.3.2 闭环四级吸收机制（Mech 0–3）与精确资源计数

所有代价计数器均为**无魔法常数的精确硬件物理量**（`_tile_bytes`、`_ideal_32b_sectors = ceil(tile_bytes / 32)`、`_regs_per_thread = (1 << n_reg) * prod(repeat)`）：

| 机制 | 所在函数 | 合法条件 | 精确资源账本（`CarrierContract`） |
| :--- | :--- | :--- | :--- |
| **Mech 0** | `emit_load` / `emit_store` / `emit_edge` | `_is_zero_cost_reg_rename(L_s, L_d)` 且存储域相交（含算子内 Reduce/Broadcast 吸收） | `extra_smem=0, shfl=0, bar=0`。**关键设计**：Load 边界匹配时仍同时发射 `mech0_g2r`（`reg`）与 `mech2_g2s_direct`（`shared, can_async_copy=True`），为下游异步流水线与 WS 保留选项！ |
| **Mech 1** | `emit_edge` / `emit_load` / `emit_store` | • 片上边：`solve_right_T` 分类为 `slot`/`select` 或 `shfl`（`rounds <= max_shfl_rounds=3`）；<br>• HBM 边界：`factorize_filtration` 满足 Law 2 充要条件 | `scope="reg"`, `extra_smem=0`, `shfl_words = rounds * regs_per_thread`, `gmem_sectors_32b = ideal_sec`。 |
| **Mech 2a** | `emit_load` (`G2S+LDSM/LDS`) | `can_tile_g2s_tma()` 且目标允许 `reg` | `scope="shared"`, `extra_smem=tile_bytes`, `can_async_copy=True`, `early_release=True`, `swizzle = synthesize_swizzle`。若无硬件 `ldsm.trans`（如 FP8 转置或 CDNA）则走 SMEM Law 2 `LDS.128 + SHFL`；若 `_feeds_scalar_dequant_mma`（A100 `mma.rhs` 或 CDNA 亚 16-bit 无 `ldmatrix` 反量化），显式惩罚 `bank_conflict_way = max(bc, 32 // elem_bits)`，在静态阶段准确暴露标量 `ld.shared.u8` 瓶颈！ |
| **Mech 2b** | `emit_load` / `emit_edge(s_sc="shared")` | WGMMA LHS SS 或 `elem_bits ∈ wgmma_mn_major_bits` 的纯 2D 转置 RHS | `scope="shared"`, `extra_smem=0`, `can_async_copy=True`；共享 SMEM 双读口时对两个读口联合调 `synthesize_swizzle`。 |
| **Mech 2c** | `emit_load` / `emit_store` | `not can_tile_g2s_tma()` 或无其他合法方案的兜底 | `scope="reg"`, 未合并扇区惩罚 `_uncoalesced_32b_sectors = ideal_sec * min(8, 2^{miss+1})`（`miss` 为缺失的 128-bit 连续低位个数）。 |
| **Mech 2d** | `emit_load` (`PrepackHBM`) | `hb.mutability == "static_weight"` 且 `solve_left_pi` 存在且通过 `check_affine_preserves_box(P, c, valid_shape)` | **同时发射 `shared`（`can_async_copy=True`，支持 TMA/WS）与 `reg`（0 SMEM）双变体**，标记 `prep_action = f"prepack_{name}"`，记录 `repacks` 元数据。 |
| **Mech 3** | `emit_edge` / `emit_load`（兜底保非空） | 任意无法被 Mech 0–2 解决的冲突（如 Hopper FP8 静态/动态转置、跨 Warp 搬运） | • `mech3_smem_new_buf`：`extra_smem=tile_bytes, bar_ops=1`，Fork 消费者置 `early_release=True`；<br>• `mech3_smem_in_place`（仅当 `s_sc == "shared"`）：`extra_smem=0, bar_ops=2, early_release=False`。 |

#### 3.3.3 Fork (`bwd_bwd`) 与 Join (`fwd_fwd`) 的基点求解（[`propagate.py#L971-L1155`](../laypipe/core/propagate.py#L971-L1155)）

- **`bwd_bwd`（多消费者扇出，例如 MLA 的共享 `KV` 缓冲）**：
  1. **独立双 Load 探索**：若 Fork 节点是 `load`，先为每个消费者独立调用 `emit_load_mechanisms` 并组合，生成「双读 HBM、零共享 SMEM 争用」候选；
  2. **共享基点 $(r_0, s_0)$ 枚举**：候选布局 $r_0 \in \{L_{\text{fwd}}\} \cup \{L_{\text{cons},i}\}$、候选存储域 $s_0 \in \text{up\_allowed\_scopes}$：
     - 若 Fork 非 `load` 且 $r_0 \neq L_{\text{fwd}}$，先调用 `apply_axis_equivariance(..., "up")` 将基点向上锚定；
     - 对每个消费者边：若已与 $(r_0, s_0)$ 匹配则发零代价 `fork_match` 契约（若源为 `load` 且 $r_0 \neq L_{\text{fwd}}$ 则经 `emit_load_mechanisms` 触发 `PrepackHBM`/Law 2）；否则固定 `src_scope = s0`、**仅向下 `dirs={"down"}`** 调用 `propagate_edge`；
  3. **联合 Swizzle 重算与单次 HBM 计费**：当 $s_0 = \text{"shared"}$ 且多个消费者共享同一零额外 SMEM 缓冲时，`_combine_fork_shared_swizzle` 收集**全部共享读口**统一重新合成全局最优 Swizzle；同时对 Load Fork 校准确保 HBM `gmem_sectors_32b` 严格只计 1 次（既不漏计为 0，也不重复翻倍）。
- **`fwd_fwd`（多生产者汇合）**：镜像对称，枚举目标基点 $(r_0, s_0)$，对不匹配生产者固定 `target_scope = s0`、**仅向上 `dirs={"up"}`** 传播。

---

### 3.4 Stage 2c/2d：多冲突联立、9D 帕累托剪枝与 6 项独立校验（[`compose.py`](../laypipe/core/compose.py) & [`verify.py`](../laypipe/core/verify.py)）

#### 3.4.1 足迹连通分量分解与增量折叠（[`compose.py#L106-L169`](../laypipe/core/compose.py#L106-L169), [`#L533-L580`](../laypipe/core/compose.py#L533-L580)）

1. **真实耦合建图 `find_footprint_components`**：收集每个冲突 $c$ 全部候选的足迹边 `fp_edges[c]`、足迹节点 `fp_nodes[c]`、变更节点 `mut_nodes[c]` 以及非 MMA 共享算子节点 `shared_op_nodes[c]`（`load`/`store`/`elem`/`cast`/`phi`）。两个冲突连边当且仅当：
   $$(\text{fp\_edges}_1 \cap \text{fp\_edges}_2) \;\lor\; (\text{mut\_nodes}_1 \cap \text{fp\_nodes}_2) \;\lor\; (\text{mut\_nodes}_2 \cap \text{fp\_nodes}_1) \;\lor\; (\text{shared\_op}_1 \cap \text{shared\_op}_2) \neq \emptyset$$
   彼此独立的分量完全解耦求解。
2. **分量内增量折叠（Incremental Fold）**：
   - 在同一个连通分量内，不直接对全部分支做一次性截断笛卡尔积（那会因截断 `[:8]` 饿死 WS-ready 方案或在多 GEMM DAG 上组合爆炸），而是逐个冲突向 `frontier` 增量折叠 `apply_rule_a_b(graph, (p_acc, p_cur))`；
   - **关键细节**：中间每步帕累托剪枝以 `(capability_group(p), tuple(sorted(p.node_pis.keys())))` 分组！因为像 SwiGLU 这样含两个共享尾声的双线性对偶（Gate + Up），第一个冲突产生的 Dual 计划在第二个冲突尚未折叠进来时会携带一条临时 epilogue 桥，按 `node_pis.keys()` 分组可以保护它不被普通计划提前剪掉，待第二个兄弟 Dual 折叠进来后即可互相抵消临时桥！

#### 3.4.2 冲突边界调和：Rule A / Rule B1 / Rule B2（[`compose.py#L176-L320`](../laypipe/core/compose.py#L176-L320)）

当组合内多个计划重叠到同一节点、同一边或同一权重张量时，`apply_rule_a_b` 与 `_reconcile_overlapping_edge` 按精确规则裁决：

| 规则 | 重叠情形 | 裁决动作与物理含义 |
| :--- | :--- | :--- |
| **Rule A（节点排异）** | 同一中间节点出现两个不同 `node_pis` | 立即返回 `None` 拒绝（逻辑坐标代数矛盾）。 |
| **Rule A（HBM 排异）** | 同一 `load_node` 出现两个不同离线 `(P_rows, c_off)` 重排；或该张量被 `PrepackHBM` 的同时另一出边仍期望未重排原布局（`fork_base_shared` / `mech2_g2s_direct`） | 立即返回 `None` 拒绝（同一 HBM 权重不可能同时以两种物理布局存在）。 |
| **Rule B1（Dual 取代）** | 仅一方含 `wgmma_bilinear_dual` / `gemm_transpose_dual` | Dual 计划已经用变换后的新布局重算了该边吸收方案，**胜出并取代**过时的旧局部契约。 |
| **Rule B1（兄弟 Dual 互消）** | 双方均为 Dual，且一方在该边上是 `mech0_dual_subsumed` 占位契约 | `mech0_dual_subsumed` 胜出，直接消除另一方试探性的 `mech3_smem_new_buf` 桥（如 SwiGLU 融合尾声）。 |
| **Rule B1（`PairedK` 免费搭便车）** | 一方为 `paired_contraction_k`，另一方在共享边上已有 `mech3_smem` 转置桥 | 将 `shfl_words` 清零、动作升级为 `*_paired_k`：**16-token $K$ 轴置换零额外 SMEM、零额外屏障免费融入既有片上 SMEM 转置桥**（如 FP8 MLA 中 `KV` 桥同时完成转置与 `PairedK` 重排）！ |
| **Rule B2（共享去重）** | 同边完全相同的 `CarrierContract`，或同边两个同域 `PrepackHBM` | 相同契约只计一次；双 `PrepackHBM` 保留 `(extra_smem_bytes, bar_ops)` 更低者。 |

最终仅从每条活跃 `prep_action` 边的**胜出拥有者（`contract_owner[eid]`）**收集 `filtered_repacks`，彻底杜绝被取代计划的僵尸重排元数据泄漏。

#### 3.4.3 9D 循环分账帕累托剪枝与三桶平衡截断（[`ir.py#L818-L852`](../laypipe/core/ir.py#L818-L852), [`compose.py#L46-L100`](../laypipe/core/compose.py#L46-L100)）

- **能力桶分区键 `capability_group(plan)`**：
  $$\text{cap}(\Phi) = \text{sorted}\Big\{\big(\text{eid},\; c.\text{scope},\; \mathbb{I}_{d>0} c.\text{can\_async\_copy},\; \mathbb{I}_{d>0} c.\text{early\_release},\; \mathbb{I}_{c.\text{prep\_action} \neq \text{None}}\big)\Big\}$$
  **只在 `capability_group` 完全相同的候选内部比较帕累托支配**——因此保留了异步搬运、早释放或离线预排能力的方案，绝不会被不能开 WS 的 0-SMEM `G2R` 方案支配剪掉。
- **9D 精确资源向量 `resource_key(plan)`**（严格隔离循环内热区 `loop_depth > 0` 与循环外冷区 `loop_depth == 0`）：
  $$\vec{r}(\Phi) = \big(\underbrace{\sum \Delta\text{SMEM}_{\text{in}},\; \sum \text{Sec}_{\text{in}},\; \sum \text{SHFL}_{\text{in}},\; \sum \text{Bar}_{\text{in}},\; \max \text{BC}_{\text{in}}}_{\text{5 维循环内热开销}},\; \underbrace{\sum \Delta\text{SMEM}_{\text{out}},\; \sum \text{Sec}_{\text{out}},\; \sum \text{SHFL}_{\text{out}},\; \sum \text{Bar}_{\text{out}}}_{\text{4 维循环外一次性开销}}\big)$$
  向量 $a$ 支配 $b$ 当且仅当 $\forall k,\; a_k \le b_k$ 且 $\exists k,\; a_k < b_k$（零主观标量权重）。
- **三桶轮转平衡截断 `_balanced_cap(plans, max_keep)`**：当无支配前沿超过 `max_keep`（分量上限 16、全局上限 64）时，将候选分为 3 桶轮转抽取：① WS-ready（无循环内 G2R）且含重写/Prepack；② WS-ready 普通；③ 非 WS-ready（含循环内 G2R），确保高价值解空间不被低 SMEM 的 G2R 刷屏淹没。

#### 3.4.4 无冲突边双域物化与 6 项独立静态不变量校验（[`compose.py#L376-L483`](../laypipe/core/compose.py#L376-L483), [`verify.py`](../laypipe/core/verify.py)）

- **无冲突双域展开 `materialize_unconflicted_edges`**：先按 `_effective_dst_port` 计入 Dual 算子的 `lhs <-> rhs` 端口互换；对最多 3 条满足以下条件之一的无冲突边生成双变体（单基最多 4–8 个变体）：
  1. 目标为双域端口 `wgmma.lhs`（同时允许 `reg` 与 `shared`）$\Rightarrow$ 同时物化 **RS（`reg`）** 与 **SS（`shared` + Swizzle，含 `dual_r2s_wgmma_ss` 释放寄存器）**；
  2. 循环内 `Load -> reg` 边 $\Rightarrow$ 同时物化 **G2R（`reg`）** 与 **G2S+TMA（`shared`, `can_async_copy=True`）**；
  随后在 2D Warp 架构上调用 `select_graph_warp_policies` 附加 `warp_policies`。
- **独立静态复查器 `verify_plan(orig_graph, plan, arch)`**（零依赖 `propagate.py` 内部状态，逐项核查 **6 项硬不变量**）：
  1. **全边覆盖与端口存储域合法性**：每条边必有合法 `CarrierContract`；经 Dual 端口互换后，`scope=="reg"` 要求源/宿端口均允许 `"reg"`；`scope=="shared"` 要求直连双端允许 `"shared"` 或具备合法桥接动作（`mech2_*`/`mech3_smem`/`dual_*`/`fork_base_shared`）；**硬拒绝 Hopper 上非 `wgmma_mn_major_bits`（如 FP8）的 `mn_major` 动作**；
  2. **节点仿射可逆性与重写合法性**：`node_pis` 中所有 $P$ 必可逆（`invert_f2(P) is not None`）；`paired_contraction_k` 必满足 `op.allow_reduce_reorder == True` 且 `lhs_edge`/`rhs_edge` 有效；
  3. **HBM 边界安全**：共享/TMA 的 Load/Store 必通过 `can_tile_g2s_tma()`；所有 `repacks` 必满足 `mutability == "static_weight"`、单张量唯一重排、$P$ 可逆且通过 `check_affine_preserves_box(P, c_off, hb.valid_shape)`；
  4. **公开 Store 输出闭合**：任何 `store` 节点不得携带非恒等 `node_pis`（确保公开输出张量布局与用户 ABI 100% 一致）；
  5. **资源账本一致性**：所有计数非负，`bank_conflict_way >= 1`；`mech3_smem_in_place` 必满足 `bar_ops >= 2`；`mech3_smem_new_buf` 必满足 `extra_smem_bytes > 0` 且 `bar_ops >= 1`；
  6. **跨架构 2D Warp 策略合法性**：1D 架构上 `warp_policies` 必为空；2D 架构上每条 `(pol_id, mw, nw)` 必满足 `pol_id ∈ {0,1,2}`、`mw * nw == num_warps` 且 `(mw * m_atom) | M`、`(nw * n_atom) | N`。

---

## 4. 流水线与联调核心：条件流水线合成与 `ptxas`-First 联合调优

### 4.1 动机：为什么不能解耦，也不能盲目做笛卡尔积？

在现代 GPU 上，**Layout $\Phi$ 与 Pipeline $P$ 构成强耦合的离散博弈（2×2 离散纳什陷阱）**：
- **Layout 决定 Pipeline 的物理合法域与悬崖位置**：是否保留了循环内 `G2R` 直接决定 Hopper WS 是否合法；是否消除了 `W_s`/`S_s` SMEM 桥或启用 `PrepackHBM` 直接改变单阶段 SMEM 占用，从而决定 `s=3/4` 是否跨越 H100 `116,224 B`（2-CTA 悬崖）或触发 227 KiB OOM；是否触发 `Early_Release` 决定缓冲能否非对称降深；
- **Pipeline 反过来改变最优 Layout 与 Tile**：在深流水（`s=3/4`）或 WS 寄存器重配下，某些看似 SMEM 略高但寄存器轻量的 `SS`/对偶布局反超 `RS`；而解耦的 `Layout-First + NativePP` 在 H100 MLA 上直接引爆 `4,432 B` Spill（慢 3.81×），在 A100 Triton SwiGLU 上引爆 `80 B` Spill（慢 43.5%）。

与此同时，全空间笛卡尔积 `Tile × Layout × (Stages × WS × PrepMode × RegProfile)` 动辄数千至上万组合，全编译不可承受。LayPipe 通过**契约驱动条件合成 + 4 道零 GPU 硬门控 + 分层抽样 + `ptxas`-First 单调剪枝**，在编译前就合法砍掉 **72%–98.4%** 空间，并用极小实测预算（$B=4\sim 16$）逼近 **97.4%–100% Oracle**。

---

### 4.2 零编译调度投影、三阶段 SMEM 核算与 4 道物理硬门控（[`laypipe/core/pipeline.py`](../laypipe/core/pipeline.py)）

#### 4.2.1 `materialize_sched_graph` 与三阶段精确 SMEM 核算（[`pipeline.py#L69-L202`](../laypipe/core/pipeline.py#L69-L202)）

1. **零编译投影 `materialize_sched_graph(graph, layout_plan)`**：在纯 Python 内存中把每个节点映射为 `SchedOp(kind ∈ {copy, gemm, elem, reduce, store}, loop_id, phase, async_done)`，把每条边及其 `CarrierContract` 映射为 `SchedBuf` 与 `SchedDep(iter_dist=0/1)`，并一次扫描汇总两项全局布尔开关：`has_inloop_g2r` 与 `has_inloop_async_shared`。
2. **多消费者共享缓冲去重 `_dedup_shared_bufs`**：相同物理缓冲名 `buf.name` 的共享主缓冲只计一次（按多版本深度 $V_b$ 放大），而挂在同名源上的二次 `new_buf` 克隆（`extra_smem_bytes > 0`）单独标记 `is_extra_clone=True`，仅按单缓冲 $V=1$ 计入。
3. **三阶段精确容量公式 `estimate_plan_smem_bytes(sgraph, pipe)`**：
   - Prologue 持久缓冲（如 FlashAttention `Q_s`，在循环内仍需驻留读取）：计入 `s_pro`；
   - Epilogue 专用缓冲（如 `C_s`，循环结束后才启用，与循环缓冲生命周期互斥）：计入 `s_epi`；
   - 循环内共享缓冲：
     - 若 `edge_id in pipe.versions`（涵盖异步 Load 与 Producer-Offload Prep 输出管道）：计入 $V_b \cdot \text{tile\_bytes}_b$，且 WS 下每条异步/多版本管道计入 `n_mbar += 2 * V_b` 个 8-byte `mbarrier`；
     - 非 Load 的单缓冲临时桥（如 `W_s`, `S_s`, `new_buf`）：恒按 $V=1$ 计入；
   - 最终峰值 SMEM：
     $$S_{\text{total}} = \max\!\big(S_{\text{pro}},\; S_{\text{pro}} + S_{\text{loop}} + 8 \cdot N_{\text{mbar}} \cdot \mathbb{I}_{\text{WS}},\; S_{\text{epi}}\big)$$

> **数值实例（`Early_Release` 非对称降深跨越 2-CTA 悬崖）**：
> 设某 H100 算子有两个循环内 16 KiB 缓冲 $A_s$（早释放）与 $B_s$（晚释放）及 32 KiB 持久缓冲。对称深度 $d=3$ 时需 $32 + 3\times(16+16) = 128\text{ KiB} > 116,224\text{ B}$（跌至 1 CTA/SM）；启用 `Early_Release` 非对称降深（$V_A = 2, V_B = 3$）后降为 $32 + 2\times 16 + 3\times 16 = 112\text{ KiB} < 116,224\text{ B}$，重新跨回 **2 CTA/SM**！

#### 4.2.2 4 道零 GPU 物理硬门控 `check_hard_gates`（[`pipeline.py#L210-L263`](../laypipe/core/pipeline.py#L210-L263)）

| 门控 | 精确数学判据 | 拦截的非法物理状态 |
| :--- | :--- | :--- |
| **Gate 1（SMEM 容量墙）** | `estimate_plan_smem_bytes(sg, pipe) <= arch.smem_cap_bytes` | 静态拦死超 227 KiB (H100) / 163 KiB (A100) / 64 KiB (CDNA) 的 SMEM OOM。 |
| **Gate 2（异步与 WS 合法性墙）** | 若 `pipe.warp_specialize`：`arch.supports_ws == True` $\land$ `not sg.has_inloop_g2r` $\land$ `(not sg.loops or sg.has_inloop_async_shared)` | 禁止在 Ampere/CDNA 开启 WS；禁止含循环内同步 `G2R` 或无异步共享 Load 的布局强开 WS（避免编译器报错或死锁）。 |
| **Gate 3（Warp 对齐与寄存器守恒墙）** | `num_warps > 0`；Hopper WGMMA 要求 `num_warps % 4 == 0`；若 WS 指定 `(prod_r, cons_r)`，要求 $(4 \cdot W_{\text{sz}}) r_{\text{prod}} + (N_w \cdot W_{\text{sz}}) r_{\text{cons}} \le \text{reg\_file\_per\_sm}$ | 拦截不合法的 WGMMA Warpgroup 线程数与超出 SM 65,536 寄存器总量的 `setmaxnreg` 配置。 |
| **Gate 4（同阶段寄存器边不变量 & 迭代上限）** | 对任意迭代内（`iter_dist == 0`）且 `scope == "reg"` 的依赖边，必有 `stages[prod_op] == stages[cons_op]`；且若循环次数已知，`num_stages <= max(1, min_trip)` | 拦截跨阶段撕裂寄存器 Fragment 生命周期的非法软件流水线，以及超过循环次数的冗余预取级数。 |

---

### 4.3 条件流水线合成算法 `synthesize_pipelines`（[`pipeline.py#L270-L709`](../laypipe/core/pipeline.py#L270-L709)）

对每个通过校验的 `LayoutPlan`，`synthesize_pipelines` 按以下机制条件生成结构合法且去重的 `PipelinePlan` 集合（按 `(ws, prep_mode, num_warps, num_stages, versions, len(sync_edges))` 去重，且每个候选生成前都必须通过 `check_hard_gates`）：

#### 4.3.1 依赖安全优先级列表调度 `schedule_inloop_ops`（[`pipeline.py#L397-L450`](../laypipe/core/pipeline.py#L397-L450)）

对给定循环内算子集合 `op_ids`，基于全部迭代内依赖边（`iter_dist == 0`）运行 Kahn 优先级拓扑排序（同优先级按原拓扑序稳定打破平局）：
- **1-Group 优先级**：`async copy (3) > gemm (2) > early_release 末消费者 (1) > elem/reduce/store (0)`；
- **WS Consumer 优先级**：`gemm (3) > early_release 末消费者 (2) > elem/reduce (1) > sync copy/store (0)`。

随后 `_first_use_ranks` 依据调度后的 Consumer 顺序计算每个共享缓冲被 Consumer **首次读取的次序**，反向决定 Producer 发射 TMA 的紧迫度顺序（最早被 Consumer 消费的缓冲最先发射 TMA！）。

#### 4.3.2 早释放检测 `_detect_early_release_bufs` 与 Producer Data-Prep 闭包 `_detect_producer_prep_ops`

1. **早释放缓冲检测**（[`pipeline.py#L270-L296`](../laypipe/core/pipeline.py#L270-L296)）：对每个共享缓冲名汇总其全部消费者的最大调度位次 `max_cons_pos[name]`；只要契约标记 `early_release=True` 或 `max_cons_pos[name] < last_loop_pos`（在循环结束前即使用完毕，如 Marlin 的 `Wq_s` 在反量化后即释放），即可在消费完毕瞬间提前释放槽位并安全降低多版本深度。
2. **Producer Data-Prep 卸载闭包**（[`pipeline.py#L299-L394`](../laypipe/core/pipeline.py#L299-L394)）：自动识别可从 Consumer 卸载到 Producer WG0 执行的 SMEM$\to$SMEM 数据准备算子（如片上解包/转置桥），必须同时满足 4 条准入准则 + 不动点剪枝：
   1. 必须是循环内、非循环携带（无 `iter_dist > 0` 边）的 `elem` 或 `cast` 算子；
   2. 至少有 1 条来自循环内 Producer（`async load` 或前驱 Prep 算子）的输入，**全部输入（含 Prologue）均须为 `scope == "shared"`**（严禁读取 Consumer 私有 `local.fragment`）；
   3. 全部循环内输出均写入 `scope == "shared"` 并被下游消费；
   4. **不动点无竞争剪枝**：反复剔除任何「其原始 `async load` 输入同时被非 Prep 的 Consumer 算子直接读取」的 Prep 算子，确保原始 Load 缓冲归 Prep 独占，在 4-warp 统一 Producer 与 3-Role Split-WG0 中均实现零 TMA 竞态。

#### 4.3.3 四种流水线形态结构对照

```mermaid
flowchart LR
    subgraph M0["1. 1-Group (No-WS, H100 & A100)"]
        direction TB
        G0["全 CTA 同组 (group=0)<br/>async load -> stage 0 (V=S)<br/>全部计算算子 -> stage S-1 (Gate 4)"]
    end
    subgraph M1["2. WS consumer (Hopper 2-Role)"]
        direction TB
        P1["Producer (1w: 0..1)<br/>按 Consumer first_use 序发 TMA"] -->|"pipe_b (V=d 或 Early_Release d-1)"| C1["Consumer (4..4+Nw)<br/>按 issue_prio 调度 + 早释放"]
    end
    subgraph M2["3. WS producer_unified (Hopper 2-Role 4w)"]
        direction TB
        P2["Producer WG0 (4w: 0..4)<br/>Phase 1: 直连 TMA (优先)<br/>Phase 2: 独占原始 Load(V=1) + 128t Prep"] -->|"pipe_direct & pipe_prep_out (V=d)"| C2["Consumer (4..4+Nw)"]
    end
    subgraph M3["4. WS producer_split (Hopper 3-Role Split-WG0)"]
        direction TB
        L3["Load (1w: 0..1)<br/>纯非阻塞 TMA"] -->|"pipe_raw (V=2)"| PR3["Prep (2w: 2..4)<br/>64t SMEM Prep"]
        L3 -->|"pipe_direct (V=d)"| C3["Consumer (4..4+Nw)"]
        PR3 -->|"pipe_prep_out (V=d)"| C3
    end
```

- 在 WS 模式下，对每个深度 $d \in \{2, 3, 4\}$（不超过 `eff_max_stages`）：
  - **2a（对称深度）**：所有 Consumer 面向管道统一取深度 $d$；
  - **2b（非对称 `Early_Release` 深度）**：若 $d \ge 3$ 且 `0 < len(mode_early) < len(ordered_bufs)`，对早释放缓冲自动降深为 `max(2, d - 1)`，晚释放缓冲维持 $d$，以更低 SMEM 保持等效隐藏深度。

---

### 4.4 `ptxas`-First 联合调优与分段 $R$ 摊销（[`laypipe/core/tuner.py`](../laypipe/core/tuner.py)）

`ptxas_guided_tune` 是 100% 后端无关的联调引擎（TileLang 与 Triton/Gluon 共用同一套实现），执行流程如下：

```mermaid
flowchart TD
    A["graph_by_tile: {tile -> (Graph, Pareto LayoutPlans)}"] --> B["1. build_conditional_joint_pool<br/>条件合成 P(Phi) + 注入 native_equivalent 安全兜底<br/>+ 附加 1 组均衡 WS reg_profile + check_hard_gates 零编译过滤"]
    B --> C["2. stratified_shortlist<br/>loop_weighted_score 评分 + 按 (tile, family, WS) 分桶<br/>每 Tile 领衔 (最优1G, 最优WS) + 4 级轮转抽样"]
    C --> D{"遍历短名单<br/>(直到 measured == budget)"}
    D --> E{"单调阶段斩杀检查<br/>num_stages >= killed_min_stage[fam]?"}
    E -- "是 (零编译跳过!)" --> D
    E -- "否" --> F["compile_fn(jp) -> (art, PtxasLedger, ir_sha256)"]
    F --> G{"ir_sha256 in seen_ir?"}
    G -- "是 (IR去重跳过!)" --> D
    G -- "否" --> H{"ptxas-First 悬崖门控 (计时前!)<br/>SMEM OOM ∨ Spill>64B ∨ 假异步?"}
    H -- "触发" --> I["更新 killed_min_stage[fam] = min(prev, num_stages)<br/>跳过 GPU 计时"] --> D
    H -- "通过" --> J["bench_fn(art, jp) -> (t_call, t_prep, max_err, ok)"] --> D
    D -- "结束" --> K["3. 按 J(R)=t_call+t_prep/R 选最优<br/>+ build_piecewise_r_schedule 输出分段凸包"]
```

#### 4.4.1 无魔法常数的循环加权评分 `loop_weighted_score`（[`tuner.py#L84-L137`](../laypipe/core/tuner.py#L84-L137)）

每个合法 `JointPlan` 被映射为 4 元字典序评分（越小越优）：
$$\text{score}(u, \Phi, P) = \big(\mathbb{I}_{\text{native}},\; \mathbb{I}_{\text{smem} > S_{\text{2cta}}},\; C_{\text{in}} + C_{\text{out}} + \delta_{\text{stage}} + \delta_{\text{prep}} + \delta_{\text{layout}},\; \text{smem}\big)$$
- **主优先级 1（2-CTA 悬崖避让）**：`over_2cta_cliff = 1` 若估算 SMEM 超过 `arch.smem_2cta_cliff_bytes`，优先把能放进 2 CTA/SM 盆地的方案排在前面；
- **主优先级 2（循环频率加权硬件代价）**：令 $T_{\text{est}}$ 为最小循环次数（动态时默认 `32.0`）：
  $$C_{\text{in}} = T_{\text{est}} \cdot \big(2.0\,\text{SHFL}_{\text{in}} + 256.0\,\text{Bar}_{\text{in}} + 128.0\,(\text{BC}_{\text{in}} - 1) + 0.5\,\text{Sec}_{\text{in}} + \tfrac{\Delta\text{SMEM}_{\text{in}}}{4096}\big)$$
  $$C_{\text{out}} = 2.0\,\text{SHFL}_{\text{out}} + 256.0\,\text{Bar}_{\text{out}} + 0.5\,\text{Sec}_{\text{out}} + \tfrac{\Delta\text{SMEM}_{\text{out}}}{4096}$$
- **防倒挂微调项（保证单调 `ptxas` 剪枝成立）**：
  - `stage_tiebreak = 0.05 * min(4, num_stages)`：同占用率层内浅流水（`s=2`）严格排在深流水（`s=3, 4`）之前，确保一旦浅层触发 Spill/假异步，深层立刻被零编译斩杀；
  - `prep_tiebreak`：`consumer: 0.0`, `producer_unified: 0.5`, `producer_split: 0.6`（除非卸载使 SMEM 回落至 2-CTA 悬崖以下从而已在第 2 维胜出）；
  - `layout_tiebreak = 0.01 * min(4, in_trans_ops) - 0.002 * min(8, in_prep_ops)`：在同等资源与 Stage 下偏好消除循环内转置、偏好全权重预排而非半预排；其绝对幅度严格小于 `0.05`，**绝不破坏 `s=2 < s=3 < s=4` 的单调顺序**。

#### 4.4.2 跨 Tile / 双主桶分层短名单 `stratified_shortlist`（[`tuner.py#L198-L320`](../laypipe/core/tuner.py#L198-L320)）

纯解析 `Global Top-K` 在跨 Tile 盆地存在系统性排序偏差（小 Tile 原生字节数更小，容易霸占全部 Top-K 预算导致大 Tile 或 WS 盆地零采样）。LayPipe 采用三步结构化分层抽样：
1. **结构族分桶**：按 `(tile, layout_family_tag(layout), warp_specialize)` 分桶（`layout_family_tag` 区分 `native`、`wgmma_bilinear_dual+prepack`、`paired_contraction_k`、`gemm_transpose_dual`、`g2r`/`smem_br`/`rs_clean` 等不同对角盆地）；
2. **桶内深度多样性精选**：先按 distinct `(ws, prep_mode, num_stages, reg_profile)` 各取最佳（确保 `s=2`, `s=3`, `s=4` 各占一席），再按 distinct 完整同步签名补位，最后截顶 `per_bucket`（默认 3）；
3. **双主桶领衔 + 跨 Tile 交错 + 4 级轮转**：
   - 每个 Tile 内将「最优 `WS=False` 桶」与「最优 `WS=True` 桶」强制提至最前，随后跨 Tile 交错排列（解决多 Tile 场景下多个次优 1G 桶饿死 Hopper WS / 非对称 `Early_Release` 桶的问题），前 `primary_n = min(len(ordered_lp), max(4, 2 * len(tile_keys)))` 个桶构成主桶 `primary`；
   - 按 **4 级轮转** 填充短名单（长度 `max(budget * 3, 24)`）：
     - **Tier 1**：主桶前 2 档（`s=2` + `s=3`/非对称 WS）；
     - **Tier 2**：各 Tile `native` 安全兜底基线第 1 档（确保任何预算下都实测了原生基线地板）；
     - **Tier 3**：主桶第 3 档（`s=4` 深流水，紧跟 `s=2,3` 之后享受单调 `ptxas` 剪枝）；
     - **Tier 4**：尾部次优族第 1 档，再依次补齐其余名额。

#### 4.4.3 `ptxas`-First 单调硬件悬崖剪枝（[`tuner.py#L430-L472`](../laypipe/core/tuner.py#L430-L472)）

在执行昂贵的 GPU 计时（`bench_fn`）之前，直接审查编译器吐出的真实 `PtxasLedger`：
- **单调家族键**：`fam = (tile, layout_family_tag, num_warps, warp_specialize, prep_mode)`；
- **三类硬悬崖判定**（对 `native_equivalent` 仅拦截 SMEM OOM，不误杀安全基线）：
  1. `is_smem_oom`：`ledger.smem_bytes > arch.smem_cap_bytes`；
  2. `is_spill`：`ledger.spill_bytes > arch.max_tolerable_spill_bytes`（默认 `64 B`）；
  3. `is_fake_async`：开启了 `WS=True` 且 `num_stages >= 3` 且 PTX 非空，但真实指令计数 `async_cp_count == 0 and tma_cp_count == 0`（说明上游编译器静默降级为同步拷贝，深流水纯属浪费 SMEM）。
- **单调斩杀传递**：一旦某候选以深度 $s_{\text{bad}}$ 触发悬崖，立刻记录 `killed_min_stage[fam] = min(prev, s_bad)`；同一族内后续所有满足 `num_stages >= killed_min_stage[fam]` 的更深 Stage 候选**连编译都直接跳过**（0 编译耗时、0 GPU 耗时）。

#### 4.4.4 复用次数 $R$ 分段凸下包络调度 `build_piecewise_r_schedule`（[`tuner.py#L327-L378`](../laypipe/core/tuner.py#L327-L378)）

带有离线 `PrepackHBM` 的方案每次调用更快（$t_{\text{call}}$ 更小），但需付出一次性重排代价 $t_{\text{prep}} > 0$。当同一权重将被复用 $R$ 次时，摊销延迟为：
$$J_i(R) = t_{\text{call}, i} + \frac{t_{\text{prep}, i}}{R}$$
令对偶变量 $x = 1/R \in [0, +\infty)$，每个实测候选对应一条一次函数直线 $y_i(x) = t_{\text{call}, i} + t_{\text{prep}, i} \cdot x$。求所有 $R > 0$ 下的分段最优切换点等价于求这组直线的**精确下包络（Lower Envelope Convex Hull）**：

1. 将所有实测记录按 `(t_call_ms, t_prep_ms)` 升序排列（即按 $x=0$ 处截距从小到大排序）；
2. 维护单调栈 `hull = [(x_start, rec), ...]`（栈内截距递增、斜率 $t_{\text{prep}}$ 严格递减）：
   - 若新记录 `rec.t_prep_ms >= hull[-1].t_prep_ms`：截距更大且斜率也不更小，在全部 $R > 0$ 上被严格支配，直接丢弃；
   - 否则计算与栈顶的交点 $x_{\text{int}} = \dfrac{t_{\text{call},\text{new}} - t_{\text{call},\text{prev}}}{t_{\text{prep},\text{prev}} - t_{\text{prep},\text{new}}}$；若 $x_{\text{int}} \le x_{\text{prev}}$ 则弹出栈顶（旧直线被完全覆盖），循环直至 $x_{\text{int}} > x_{\text{prev}}$ 后压栈 `(x_int, rec)`；
3. 将 $x$ 区间 $[x_i, x_{i+1}]$ 映射回 $R$ 区间 $[1/x_{i+1},\; 1/x_i]$ 并按 $R_{\text{lo}}$ 升序返回。

> **真实涌现案例（A100 Triton W8A16 SwiGLU 3 段凸包）**：
> SwiGLU 含两块静态权重 $W_{\text{gate}}$、$W_{\text{up}}$。LayPipe 在一次调优中自动识别出 3 条非支配直线并生成 3 段精确切换表：
> - $R \in (0,\, 26.8)$：选 **0 权重预排**（零 $t_{\text{prep}}$，适合动态/单次调用）；
> - $R \in [26.8,\, 39.1)$：选 **1 权重预排**（折中 $t_{\text{prep}}$ 与 $t_{\text{call}}$）；
> - $R \in [39.1,\, +\infty)$：选 **双权重全预排**（稳态峰值 `173.4 TFLOP/s`）。

---

## 5. 双前端计算图提取细节（TileLang TIR & Triton TTIR）

两个前端虽然输入截然不同（命令式 Buffer 读写的 TVM TIR vs 函数式 SSA 的 Triton MLIR），但均把算法收敛到**同构的扁平 `Graph`**，使 `laypipe/core/` 无需任何前端判断即可给出等价甚至同构的最优解。

### 5.1 TileLang 前端图提取（[`laypipe/frontends/tilelang.py`](../laypipe/frontends/tilelang.py)）

1. **黄金挂钩点归一化 `normalize_tilelang_prim_func`**（[`frontends/tilelang.py#L31-L65`](../laypipe/frontends/tilelang.py#L31-L65)）：
   - 构造 `IRModule` 并绑定 `Target(sm_90a / sm_80)`，顺序运行 `MaterializeKernelLaunch -> AddWrapperForSingleBufStore -> LegalizeNegativeIndex -> InjectAssumes -> Simplify -> CanonicalizeLegacyReducer / LayoutReducer`；
   - **严格停止在 `WarpSpecialization`、`PipelinePlanning`、`InjectSoftwarePipeline` 与 `LayoutInference` 之前**，保证 LayPipe 看到干净的 Tile 级原语并接管全部布局与流水决策。
2. **Buffer 收集与 `tl.region` 步长解码**（[`frontends/tilelang.py#L105-L202`](../laypipe/frontends/tilelang.py#L105-L202)）：
   - 遍历 `func.buffer_map`（全局参数）、`SBlock.alloc_buffers` 与 `DeclBuffer` 收集全部 Buffer 元数据；
   - `_active_tile_and_strides` 解析 `tl.region(BufferLoad(buf, indices), mask, extents...)`，压缩长度为 1 的退化轴，计算精确 `active_shape`、`active_strides`、`base_bytes` 及 `build_hbm_bit_strides`。
3. **片上同构拷贝折叠与 WAR 覆盖追踪**（[`frontends/tilelang.py#L397-L420`](../laypipe/frontends/tilelang.py#L397-L420), [`#L533-L561`](../laypipe/frontends/tilelang.py#L533-L561)）：
   - 当片上 `T.copy(src, dst)` 满足 `src.dtype == dst.dtype` 且 `src.shape == dst.shape`（如 `W_f -> W_s` 的存储域中转外壳）时，不在 `Graph` 中插入冗余节点，而是直接将 `writer_of[dst] = writer_of[src]` 折叠透传；
   - 同时通过 `_note_buffer_read` / `_note_buffer_write` 追踪源 Buffer 是否在目的被读之前被覆写，记录 `folded_copies[i]["has_war_overwrite"]`：无 WAR 覆盖的外壳可在 Lowering 阶段安全删除，有 WAR 覆盖的备份（如 FlashAttention 中 `scores_max_prev = scores_max`）则被严格保留。
   - 跨精度片上拷贝（如 `fp32 -> fp16`）则提取为作用域无关的纯计算 `cast` 节点；`T.fill` 常量初始化仅标记 `const_initialized` 而不建冗余节点。
4. **Tile 原语与 `T.parallel` 折叠**（[`frontends/tilelang.py#L597-L840`](../laypipe/frontends/tilelang.py#L597-L840)）：
   - `tl.gemm` 提取为 `wgmma`/`mma` 节点，`trans_A`/`trans_B` 自动折叠为入边 `view_perm=(1, 0)` 与精确 `F2Matrix`；
   - `tl.reduce` 提取 `contraction_axes=(dim,)` 与 `free_axes`；
   - 嵌套 `ForKind.PARALLEL` 块经 `_emit_parallel_block` 折叠为 `elem` 节点：自动识别低维读源生成显式 `broadcast` 节点（匹配 `kept_axes`），自动识别下标换序（如 `B[j, i]`）折叠为 `view_perm`，并支持内联直接全局访存。
5. **时序循环 SSA `phi` 构建与收尾**（[`frontends/tilelang.py#L254-L351`](../laypipe/frontends/tilelang.py#L254-L351), [`#L862-L972`](../laypipe/frontends/tilelang.py#L862-L972)）：
   - 进入时序 `For` 循环前，`_scan_loop_carried_buffers` 预扫循环体，找出「循环前已定义 $\cap$ 完整覆写前被读取 $\cap$ 循环内被写」的片上缓冲，统一插入 `phi` 节点（记录 `const_init` 标志），循环体遍历完成后自动闭合 `is_loop_carried=True` 回边；
   - 最后调用 `attach_linked_meta` 关联量化 `scale`/`zero_point`/`bias`、调用 `compact_graph_ids` 紧致编号，并从 `tilelang_root` 的 `tl.launch_threads` 提取 CTA 实际 `num_warps`。

---

### 5.2 Triton 前端图提取（[`laypipe/frontends/triton.py`](../laypipe/frontends/triton.py)）

1. **纯算法 TTIR 获取**：
   - 静态签名路径 `make_ttir_text` 仅运行 `ASTSource.make_ir -> backend.make_ttir`（不编 `ttgir`/`llir`/`cubin`，毫秒级）；
   - 驱动层实时路径 `backends/triton/driver.py:extract_graph` 通过 `jit_fn.warmup(...)` 获取 `ck.asm["ttir"]`，同时自动提取真实 `torch.Tensor.stride()`（支持非 2 次幂 `can_tile_g2s_tma()`）并求值符号循环边界填入精确 `trip_count_est`。
2. **指针/索引算术隔离与多维地址回溯**（[`frontends/triton.py#L101-L407`](../laypipe/frontends/triton.py#L101-L407)）：
   - `_is_pointer_or_index_type` 过滤全部 `!tt.ptr`、`!tt.tensordesc` 及整数索引算术，确保计算图中**零地址计算节点污染**；
   - `_trace_ptr_and_strides` 反向穿透 `make_range`/`expand_dims`/`broadcast`/`trans`/`addi`/`muli`/`addptr`，恢复基指针参数名与每轴元素步长（动态步长标为 `-1` 防误别名为连续轴）；
   - `_trace_scalar_expr`、`_trace_1d_ptr_base_offset` 与 `_trace_2d_ptr_coords` 反向还原为干净的符号坐标表达式（如 `gl.program_id(0) * 64`、`(coord0, coord1, batch_off)`），供 Hopper TMA 描述符与 Ampere 2D 指针核直接发射代码。
3. **零拷贝视图链折叠与结构控制流建模**（[`frontends/triton.py#L825-L1290`](../laypipe/frontends/triton.py#L825-L1290)）：
   - 连续的 `tt.trans` 与 `tt.reshape` 通过 `_ViewAlias` 链式累乘 `matmul_f2` 折叠进边上的 `view_matrix` / `view_perm`（若乘积回归单位阵则直接消去）；
   - `tt.expand_dims` 暂存于 `pending_expand` 并与随后的 `tt.broadcast` 合并为单 `broadcast` 节点（精准记录 `expanded_axis` 与 `kept_axes`）；
   - 维护显式 `brace_stack` 区分 `scf.for` 与 `scf.if`，防止循环内嵌 `scf.if` 误弹出循环栈，并将 `scf.for` + `iter_args` + `scf.yield` 精确映射为 `LoopInfo` + `phi` + `is_loop_carried=True` 回边；
   - 标量/均匀 `arith.constant` 归入 `const_data_ssas`（零布局代价，不建图节点），非均匀查表常量保留为 `const_table`。
4. **纯逐元素 DAG 融合 `_fuse_pure_elem_chains`**（[`frontends/triton.py#L410-L535`](../laypipe/frontends/triton.py#L410-L535)）：
   - 将同循环、同形状、同精度的单汇点纯 `elem` 链（如 `tl.sigmoid` 展开成的 5 个 SSA 指令）折叠为单个 `elem` 节点，按拓扑序保存微操作表 `attrs["fused_ops"]`，既大幅精简冲突图规模，又为 Gluon 后端保留 100% 等价算术表达。

### 5.3 双前端同构收敛对照

| 语义要素 | TileLang 前端提取方式 | Triton 前端提取方式 | 统一 `Graph` 表示 |
| :--- | :--- | :--- | :--- |
| **全局访存** | `tl.copy(global <-> on-chip)` + `tl.region` | `tt.load` / `tt.descriptor_load` / `tt.store` + 指针回溯 | `Node(kind="load"/"store", hbm_boundary=...)` |
| **转置 / 视图** | `tl.gemm` 的 `trans_A/B`、`T.Parallel` 索引换序 | `tt.trans` / `tt.reshape` 视图链 `matmul_f2` | `Edge.view_matrix` + `Edge.view_perm` |
| **循环与状态** | `For` 预扫 `_scan_loop_carried_buffers` | `scf.for` + `iter_args` + `scf.yield` | `LoopInfo` + `Node("phi")` + `Edge(is_loop_carried=True)` |
| **归约与广播** | `tl.reduce`、`T.Parallel` 维度差隐式广播 | 多行 `tt.reduce`、`tt.expand_dims + tt.broadcast` | `Node("reduce")`、`Node("broadcast", free_axes=kept)` |
| **壳拷贝 / 逐元素** | 同构片上拷贝折叠（WAR 追踪）+ `T.Parallel` 折叠 | 天然 SSA 无壳拷贝 + `_fuse_pure_elem_chains` | 无冗余拷贝的纯数据流图 |

---

## 6. 双后端零侵入支持与确定性 Lowering（TileLang & Triton/Gluon）

### 6.1 TileLang 后端支持（`TILELANG_DIRTY = 0`）

TileLang 后端通过 **TIR 源码级重写 + Route B1 `layout_map` 严格锁死 + `tl_pipeline_stage`/`T.WSSchedule` 注解** 完整接管上游编译器决策，无需改动任何 TileLang C++ 代码。

#### 6.1.1 7 步确定性 Layout Lowering（[`backends/tilelang/lower.py`](../laypipe/backends/tilelang/lower.py)）

`lower_tilelang_layout_plan` 按固定顺序对 `PrimFunc` 执行 7 步重写：
1. **代数图重写**：
   - `_lower_wgmma_bilinear_dual`（Hopper Marlin W8A16/W4A16）：翻转 `Wq` 全局 `buffer_map` 形状并注册 `make_f2_2d_repacker`（由 `derive_intra_tile_pack_matrix` 推导最小条带 `P_strip`），删除 `W_s` 壳拷贝，将 `Wq_s -> Wq_f` 拆分为 `f2_perm_2d_to_tir_expr`（合并连续位段为紧凑 FloorDiv/FloorMod 以激活 128-bit `ld.shared.v4`）+ 寄存器内反量化，翻转 `tl.gemm(W_f, X_s, CT_f, False, not tA, N, M, K, FullRow)`，将 $C^\top$ 一次性上浮至 Epilogue 写出；
   - `_lower_gemm_transpose_dual`：翻转 GEMM1 为 $B^\top A^\top$，将中间 `S_s` 从 `shared.dyn` 提升为 `local.fragment`（零 SMEM 桥），同步翻转 GEMM2 的 `trans_A` 并设 `FullRow(1)`；
   - `_lower_paired_contraction_k`：将 `S_s` 提升至 `local.fragment`，用 `f2_perm_to_tir_expr` 在 `T.Parallel` 中发射精确 16-token $K$ 轴位重排，同时为兄弟 `rhs` 张量注册 `make_f2_axis_repacker`（Ampere 上自动为双 GEMM 置 `FullRow(1)`）。
2. **通用 `node_pis` 兜底（`_lower_node_pis`）**：对尚未由上述专项处理的 2D `elem`/`cast` 节点应用 `f2_perm_2d_to_tir_expr`，并在需要时自动向 Mech 3 桥发射逆置换或抵消下游 `tl.gemm` 转置。
3. **Ampere/CDNA SR 反量化 128-bit 离线预排（`_lower_ampere_sr_dequant_prepack`）**：
   - 针对 `arch.mma_isa != "wgmma"`，无需 Epilogue 转置即可在 `mma.sync` 的 `B` 槽直喂寄存器 Fragment：调用 `derive_intra_tile_pack_matrix(..., role="mma_b")` 生成 128-bit 条带重排，设置 `policy = FullCol(2)`（最小权重复制），拆分 `Wq_f[i, j] = Wq_s[P_tile_inv(...)]` 消除全部标量 `ld.shared.u8` 与 `W_s` SMEM。
4. **2D Warp 策略与独立 `PrepackHBM`**：`_apply_warp_policies` 将 `layout_plan.warp_policies` 写回 `tl.gemm`；`_lower_standalone_prepacks` 处理独立 2D 转置或通用 2D/1D GF(2) 离线重排（仅在能同步改写消费端逆索引时注册重排器，绝不产生错位）。
5. **外壳拷贝消除、作用域切换与拷贝拆分**：
   - `_lower_shell_copies_and_scopes` 删除无 WAR 覆盖且目标为 `reg` 的壳拷贝、切换直接 Load 的 `shared.dyn <-> local.fragment`（保护 WGMMA RHS 不降级）、并为 `mech3_smem_new_buf` 自动插建临时 `*_lp_smem` 桥；
   - `_lower_smem_to_frag_copy_split` 将读取多个 2D SMEM 的 `T.Parallel`（如 Gated GEMM `A_f = X_s * G_s`）拆分为显式 `T.copy(S, F)` + 纯寄存器 `T.Parallel`，触发宽向量 `ldmatrix`/`ld.shared.v4`；
   - `_lower_store_shell_elimination` 在 Store 选 `reg` 时融合消除 Epilogue `C_s` 壳。
6. **Route B1 严格 `layout_map` 锁死（`_inject_b1_layout_map`）**：
   - **SMEM 锁死（`f2_smem_to_tl_layout`）**：对规范 TMA/WGMMA Swizzle 发射与上游 `DetectSwizzleMode()` 严格 `StructuralEqual` 的 `make_{full,half,quarter}_bank_swizzled_layout`（对 128-bit 预排 SMEM 锁定 `make_linear_layout`）；对非规范 GF(2) `smem_map` 发射通用 `T.Layout(shape, forward_fn)`；
   - **Fragment 锁死**：
     - **Hopper（`lock_fragments=True` 且 `threads <= 128`）**：经 `f2_reg_to_tl_fragment` 对 GF(2) 矩阵求精确逆（含 `replicate` 广播因子与 PTX `m16n8` 寄存器排序），将所有片上 Fragment 锁死进 `tilelang_root.annotations["layout_map"]`；
     - **Ampere（`mma.sync`，支持 128t/256t）**：经 `_build_ampere_mma_fragment` 按精确 `(m_warp, n_warp)` 2D 分块锁死 `mma_a`/`mma_b`/`mma_c` 及其别名 Fragment（并预留 `_build_amd_mfma_fragment` 扩展钩子）。
   - 由此将上游 TileLang 的 `LayoutInference` 从启发式求解器降级为**严格校验器与循环适配器**。
7. **保留用户显式重排回调**并返回 `(prim_func, repack_fns)`。

#### 6.1.2 细粒度 Pipeline Lowering 与编译驱动（[`pipeline_lower.py`](../laypipe/backends/tilelang/pipeline_lower.py) & [`driver.py`](../laypipe/backends/tilelang/driver.py)）

- **1-Group Lowering（`_lower_1group_pipeline`）**：用 `_analyze_tir_stmt` 分析每条 TIR 语句的精确读写集（RAW/WAR/WAW/opaque），经 Kahn 列表调度按 `g2s(按消费者 first_use) > gemm > parallel/reduce` 重排语句顺序并写入 `tl_pipeline_stage` 与 `tl_pipeline_order`。在 Ampere（`arch_no_ws`）上 `s >= 3` 时委托 `_rewrite_num_stages` 启用上游多级 `cp.async` 深度预取，`s == 2` 时保持紧凑 1G 防溢出。
- **Hopper WS Lowering（`_lower_ws_schedule`）**：
  - 给循环体与 ROOT 语句打上唯一 `T.WSID` 标记，按 Consumer `issue_prio` 重排计算语句，依据调度后的精确 `first_use`/`last_use` 位置插入 `T.WSSync.consumer_wait` 与 `consumer_release`（支持 `Early_Release`）；
  - 按 `prep_mode` 组装对应的 `T.WSRole`（`consumer`: 2-Role 1w+Cons；`producer_unified`: 2-Role 4w+Cons 两阶段异步优先；`producer_split`: 3-Role `Load(0..1) + Prep(2..4) + Cons`）、`T.WSPipeline`（每缓冲独立深度）与 `T.WSScope`，挂入 `tilelang_root.annotations["tl.ws_schedule"]` 交由上游 C++ `MaterializeWSSchedule()` 自动物化。
- **驱动与遥测（`backends/tilelang/driver.py`）**：
  - `lower_and_compile` 维护内存编译缓存 `_IR_COMPILE_CACHE`，按 `arch` 正确配置 `tl.disable_warp_specialized`；
  - `_extract_tilelang_ledger` 直接从 TVM `device_mod` 读取精确 `dyn_shared_memory_buf` 与 `thread_extent`，在 `extract_ptx=True` 时导出 `_get_ptx()` 调用 `ptxas -v` 解析精确寄存器与 Spill（ROCm 路径分派至 `_extract_tilelang_hip_ledger`）；
  - `TileLangOptimizedKernel` 提供与 Triton 端完全对称的 `.extract_graph()` / `.lower_and_compile()` / `.tune()` / `__call__()`，缓存 `param_names` 避免热调用路径重建 `PrimFunc`。

---

### 6.2 Triton/Gluon 后端支持（`TRITON_DIRTY = 0`，100% 绕过 `make_ttgir`）

#### 6.2.1 零 C++ 修改如何 100% 接管 Triton 布局与流水线？

原生 Triton 编译链路为 `TTIR -> make_ttgir（内建启发式 Layout + 软件流水 Pass）-> make_llir -> make_ptx -> make_cubin`。若停留在 `@triton.jit` 层，无法阻止 `make_ttgir` 覆盖 LayPipe 的布局与流水线方案。

LayPipe 巧妙地直接对接 Triton 3.7+ 官方提供的 **Gluon 方言通道**：
$$\text{用户 } \texttt{@triton.jit} \xrightarrow{\text{TTIR}} \text{LayPipe Core }(\Phi^*, P^*) \xrightarrow{\text{确定性代码生成}} \texttt{@gluon.jit} \xrightarrow{\texttt{gluon\_to\_ttgir}} \text{TTGIR} \xrightarrow{\text{原版 LLVM/PTX/ptxas}} \text{CUBIN}$$
由于 `gluon_to_ttgir` 直接将显式声明的 `NVMMADistributedLayout`、`DotOperandLayout`、`NVMMASharedLayout` / `SwizzledSharedLayout` / `SharedLinearLayout`、`mbarrier` 与 `gl.warp_specialize` 翻译为定型 TTGIR，**原生 `make_ttgir` 的布局推断与软件流水线 Pass 被 100% 绕过**，同时两端共用完全相同的底层 LLVM/PTX/`ptxas` 后端，保证了零侵入与绝对公平对比。

#### 6.2.2 四层模块化架构

1. **Layer 1：代数打包与零 SHFL 轴重排（[`backends/triton/repack.py`](../laypipe/backends/triton/repack.py)）**
   - `build_f2_shared_linear_bases`：将任意 `derive_intra_tile_pack_matrix` 得到的 `P_tile` 直接转成 `gl.SharedLinearLayout(offset_bases=..., alignment=16)`，配合 `_reinterpret(...)` 在 Gluon 中实现 **0 标量指令的 128-bit `ld.shared.v4` 预排加载**；
   - `build_f2_axis_perm_gluon_expr`：将 `paired_contraction_k` 的 1D $\mathbb{F}_2$ 位重排合并连续位段，编译为**零 SHFL、零 PRMT** 的寄存器重命名表达式 `gl.reshape(gl.permute(gl.reshape(val, ...), ...), (H, W))`。

2. **Layer 2：图分析与共享计算体生成（[`backends/triton/lower.py`](../laypipe/backends/triton/lower.py)）**
   - `_analyze_lowering` 通过 5 个清晰阶段构造 `_LowerContext`：
     1. `_propagate_transposed_orientation`：从 `dual_wgmmas`（及 Ampere 上转置寄存器 RHS 链）向前后传播 `(1, 0)` 转置标记；
     2. `_analyze_wgmmas`：区分 Hopper WGMMA（`version=[3, 0]`、`a_is_smem` RS/SS 判定与无竞争 `can_be_async` 分类——如 FlashAttention 同步 QK、异步 PV）与 Ampere `mma_v2`（`version=[2, 0]`、`warps_per_cta=[mw, nw]` 精确匹配 `layout_plan.warp_policies`）；
     3. `_assign_reg_layouts_and_phis`：向前后推导每个算子与 `phi` 的 Gluon 寄存器布局（含 `reduce -> SliceLayout`、`dot_a`/`dot_b` 反向穿透前导反量化链）；
     4. `_analyze_prep_and_bridges`：识别 Producer Data-Prep 卸载子图（`prep_ops` / `prep_out_edges`）与 Mech 3 / R2S SMEM 桥（`_ScratchBridge`，支持 `paired_k` 免费融入）；
     5. `_analyze_loads_and_stores`：对每个 2D Load 决策物理形状、`hbm_transpose`、`derive_intra_tile_pack_matrix`、`SharedLinearLayout` vs `NVMMASharedLayout`/`SwizzledSharedLayout`、独立缓冲深度 `depth`、`early_release` 标志与对应 `repack_fns`，同时将 1D Prologue 标量向量（scale/bias）精准绑定至 `SliceLayout`。
   - `_emit_inloop_compute_body`、`_emit_prologue_1d/2d`、`_emit_epilogue` 为所有流水线模式共享：循环内计算体严格遵循 `PipelinePlan.orders` 做依赖安全 Kahn 调度，在最后一次寄存器使用处精准触发 `arrive_after_reg_load`（`Early_Release`），并在 Epilogue 自动将转置累加器 `gl.permute(..., (1, 0))` 一次性吸收进 TMA / 指针 Store。

3. **Layer 3：四套确定性流水线调度发射器（[`backends/triton/pipeline_lower.py`](../laypipe/backends/triton/pipeline_lower.py)）**

| 发射器 | 适用场景 | 关键同步与硬件优化细节 |
| :--- | :--- | :--- |
| **`emit_1group_kernel`** | Hopper 1-Group (`WS=False`) | 零除法环形计数器 `(slot, phase)`（用 `if s == S: s = 0; ph ^= 1` 消除整数取模）；当 `S >= 3` 且异步 WGMMA 与早/晚释放 Load 共存时自动启用 **1G 非对称 `Early_Release`**（双屏障 `_bars_e`/`_bars_s`，早释放缓冲降深 `S-1`）。 |
| **`emit_ws_consumer_kernel`** | Hopper 2-Role WS (`prep_mode="consumer"`) | 发射 `_prod` 与 `_cons` 并由 `gl.warp_specialize` 组装；对延迟异步 WGMMA 维护 `_ps` 前驱槽位在下一迭代释放；对非 `early_release` 槽位（含 Mech 3 SMEM 桥）安全补全 `mbarrier.arrive(_empty)` 杜绝死锁；`_resolve_ws_worker_nregs` 在 65536 寄存器上限内适配 `reg_profile`。 |
| **`emit_ws_prep_offload_kernel`** | Hopper 2/3-Role WS Prep 卸载 | • `producer_unified`：4-warp `_prod` 先发直连 TMA，再以 `V=1` 原始 Load 完成准备提交 `_po_smem`；<br>• `producer_split`：3-Role `_load` + `_prep` + `_cons`（`worker_num_warps=[4, 4]`），三级独立环形 `mbarrier` 解耦零阻塞。 |
| **`emit_ampere_1group_kernel`** | Ampere SM80 (`supports_tma=False`) | 零 TMA / 零 Hopper 指令；采用 `ampere.async_copy` + `ampere.mma_v2` + `SwizzledSharedLayout` + `SharedLinearLayout`；运行时传入步长/维度标量 `_lp_s0/_lp_s1/_lp_d0/_lp_d1` 实现无竞争单屏障 `S`-stage 软流水线（循环尾仅 `wait_group(S-2)` + 单 `gl.barrier()`）。 |

4. **Layer 4：驱动、自动描述符缩放与对称调优（[`backends/triton/driver.py`](../laypipe/backends/triton/driver.py)）**
   - 内容寻址模块缓存 `_load_gluon_function`（按源码 SHA-256 原子落盘并导入）；
   - `_make_gluon_launcher` 同时提供标准调用入口与零开销 `prepare_launch`（在计时循环外一次性建好 `GlTensorDesc` 包装器）；
   - `lower_and_compile` 双路分派：`native_equivalent` 走原版 `@triton.jit` 编译，LayPipe 方案走 `@gluon.jit` 编译，两端统一通过 `parse_triton_compiled_kernel` 提取真实 `PtxasLedger`；
   - `tune_triton_kernel` 自动探测 TTIR 坐标表达式将 `TensorDescriptor` 各轴映射到 Tile `constexpr` 参数（支持任意用户命名）、按最大 WGMMA Tile 自动推导 8-warp Consumer、复用同一套 `ptxas_guided_tune`；`TritonOptimizedKernel` 继承 `TritonGraphHandle` 保持 100% 向后兼容。

---

## 7. 共享运行时基础设施与跨架构扩展机制

### 7.1 通用 GF(2) 离线权重重排器（[`laypipe/runtime/repack.py`](../laypipe/runtime/repack.py)）

TileLang 与 Triton/Gluon 两个后端共享同一套零硬编码 PyTorch 重排引擎：
- `make_f2_2d_repacker(P_rows, c_off, tile_shape, pre_transpose, elem_bits, pack_subbyte)`：预计算 $\mathbb{F}_2$ 查找表 `_build_f2_lut`（按设备缓存），将任意 `(..., N, K)` 张量按最小原子条带 `(H, W)` 切分重排并还原；当 `pack_subbyte=True`（INT4/UINT4/FP4/INT2）且输入为已位打包 `uint8` 时，自动调用 `unpack_subbyte_tensor` 解包 $\to$ 可选转置 + GF(2) 重排 $\to$ `_pack_subbyte_last_dim` 重新紧致打包回 `uint8`。
- `make_f2_axis_repacker`：沿任意轴按块大小 $2^k$ 执行 1D GF(2) 置换（用于 FP8/INT8 `paired_contraction_k`）。
- `make_transpose_repacker`：独立 2D 转置 `(..., A, B) -> (..., B, A)`。

### 7.2 版本锁权重缓存与内核缓存（[`laypipe/runtime/cache.py`](../laypipe/runtime/cache.py)）

- **`StaticWeightCache`** 通过 `tensor_version_key(tensor)` 锁定 5 元组：
  $$\text{key} = (\text{param\_name},\; \text{plan\_tag},\; (\texttt{data\_ptr},\; \texttt{\_version},\; \texttt{shape},\; \texttt{stride},\; \texttt{dtype}))$$
  PyTorch 张量发生任何原地修改都会自增 `_version`，发生内存重分配则会改变 `data_ptr`，从机制上根除静态权重离线重排后的脏缓存隐患。
- **`RuntimeKernelCache`** 以 `make_dispatch_key(kernel_id, arch_name, reuse_R, arg_specs)` 的 SHA-256 哈希索引已编译最优核，并支持可选磁盘 JSON 清单落盘。

### 7.3 跨架构硬件遥测解析（[`laypipe/runtime/ptxas.py`](../laypipe/runtime/ptxas.py)）

- **NVIDIA 路径（`parse_ptx_and_log`）**：从 PTX 汇编与 `ptxas -v` 日志中解析寄存器数、Spill 读写总字节数、SMEM 字节数，统计 `cp.async`、`cp.async.bulk.tensor`、`wgmma.mma_async`、`shfl.sync` 指令数，并按 256-reg/warp（8 regs/thread）对齐粒度计算 `cta_per_sm`。
- **AMD CDNA 扩展路径（`parse_amdgcn_and_log`）**：直接解析 AMDGCN ISA 与 AMDHSA YAML 元数据（将 `vgpr_count + agpr_count` 汇总至统一 512-VGPR 池、提取 `.private_segment_fixed_size` 与 `.group_segment_fixed_size`、统计 `v_mfma_*` / `buffer_load_* lds` / `ds_bpermute`），按 4 SIMD/CU、wave64 与 8-VGPR 块粒度计算 `wg_per_cu`。
- 配合 `core/ir.py` 中已就绪的 `MI250_SPEC` / `MI300_SPEC`、`AMD_MFMA_16X16` 与 `backends/tilelang/lower.py` 中的 `_build_amd_mfma_fragment` 钩子，向 AMD ROCm 平台扩展时核心层 `laypipe/core/` 无需任何算法修改。
