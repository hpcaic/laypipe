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

### 2.1 正交数据结构（[`laypipe/core/ir.py`](../laypipe/core/ir.py)）

LayPipe 采用**内外双层解耦表示**：片上逻辑-物理几何映射完全落在 $\mathbb{F}_2$ 向量空间，而片外 HBM 整数步长与边界约束严格挂接在 `Load`/`Store` 边界节点上。

1. **位掩码 $\mathbb{F}_2$ 矩阵 `F2Matrix`**（[`ir.py#L14-L98`](../laypipe/core/ir.py#L14-L98)）
   - 以不可变整数元组 `rows: tuple[int, ...]` 存储行位掩码，行 `r` 的第 `c` 位为 1 当且仅当 $M_{r,c} = 1$；矩阵乘法 `matmul_f2` 使用按位异或（XOR）与 LSB 提取实现。
   - **小端轴位约定（Little-Endian per Axis）**：对 C-连续形状 $(d_0, d_1, \dots, d_{r-1})$，最内层轴 $r-1$ 占据最低逻辑位 `0..log2(d_{r-1})-1`，最外层轴占据高位。`axis_perm_view_matrix(in_shape, perm)` 据此构造精确的零拷贝转置视图矩阵。

2. **纯几何扩展线性布局 `Layout`**（[`ir.py#L315-L322`](../laypipe/core/ir.py#L315-L322)）
   $$L(h) = M h \oplus b, \quad h \in V_{\text{slot}} \oplus V_{\text{reg}} \oplus V_{\text{lane}} \oplus V_{\text{warp}}$$
   - `dims = (n_slot, n_reg, n_lane, n_warp)`：
     - $V_{\text{slot}}$：亚 32-bit 寄存器内槽位（FP32 为 0 位、FP16/BF16 为 1 位、FP8/INT8 为 2 位、FP4/INT4 为 3 位）；
     - $V_{\text{reg}}$：线程内 32-bit 寄存器索引；两者合称线程内空间 $F_0 = V_{\text{slot}} \oplus V_{\text{reg}}$；
     - $V_{\text{lane}}$：Warp/Wavefront 内线程号（NVIDIA 5 位 = 32 线程，AMD CDNA 6 位 = 64 线程）；$F_1 = F_0 \oplus V_{\text{lane}}$；
     - $V_{\text{warp}}$：CTA 内 Warp/Wavefront 编号。
   - **剥离存储域标签 `d`**：`Layout` 只描述纯几何映射；物理存储域（`reg` / `shared`）与 Swizzle 完全独立保存在 `CarrierContract` 中。
   - **非 2 次幂奇数因子 `repeat`**：通过 `factor_shape_pow2(shape)` 将任意正整数维度分解为 `2^k * odd_rep`，`M` 仅作用在 $2^k$ 原子空间上，奇数重复因子记录于 `repeat`。

3. **片外整数边界 `HbmBoundary` 与两级折叠守卫**（[`ir.py#L325-L416`](../laypipe/core/ir.py#L325-L416)）
   - 字段包含 `tensor_name`, `dtype`, `elem_bits`, `base_bytes`, `bit_strides`, `valid_shape`, `mutability`（`"static_weight" | "dynamic" | "output_abi"`）, `has_mask`。
   - **Guard 1（`can_fold_to_f2()`）**：要求 `base_bytes == 0`、正维度 `valid_shape`，且去掉 sub-byte（`elem_bits < 8`）字节内 0-stride 槽位后，所有逻辑位字节步长均为互异的 2 次幂。
   - **Guard 1b（`can_tile_g2s_tma()`）**：`can_fold_to_f2()` 的严格超集，专门放行真实 LLM 中**全局维度非 2 次幂但 Tile 维度为 2 次幂**的场景（如 Llama3-70B 的 `N = 14336 = 112 × 128`）以及 W4/W2 亚字节权重。合法充要条件：
     1. `base_bytes == 0` 且片上 `valid_shape` 各维均为正 2 次幂（片上 Tile 构成精确 $\mathbb{F}_2^m$）；
     2. 每个 Tile 轴内部位步长按 2 倍线性递增（允许亚字节类型在连续轴首部携带 $\log_2(8/\text{elem\_bits})$ 个 0-byte 槽位）；
     3. 按物理步长升序排列后，最内轴位步长为 2 次幂，所有外层轴字节步长满足 16-byte TMA 对齐且为内层 Tile 字节跨度的整数倍（零越界、零重叠）。

4. **数据驱动跨架构抽象 `MmaAtomSpec` 与 `ArchSpec`**（[`ir.py#L105-L312`](../laypipe/core/ir.py#L105-L312)）

| 参数项 | `H100_SPEC` (`sm_90a`) | `A100_SPEC` (`sm_80`) | `MI250_SPEC` (`gfx90a`) | `MI300_SPEC` (`gfx942`) |
| :--- | :---: | :---: | :---: | :---: |
| `mma_isa` / `mma_atom` | `wgmma` / `M64N8` | `mma.sync` / `M16N8` | `mfma` / `CDNA2_16X16` | `mfma` / `16X16` |
| `wgmma/mma` 允许存储域 | `lhs:{reg,shared}`, `rhs:{shared}`, `acc:{reg}` | `lhs/rhs/acc:{reg}` | `lhs/rhs/acc:{reg}` | `lhs/rhs/acc:{reg}` |
| `supports_tma` / `supports_ws` | `True` / `True` | `False` / `False` | `False` / `False` | `False` / `False` |
| `supports_ldmatrix` / `ldsm_trans_bits` | `True` / `{16}` | `True` / `{16}` | `False` / `∅` | `False` / `∅` |
| `wgmma_mn_major_bits` | `{16}`（硬件禁 FP8 MN-major） | — | `∅` | `∅` |
| `supports_2d_warp_grid` / `lane_bits` | `False` / `5` (32t) | `True` / `5` (32t) | `True` / `6` (64t) | `True` / `6` (64t) |
| `smem_cap_bytes` / `2cta_cliff` | `227 KiB` / `116,224 B` | `163 KiB` / `83,456 B` | `64 KiB` / `32 KiB` | `64 KiB` / `32 KiB` |

5. **核心中间计划对象**（[`ir.py#L438-L814`](../laypipe/core/ir.py#L438-L814)）
   - `CarrierContract`：单边物理存储契约（`scope`, `loop_id`, `loop_depth`, `phase`, `smem_map`, `swizzle`, `tile_bytes`, `extra_smem_bytes`, `can_async_copy`, `last_use_op`, `early_release`, `gmem_sectors_32b`, `shfl_words`, `bar_ops`, `bank_conflict_way`, `prep_action`, `call_action`）。
   - `LayoutPlan`：整图布局候选 $\Phi$（包含全边 `contracts`、`mutated_layouts`、`node_pis`、`repacks`、`rewrites`、`warp_policies` 与 `native_equivalent` 标志）。
   - `PipelinePlan`：条件流水线方案 $P(\Phi)$（包含节点分组 `groups`、`stages`、`orders`、每边缓冲深度 `versions`、同步边 `sync_edges`、`num_stages`、`num_warps`、`warp_specialize`、`prep_mode`）。
   - `JointPlan`：联合候选 `(tile, layout, pipeline, reg_profile, tag)`。

---

### 2.2 四大 $\mathbb{F}_2$ 代数原语与通用片内打包推导（[`laypipe/core/f2_core.py`](../laypipe/core/f2_core.py)）

所有布局重排、传播、向量加载滤链与 Swizzle 均由以下 4+1 个纯代数闭式算法完成：

1. **原语 1：硬件成本分级的右逆求解 `solve_right_T(L_s, L_d)`**（[`f2_core.py#L294-L398`](../laypipe/core/f2_core.py#L294-L398)）
   - **求解目标**：寻找硬件索引变换 $h_{\text{src}} = T h_{\text{dst}} \oplus t$，使得 $L_s(T(h)) = L_d(h)$（即片上数据搬运）。
   - **核心技巧**：当源布局 $L_s$ 带有广播副本（$\ker(M_s) \neq \{0\}$）时，右逆不唯一。算法严格按硬件代价升序遍历列空间：
     $$V_{\text{reg}}\text{（0 指令重命名）} \to V_{\text{slot}}\text{（prmt/shift）} \to V_{\text{lane}}\text{（SHFL）} \to V_{\text{warp}}\text{（SMEM）}$$
     贪心提取 $M_s$ 的极小列基构建右逆 $J^*$，闭式给出：
     $$T = I \oplus J^*(M_d \oplus M_s), \quad t = J^*(b_d \oplus b_s)$$
     在充要条件 $\mathrm{im}(M_d) \subseteq \mathrm{im}(M_s) \land (b_d \oplus b_s) \in \mathrm{im}(M_s)$ 下，单次闭式解在每一级硬件层次上同时达到最小通信秩。
   - **分级判定与蝶形轮数**：`classify_right_T` 将 $(T, t)$ 分为 `identity`、`zero_reg_rename`（仅 $V_{\text{reg}}$ 行依赖 $V_{\text{reg}}$）、`intra_thread_select`、`intra_thread_slot`、`intra_warp_shfl`、`cross_warp_smem`；`extract_bfly_shfl_rounds` 以 $\mathrm{rank}(T[\text{lane} \leftarrow F_0])$ 给出精确最小 `shfl.sync.bfly` 轮数与掩码（若存在未参与 $F_0\to\text{lane}$ 的纯 lane 置换再补 1 轮）。

2. **原语 2：可逆仿射左传播 `solve_left_pi(L_s, L_d)`**（[`f2_core.py#L405-L421`](../laypipe/core/f2_core.py#L405-L421)）
   - **求解目标**：寻找可逆仿射映射 $\pi(y) = Py \oplus c$（$P \in \mathrm{GL}(n, \mathbb{F}_2)$）满足 $\pi(L_d(h)) = L_s(h)$。
   - **充要条件**：`L_s.repeat == L_d.repeat` 且规范化核空间基完全相等 `kernel_basis_f2(L_s.M) == kernel_basis_f2(L_d.M)`。
   - **构造**：取 $M_d$ 的主元列 `pivots`，通过 `extend_to_invertible_f2` 将 $M_d[:, \text{pivots}] \mapsto M_s[:, \text{pivots}]$ 扩充为满秩可逆阵 $P$，令 $c = b_s \oplus P b_d$，并严格校验 $P M_d = M_s$（防止传播方向反转 bug）。

3. **原语 3：Law 2 滤链分解 `factorize_filtration(...)`**（[`f2_core.py#L469-L561`](../laypipe/core/f2_core.py#L469-L561)）
   - **用途**：统一求解 HBM$\leftrightarrow$Reg（`LDG/STG.128 + min SHFL`）与 SMEM$\leftrightarrow$Reg（`LDS.128 + min SHFL`）的 128-bit 合并访存分解。
   - **充要条件**：连续向量位集合 $V_{\text{vec}} \subseteq \mathrm{span}(M_{\text{reg}}[:, F_1])$ 且 $|V_{\text{vec}}| \le \dim(F_0)$。
   - **最小基替换算法**：
     1. 强制将 `vec_logic_bits` 放入中间布局 $L_{\text{mid}}$ 的 $F_0$，并用原 $F_0$ 线性无关列补齐，记录被挤出的原 $F_0$ 列 `evicted_f0`；
     2. 保留所有与新 $F_0$ 线性无关的原 `lane` 列在其**原 lane 下标不动**，仅把 `evicted_f0` 精准填入腾出的空闲 lane 槽位，避免引入虚假的 lane-to-lane 移位；
     3. 用 `solve_right_T` 验证不发生 `cross_warp_smem` 且 SHFL 轮数 $\le \text{max\_rounds}$，若提供 `smem_addr_mat` 则调用 `eval_bank_conflict_way`（支持 32-lane NVIDIA 与 64-lane AMD CDNA 128-bit 子波前多相访存、正确忽略同字广播）精确计算冲突路数。

4. **原语 4：Law 1 多读口联合 XOR Swizzle 合成 `synthesize_swizzle(...)`**（[`f2_core.py#L568-L629`](../laypipe/core/f2_core.py#L568-L629)）
   - 构造 CuTe/Hopper 异或矩阵 `Swizzle<B, M, S>`：对 $k \in [0, B)$ 执行 $\text{bit}(M+k) \mathrel{\oplus}= \text{bit}(M+S+k)$。
   - `legal_swizzles_for_dtype` 根据 `tma_restricted` 枚举合法 $(B, M, S)$（TMA 限制下仅允许 16B 原子 $M_{\text{atom}} = \log_2(128/\text{elem\_bits})$ 且 $B \in \{0,1,2,3\}$；非 TMA 额外开放 4B 词原子 $M_{\text{word}}$）。
   - 遍历候选使所有共享读口的总 Bank Conflict 之和最小，一旦总路数等于读口数（全部 1-way 无冲突）立即提前终止。

5. **通用任意位宽片内合并打包矩阵推导 `derive_intra_tile_pack_matrix(...)`**（[`f2_core.py#L636-L908`](../laypipe/core/f2_core.py#L636-L908)）
   - 面向任意低精度权重量化位宽（W2、W4/INT4/FP4、W8/INT8/FP8 等）及任意满秩 2D 目标寄存器布局（NVIDIA `wgmma_a`/`mma_b`/`mma_b_k_major`、AMD `mfma`）。
   - 依据 `mma_f0_sort_key` 对线程内原子条带 $F_0$ 向量排序，将每线程所需的 $k$ 个连续比特（优先 256-bit 或 128-bit，紧凑 Tile 回退至 $\ge 32$-bit）紧致放置在打包内维低位 `0..k-1`，紧接 `lane` 比特构成最小可平铺原子条带 `strip_shape`，并保持高位条带索引为恒等映射，输出 `IntraTilePackSpec(tile_shape, strip_shape, P_tile, P_tile_inv, P_strip, n_f0_strip_bits, src_elem_bits)`。
   - 配套 `f2_matrix_to_shared_linear_bases(P_tile, tile_shape)` 可直接转换为 Triton/Gluon `SharedLinearLayout(offset_bases=...)`。

---

## 3. 布局核心求解：冲突推断、传播吸收、多冲突联立与静态验证

### 3.1 Stage 1：集合透传双表推断与二维正交冲突检测（[`laypipe/core/infer.py`](../laypipe/core/infer.py)）

`infer_conflicts(graph, arch)` 以 $O(|V| + |E|)$ 复杂度执行三遍扫描：

```mermaid
flowchart LR
    P1["Pass 1: 前向集合透传<br/>Load 128b 软种子 / MMA acc 硬种子<br/>+ 循环回边尾检 -> fwd 表 & join_stops"]
    P2["Pass 2: 反向集合透传<br/>MMA/WGMMA/Store 硬锚点<br/>+ 循环回边尾检 -> bwd 表 & fork_stops"]
    P3["Pass 3: 二维正交冲突提取<br/>bwd_bwd (Fork) / fwd_fwd (Join) / fwd_bwd (链去重)<br/>正交判定 GEOM 失配 ∨ SCOPE 空交"]
    P1 --> P2 --> P3
```

- **Pass 1（前向扫描 + 循环体尾检）**（[`infer.py#L801-L845`](../laypipe/core/infer.py#L801-L845)）：
  - `load` 节点按 `_contiguous_axis_from_node`（从 `elem_strides` 或 `bit_strides` 识别物理连续轴）播种 128-bit 合并软布局 `make_128b_coalesced_layout`；
  - `wgmma`/`mma` 节点按 `arch.mma_atom` 播种硬件累加器 `acc` 布局 `_mma_rowcol_layout`；
  - `reduce` 节点调用 `project_rows_layout` 投影到 `free_axes` 并**压缩已归约的零 $F_0$ 列**（确保 `reduce(acc_s)` 与 `proj(acc_o)` 在 1D 寄存器布局上位级一致）；
  - `broadcast` 节点在 `bcast_fwd_info` 中记录 `(src_layout, kept_axes)`，下游 `elem`/`phi` 合并输入时通过 `_layouts_agree_with_broadcast` 检查在 `kept_axes` 上的线程归属与 $F_0$ 位集合是否一致；
  - `elem`/`cast`/`phi` 仅在去重后的输入布局集合大小 $|S_{\text{fwd}}| = 1$ 时透传（`cast` 经 `repack_cast_layout` 免费重划 $V_{\text{slot}}/V_{\text{reg}}$），若 $|S_{\text{fwd}}| \ge 2$ 则立即停止并登记至 `join_stops`；
  - 若图含循环回边（`is_loop_carried=True`），执行一次循环体尾检，将回边播种后的状态重新流过 `phi`，捕捉 `init` 与 `back` 失配。
- **Pass 2（反向扫描 + 循环体尾检）**（[`infer.py#L847-L890`](../laypipe/core/infer.py#L847-L890)）：
  - `wgmma`/`mma`/`store` 对其全部入边播种硬锚点 `get_hardware_port_layout`（其中 `rhs` 采用 `contiguous_axis=0` 即 K-major 规范布局，经 `transpose_B=True` 反拉即变为行连续，从而自然暴露 MLA 中共享 `KV` 缓冲的 `bwd_bwd` 扇出冲突）；
  - `elem`/`cast`/`phi` 对所有出边反向穿过 `apply_view_backward`，仅当 $|S_{\text{bwd}}| = 1$ 时继续上推，若 $|S_{\text{bwd}}| \ge 2$ 则停止并登记至 `fork_stops`；降维/升维节点（`reduce`/`broadcast`）不跨秩反推；随后执行对称循环尾检。
- **Pass 3（二维正交提取与波前链去重）**（[`infer.py#L892-L1093`](../laypipe/core/infer.py#L892-L1093)）：
  - 按优先级依次提取 **3 类结构冲突**，并在每类上正交检测 **几何失配（`has_geom_conflict`）** 与 **存储域交集为空（`has_scope_conflict`）**：
    1. **`bwd_bwd`（Fork 冲突）**：来自 `fork_stops` 或多消费者端口 `port_allowed_scopes` 总交集为空的扇出节点（同时认领所有扇出边避免重复）；
    2. **`fwd_fwd`（Join 冲突）**：来自未被唯一 `bwd` 覆盖的 `join_stops` 或 `elem`/`phi` 多生产者存储域总交集为空的汇合节点；
    3. **`fwd_bwd`（单边/直通链冲突）**：先将**纯存储域冲突**（`scope_bad and not geom_bad`）直接独立发射（绝不被几何链折叠吞掉），再把穿过透明直通节点（`elem`/`cast`/`phi` 且不在 `join_stops`/`fork_stops` 中）的几何冲突边做连通分量波前去重，每条直通链仅保留单一代表边（优先唯一 sink，其次唯一 source），并将整条链记于 `chain_edges`。
- **跨架构 2D Warp/Wavefront 网格策略选择 `select_graph_warp_policies`**（[`infer.py#L254-L382`](../laypipe/core/infer.py#L254-L382)）：
  - 在 `arch.supports_2d_warp_grid=False`（Hopper 1D Warpgroup）上返回空字典，保持 H100 100% 不变；
  - 在 Ampere (`mma.sync`) / AMD CDNA (`mfma`) 上按拓扑自动为每个 GEMM 分配 `(policy_id, m_warp, n_warp)`：
    1. 存在 `paired_contraction_k`、级联寄存器直喂下游 `mma.lhs`、或行归约 `reduce(dim=1)` 消费者 $\Rightarrow$ **`FullRow (1)`**（`n_warp = 1`，消除跨 warp 行归约与寄存器重排）；
    2. `mma.rhs` 由寄存器侧反量化（低位权重或 `PrepackHBM` 经 `elem`/`cast`）直喂 $\Rightarrow$ **`FullCol (2)`**（`m_warp = 1`，权重反量化零多 warp 重复）；
    3. 共享下游融合 `elem` 的兄弟 GEMM（如部分预排 SwiGLU）自动继承一致的 `FullCol`/`FullRow`，保证累加器 Warp 布局对齐；
    4. 其余沿用默认 `Square (0)`。

---

### 3.2 Stage 2a：单定律轴等变传播、三道守卫与硬件对偶（[`laypipe/core/axis_rules.py`](../laypipe/core/axis_rules.py)）

`apply_axis_equivariance` 用**一条统一 Einsum 轴等变定律**覆盖 `wgmma`/`mma`、`reduce`、`broadcast`、`elem`/`cast`/`phi` 全部算子：

| 算子类别 | 传播方向 | 变换规则与生成子目标 |
| :--- | :--- | :--- |
| **`broadcast`** | 向上（`up`） | 直接将目标布局按 `free_axes` 行投影 `project_rows_layout`；若与源布局一致（即变化完全落在被丢弃的广播轴上），触发 **Mech 0 零开销吸收**（`broadcast_dropped_axis_absorb`），否则向上发单步 `bcast_proj_up`。 |
| **`wgmma` / `mma`** | 向下（`down`） | 必须块对角分解为 `(sub_k, sub_f)`（拒绝交叉混合轴 `(m, k^m)`）：<br>• 缩并轴 $K$ 变动（需 `allow_reduce_reorder=True`）$\Rightarrow$ 转向兄弟输入端口向上回传，输出 $C$ 不变，附带 `paired_contraction_k` 重写元数据；<br>• 自由轴 $M$ 或 $N$ 变动 $\Rightarrow$ 同步下推所有输出边 `C` 并上推兄弟 `acc` 边，形成 **AND 子目标**。 |
| **`wgmma` / `mma`** | 向上（`up`） | • **GEMM 转置恒等式 $(AB)^\top = B^\top A^\top$**：若目标为 $(1,0)$ 转置（或寄存器重命名等价于 $C^\top$），生成 `gemm_transpose_dual` AND 分支，互换 $B^\top \to \text{lhs}$ 与 $A^\top \to \text{rhs}$ 上推至双输入，零跨 GEMM SMEM 转置桥；<br>• 一般块对角 $\mathrm{diag}(P_M, P_N)$ $\Rightarrow$ 分别上推 `lhs`（$M$ 轴）、`rhs`（$N$ 轴）与 `acc`（$M,N$ 轴）。 |
| **`reduce`** | 向下（`down`） | 必须块对角；若缩并轴变动，校验 `allow_reduce_reorder` 与 **Guard 1（Warp 局部性）**；若自由轴未动 $\Rightarrow$ 触发 **Mech 0 零开销吸收**（`reduce_contraction_absorb`）；若自由轴变动 $\Rightarrow$ 仅将自由轴子置换下推。 |
| **`reduce`** | 向上（`up`） | 将输出自由轴置换提升为输入空间的 $\mathrm{diag}(\pi_{\text{free}}, I_K)$ 上推。 |
| **`elem` / `cast` / `phi`** | 向上 / 向下 | 自由轴逐点等变：向上时将 `L_d` 跨 `view_matrix` 拉回（`cast` 经 `repack_cast_layout` 重划槽位），对所有入边形成 AND 子目标（若兄弟来自 `broadcast` 且其保留轴未动则自动跳过）；向下时同步下推所有出边并向其他入边发兄弟上推 AND 子目标。 |

**通用合法性守卫（3+1 道）**：
1. **Guard 1（Reduce Warp 局部性，`missing_warp_dims_on_axes`）**：变换后缩并轴散落到不同 Warp 上的维数 $\dim(\mathrm{im}(M)_K) - \dim(M(F_1)_K)$ 不得增加；
2. **Guard 2（非 2 幂 `repeat` 轴安全，`_check_repeat_guard`）**：任何携带 `repeat > 1` 的轴必须独立块对角，严禁与其他轴混合比特；
3. **Guard 3（HBM 尾块盒不变性，`check_affine_preserves_box`）**：离线 `PrepackHBM` 必须满足 $\pi(B_{\text{valid}}) = B_{\text{valid}}$（全 2 次幂自动满足；非 2 次幂要求非 2 幂轴固定或小盒穷举验证）；
4. **Loop-Hoist 守卫（`_passes_loop_hoist_guard`）**：严禁将循环外（`depth=0`）冲突以非零循环内开销推进循环内（`depth>0`）。

**硬件代数例外：Hopper WGMMA 双线性对偶（`try_wgmma_bilinear_dual`，[`axis_rules.py#L685-L756`](../laypipe/core/axis_rules.py#L685-L756)）**：
- 触发条件：`arch.mma_isa == "wgmma"` 且冲突发生在 `wgmma.rhs`（例如反量化后的 `elem{"reg"} -> wgmma.rhs{"shared"}` 形成纯存储域冲突，或 Hopper FP8 非 K-major 禁止 MN-major），且另一操作数 `lhs` 允许驻留 SMEM。
- 代数重写：利用 $(AB)^\top = B^\top A^\top$，将寄存器侧操作数 $B^\top$ 换入允许 `reg` 的 `wgmma.lhs`（生成 RS 布局需求向上推动 Marlin 权重预排），将输出转置 $C^\top$ 推往下游在循环外/Store 处一次性吸收，并自动跳过 `const_init=True` 的清零累加器回边（$0^\top = 0$ 循环不变量）。

---

### 3.3 Stage 2b：方向可控 BFS 传播与闭环四级吸收机制池（[`laypipe/core/propagate.py`](../laypipe/core/propagate.py)）

对每条边或冲突节点，LayPipe 在 **0 跳原地吸收**（严格构成 Triton `convert_layout` 超集）的同时，沿允许方向执行有界 BFS（默认有效深度 `max_depth=4`，且纯 `elem`/`cast` 透传经 `_effective_depth` 记为 0 跳，避免如 `sigmoid = subf->exp->addf->divf->mulf` 耗尽深度）。

#### 闭环四级吸收机制（Mech 0–3）

| 机制层级 | 触发位置 | 核心实现与物理代价 |
| :--- | :--- | :--- |
| **Mech 0**（零开销消除） | 算子内部 / 边 / HBM | `identity`、`zero_reg_rename`、Reduce 缩并轴吸收、Broadcast 丢弃轴吸收、WGMMA 对偶自吸收。`extra_smem=0, shfl=0, bar=0`。Load 边界零失配时仍**同时发射 `reg (G2R)` 与 `shared (G2S+TMA)`**，为下游流水线保留自由度。 |
| **Mech 1**（纯寄存器 / Law 2） | 边 / Load / Store | • 片上边：调用 `solve_right_T`，合法输出 `intra_thread_slot`/`select`（0 SHFL）或 `intra_warp_shfl`（轮数 $\le \text{max\_shfl\_rounds}=3$）；<br>• Load/Store 边界：调用 `factorize_filtration` 生成 `mech1_ldg128_shfl_*r` / `mech1_shfl_*r_stg128`（0 SMEM）。 |
| **Mech 2**（SMEM / HBM 解耦与离线预排） | Load / Store / 已驻留 SMEM 边 | • **Mech 2a（G2S + LDSM/LDS）**：需 `can_tile_g2s_tma()`，调用 `synthesize_swizzle` 生成无冲突 Swizzle；若需转置且 `elem_bits ∈ ldsm_trans_bits` 用 `ldsm_trans`，否则尝试 SMEM Law 2 `LDS.128 + SHFL`（对无 `ldmatrix` 的亚 16-bit 反量化如 A100/CDNA 显式惩罚 `bank_conflict_way = 32 // elem_bits`）；<br>• **Mech 2b（WGMMA SS / MN-major）**：直连 WGMMA SMEM 描述符（严格检查 `elem_bits ∈ arch.wgmma_mn_major_bits`，禁止 FP8 MN-major）；<br>• **Mech 2c（直接 G2R/R2G 兜底）**：处理非 2 次幂步长，精确估算未合并 32B 扇区惩罚；<br>• **Mech 2d（`PrepackHBM`）**：仅当 `mutability == "static_weight"` 且满足 `check_affine_preserves_box` 时，同时发射 `shared`（支持 TMA/`cp.async` 流水）与 `reg`（0 SMEM）双变体。 |
| **Mech 3**（显式 SMEM 桥接兜底） | 任意边（保底非空） | • `mech3_smem_new_buf`：分配独立临时 SMEM 缓冲（`+tile_bytes`, `bar_ops=1`），在多消费者 Fork 场景支持主缓冲 `early_release=True`；<br>• `mech3_smem_in_place`（仅当源已在 SMEM）：零额外 SMEM 原地覆盖（`extra_smem=0`, `bar_ops=2`, `early_release=False`）。 |

#### 三类结构冲突的统一求解入口 `solve_conflict`（[`propagate.py#L971-L1155`](../laypipe/core/propagate.py#L971-L1155)）
- **`fwd_bwd`**：允许双向 `{up, down}` 展开；若为纯 Scope 冲突则禁止普通左乘绕过 R2S/S2R，仅放行 `try_wgmma_bilinear_dual`；单边上行遇到多消费者 Fork 立即停止，防止单边擅改破坏兄弟消费者。
- **`bwd_bwd`（Fork）**：
  1. 若源为 `load`，额外生成**独立双 Load**方案（各自从 HBM 按需加载，避免共享 SMEM 争用）；
  2. 枚举去重后的候选基点 $(r_0, s_0)$：非 Load 节点当 $r_0 \neq L_{\text{fwd}}$ 时先向上锚定，再对所有不匹配消费者**仅向下（`{"down"}`）**以 `src_scope=s0` 传播；
  3. 若 $s_0 = \text{"shared"}$，调用 `_combine_fork_shared_swizzle` 联合全部共享 SMEM 读口重新合成最优 Swizzle，并确保 HBM 扇区数仅计一次。
- **`fwd_fwd`（Join）**：与 Fork 镜像对称，枚举目标基点 $(r_0, s_0)$，对所有不匹配生产者**仅向上（`{"up"}`）**以 `target_scope=s0` 传播。

---

### 3.4 Stage 2c/2d：足迹连通分量联立、9D 帕累托剪枝与 6 项独立复查（[`compose.py`](../laypipe/core/compose.py) & [`verify.py`](../laypipe/core/verify.py)）

1. **足迹连通分量分解 `find_footprint_components`**（[`compose.py#L106-L169`](../laypipe/core/compose.py#L106-L169)）
   - 两个冲突视为耦合当且仅当：候选足迹存在共享边、一方 `node_pis` 变更触及另一方足迹节点、或两者共享同一非 MMA 节点（`load`/`store`/`elem`/`cast`/`phi`）。独立分量先各自求解剪枝，彻底消除无谓的全局笛卡尔爆炸。

2. **分量内增量折叠与 Rule A / Rule B1 / Rule B2**（[`compose.py#L176-L320`](../laypipe/core/compose.py#L176-L320)）
   - **Rule A（代数排异）**：
     - 同一中间节点被赋予两个不同 `node_pis` $\Rightarrow$ 立即拒绝；
     - 同一 HBM `load_node` 被要求两种不同的离线 `PrepackHBM` 矩阵，或被离线重排的同时另一扇出消费者仍期望未重排原布局（`fork_base_shared` / `mech2_g2s_direct`）$\Rightarrow$ 立即拒绝。
   - **Rule B1（级联取代与免费搭便车）**：
     - 含 `wgmma_bilinear_dual` / `gemm_transpose_dual` 的重写计划取代同边上的旧局部冲突；两个共享尾声的双线性对偶（如 SwiGLU 的 Gate/Up）在 `node_pis` 一致后，其 `mech0_dual_subsumed` 相互抵消对方的试探性 SMEM 桥；
     - `paired_contraction_k` 落在已有 `mech3_smem` 桥或共享 Load 边上时，**零额外 SMEM、零额外屏障**将 $K$ 轴置换免费融入既有片上转置桥（`*_paired_k`）。
   - **Rule B2（共享边界去重）**：同边相同契约只计一次；同边双 `PrepackHBM` 保留低代价项。

3. **9D 循环分账帕累托剪枝与能力桶平衡截断**（[`ir.py#L818-L852`](../laypipe/core/ir.py#L818-L852), [`compose.py#L46-L100`](../laypipe/core/compose.py#L46-L100)）
   - **能力分区键 `capability_group`**：按每条边的 `(eid, scope, in_loop_async, in_loop_early_release, has_prep_action)` 分组，**不同能力组之间绝不互相支配**（避免低 SMEM 的 `G2R` 或非异步方案把可开启 TMA/WS 的 `G2S` 剪掉）。
   - **精确 9D 资源向量 `resource_key`**（零魔法权重）：
     $$\big(\underbrace{\Delta\text{SMEM}_{\text{in}},\, \text{Sec}_{\text{in}},\, \text{SHFL}_{\text{in}},\, \text{Bar}_{\text{in}},\, \text{BC}_{\text{in}}}_{\text{循环内热开销 (depth > 0)}},\; \underbrace{\Delta\text{SMEM}_{\text{out}},\, \text{Sec}_{\text{out}},\, \text{SHFL}_{\text{out}},\, \text{Bar}_{\text{out}}}_{\text{循环外一次性开销 (depth = 0)}}\big)$$
   - **能力平衡截断 `_balanced_cap`**：当候选超出上限时，按三类桶——「WS-ready 且含代数重写/Prepack」、「WS-ready 普通」、「非 WS-ready（含循环内 G2R）」——轮转选取，保证最优重写与 WS 路径永不被饿死。

4. **无冲突边双域物化 `materialize_unconflicted_edges`**（[`compose.py#L376-L483`](../laypipe/core/compose.py#L376-L483)）
   - 为每条未参与冲突的边补全 `CarrierContract`。当 `expand_dual_ss=True`（最多展开 3 条边防组合爆炸）时：
     - 目标为双域端口 `wgmma.lhs` 的无冲突边同时生成 **RS（`reg`）与 SS（`shared` + Swizzle）** 两个变体；
     - 循环内 `Load -> reg` 边同时生成 **G2R（`reg`）与 G2S+TMA（`shared`, `can_async_copy=True`）** 两个变体；
   - 最后对 2D Warp 架构调用 `select_graph_warp_policies` 注入每个 GEMM 的 `warp_policies`。

5. **独立静态语义复查器 `verify_plan`**（[`laypipe/core/verify.py`](../laypipe/core/verify.py)）
   - 不依赖 `propagate.py` 任何内部状态，直接对照原始 `Graph` 与 `ArchSpec` 校验 **6 项硬不变量**：
     1. **全边覆盖与端口存储域合法性**：考虑 Dual 重写引起的 `lhs <-> rhs` 端口互换；校验 `shared` 边具备合法桥接动作；**硬拒绝 Hopper 上非 `wgmma_mn_major_bits`（如 FP8）的 MN-major 描述符**；
     2. **节点仿射可逆性与重写合法性**：所有 `node_pis` 矩阵 $P$ 必可逆；`paired_contraction_k` 要求 `allow_reduce_reorder=True`；
     3. **HBM 边界安全**：共享/TMA Load & Store 必满足 `can_tile_g2s_tma()`；`PrepackHBM` 必满足 `mutability == "static_weight"`、单张量唯一重排、`check_affine_preserves_box`；
     4. **公开 Store 输出闭合**：`store` 节点上不可残留非恒等 `node_pis`（外部 ABI 绝对一致）；
     5. **资源账本一致性**：所有计数非负，`bank_conflict_way >= 1`，`mech3_smem_in_place` 需 `bar_ops >= 2`，`mech3_smem_new_buf` 需 `extra_smem_bytes > 0` 且 `bar_ops >= 1`；
     6. **跨架构 2D Warp 策略合法性**：1D Warpgroup 架构上 `warp_policies` 必为空；2D 架构上必满足 `policy_id ∈ {0,1,2}`、`m_warp * n_warp == num_warps` 且 Tile 尺寸整除 `(m_warp * m_atom, n_warp * n_atom)`。

---

## 4. 流水线与联调核心：条件流水线合成与 `ptxas`-First 联合调优

### 4.1 契约驱动条件流水线合成（[`laypipe/core/pipeline.py`](../laypipe/core/pipeline.py)）

LayPipe 不做盲目的 `Layout × (stages, WS)` 笛卡尔积，而是将每个验证通过的 `LayoutPlan` 零编译投影为调度图，并**仅合成结构合法的流水线**：

1. **零编译投影与三阶段精确 SMEM 容量核算**（[`pipeline.py#L69-L202`](../laypipe/core/pipeline.py#L69-L202)）
   - `materialize_sched_graph` 将节点归类为 `copy`/`gemm`/`elem`/`reduce`/`store`，将每条边及其 `CarrierContract` 投影为 `SchedBuf` 与 `SchedDep`（含 `iter_dist=0/1`），并汇总 `has_inloop_g2r` 与 `has_inloop_async_shared`。
   - `estimate_plan_smem_bytes` 按物理 Buffer 名去重后精确核算三阶段峰值 SMEM：
     $$S_{\text{total}} = \max\!\Big(S_{\text{prologue}},\; S_{\text{prologue}} + \sum_{b \in \text{loop\_shared}} V_b \cdot \text{tile\_bytes}_b + S_{\text{mbar}},\; S_{\text{epilogue}}\Big)$$
     其中 Prologue 持久缓冲（如 FlashAttention 中的 `Q_s`）与循环内多版本缓冲并存，二次 `new_buf` 桥按单缓冲 $V=1$ 计入，WS 模式下每个异步/多版本管道计入 $2 V_b \times 8\text{ B}$ 的 `mbarrier` 开销。

2. **4 道零 GPU 物理硬门控 `check_hard_gates`**（[`pipeline.py#L210-L263`](../laypipe/core/pipeline.py#L210-L263)）
   - **Gate 1（SMEM 容量墙）**：`estimate_plan_smem_bytes <= arch.smem_cap_bytes`；
   - **Gate 2（异步搬运与 WS 合法性墙）**：`warp_specialize=True` 要求 `arch.supports_ws=True`、**无循环内 G2R**、且存在循环内异步共享 Load；
   - **Gate 3（Warp 对齐与寄存器守恒墙）**：Hopper WGMMA Consumer 需 4-warp 对齐；WS 下若指定 `reg_profile = (prod_r, cons_r)`，需满足 $(4 \cdot W_{\text{sz}}) \cdot r_{\text{prod}} + (N_w \cdot W_{\text{sz}}) \cdot r_{\text{cons}} \le \text{reg\_file\_per\_sm}$；
   - **Gate 4（同阶段寄存器边不变量与循环次数墙）**：迭代内 `scope == "reg"` 依赖的读写算子必须同处一个 `stage`；`num_stages <= min_pipelined_trip_count`。

3. **条件合成两大家族共 4 种形态 `synthesize_pipelines`**（[`pipeline.py#L465-L709`](../laypipe/core/pipeline.py#L465-L709)）
   - **1-Group 软件流水线（`warp_specialize=False`）**：
     - 对所有循环内算子运行依赖安全优先级列表调度 `schedule_inloop_ops`（优先级：`async TMA(3) > GEMM(2) > Early-Release 末消费者(1) > ALU/Store(0)`）；
     - 异步 Load 置入 `stage = 0`，所有寄存器耦合计算算子同驻 `stage = s - 1`（满足 Gate 4）。
   - **Hopper 2/3-Role Warp Specialization（`warp_specialize=True`，仅在 `can_ws` 为真时生成）**：
     - Consumer 按优先级 `GEMM(3) > Early-Release(2) > ALU/Reduce(1) > Sync(0)` 调度，Producer TMA 按 Consumer **`first_use` 紧迫度**排序；
     - 在每个深度 $d \in \{2, 3, 4\}$ 发射**对称版本**，当存在早释放缓冲（末次使用早于循环末尾，由 `_detect_early_release_bufs` 判定）且 $d \ge 3$ 时额外发射**非对称 `Early_Release` 版本**（早释放缓冲降深为 `max(2, d - 1)` 省 SMEM 避悬崖）；
     - 自动检测 **Producer Data-Prep 闭包 `_detect_producer_prep_ops`**（纯 SMEM$\to$SMEM、非循环携带、输入原始 Load 不与 Consumer 共享的 `elem`/`cast` 子图），生成 3 种角色模式：
       1. `prep_mode="consumer"`：标准 2-Role（1-warp TMA Producer + Consumer）；
       2. `prep_mode="producer_unified"`：4-warp WG0 统一 Producer（Phase 1 先发直连 TMA，Phase 2 用私有 `V=1` 原始 Load + 128 线程做数据准备并提交输出管道）；
       3. `prep_mode="producer_split"`：3-Role Split-WG0（`Load 0..1` 纯非阻塞 TMA + `Prep 2..4` 64 线程准备 + `Consumer 4..`，原始 Load 用 `V=2` 彻底消除跨迭代 TMA 阻塞）。

---

### 4.2 分层抽样、`ptxas`-First 单调剪枝与 $R$ 摊销调优（[`laypipe/core/tuner.py`](../laypipe/core/tuner.py)）

`ptxas_guided_tune` 接收后端无关的 `compile_fn` 与 `bench_fn` 两个回调，按 5 步完成低预算全局收敛：

1. **条件联合池构建 `build_conditional_joint_pool`**（[`tuner.py#L140-L195`](../laypipe/core/tuner.py#L140-L195)）：
   - 对每个 Tile 下的每个帕累托布局调用 `synthesize_pipelines`，同时强制注入 `native_equivalent` 作为安全兜底基线（同步扫描合法 `(stages, WS)`），对 WS 候选再附加 1 组均衡 `ws_reg_profiles`（如 `(40, 160)`），全部经 `check_hard_gates` 零编译过滤。
2. **循环频率加权解析评分 `loop_weighted_score`**（[`tuner.py#L84-L137`](../laypipe/core/tuner.py#L84-L137)）：
   - 返回字典序 4 元组 `(is_native, over_2cta_cliff, weighted_cost, smem_bytes)`：
     - 优先避开 `smem > arch.smem_2cta_cliff_bytes` 的 2-CTA 占用率悬崖；
     - 按真实循环次数 $T_{\text{est}}$（动态时默认 32）加权循环内代价（`shfl*2 + bar*256 + (bc-1)*128 + sec*0.5 + smem/4096`），叠加循环外代价；
     - 附带微调项 `stage_tiebreak = 0.05 * num_stages` 与严格更小的 `layout_tiebreak`（$< 0.05$），确保同族内 **`s=2 < s=3 < s=4` 严格单调排序**，从而让浅层失败第一时间斩杀深层！
3. **跨 Tile / 双主桶分层短名单 `stratified_shortlist`**（[`tuner.py#L198-L320`](../laypipe/core/tuner.py#L198-L320)）：
   - 按 `(tile, layout_family_tag, warp_specialize)` 分桶；桶内先按 distinct `(ws, prep_mode, num_stages, reg_profile)` 各取最优，保证 `s=2, s=3, s=4` 均有代表；
   - 每个 Tile 内部强制以「最优 1G 桶 + 最优 WS 桶」领衔，再跨 Tile 交错排序；
   - 采用 **4 级轮转发射**：Tier 1（主桶前 2 名：`s=2` + `s=3`/非对称 WS）$\to$ Tier 2（必保 `native` 基线第 1 名）$\to$ Tier 3（主桶第 3 名：`s=4`）$\to$ Tier 4（尾部次优族与剩余名额），彻底避免小 Tile 饿死大 Tile 或 1G 桶饿死 WS 桶。
4. **IR SHA-256 去重与 `ptxas`-First 单调悬崖剪枝**（[`tuner.py#L397-L506`](../laypipe/core/tuner.py#L397-L506)）：
   - 编译后端返回 `(artifact, PtxasLedger, ir_sha256)`，相同 `ir_sha256` 直接跳过不重复计时；
   - 计时前直接审查真实 `PtxasLedger`：若触发 `smem_bytes > cap`、`spill_bytes > 64B` 或假异步（`WS=True` 且 `num_stages >= 3` 但 `async_cp_count == 0 and tma_cp_count == 0`），立刻将同族 `(tile, family, num_warps, ws, prep_mode)` 的 `killed_min_stage` 置为当前 `num_stages`，**零编译跳过后续所有更深 Stage 候选**。
5. **复用次数 $R$ 摊销与分段凸下包络 `build_piecewise_r_schedule`**（[`tuner.py#L327-L378`](../laypipe/core/tuner.py#L327-L378)）：
   - 定义单次摊销延迟 $J(R) = t_{\text{call}} + t_{\text{prep}} / R$，令 $x = 1/R \ge 0$，每个实测记录构成直线 $y(x) = t_{\text{call}} + t_{\text{prep}} \cdot x$；
   - 通过单调栈在 $x$ 轴构建精确下包络凸壳，反算回 $R$ 区间元组 `(R_lo, R_hi, winner)`（支持任意多段，如 A100 Triton SwiGLU 自动涌现 `0→1→2` 权重预排 3 段凸包）。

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
