# LayPipe 系统架构、核心机理与处理全流程详解

> 本文档完整梳理当前版本 **LayPipe** 的整体架构、数学建模、处理流水线以及各项关键设计背后的原因（Design Rationale）。文档聚焦系统原理、算法机制与硬件依据，不包含具体源码路径或代码位置索引。

---

## 1. 总体架构与核心设计哲学

### 1.1 LayPipe 要解决的本质问题

在现代 GPU（特别是 NVIDIA Hopper H100 与 Ampere A100）上编写高性能深度学习算子（如量化 GEMM、FlashAttention、DeepSeek-V3 MLA、融合 MLP/SwiGLU、链式双 GEMM）时，性能瓶颈往往不在于单个指令写错了，而在于**“张量在各级存储中的几何布局（Layout）”与“多级异步执行流水线（Pipeline）”之间存在强结构耦合**：

1. **几何布局冲突（Layout Conflict）**：HBM 连续访存布局、Shared Memory（SMEM）硬件 Swizzle 约束、Tensor Core 指令（`wgmma` / `mma.sync`）对操作数 A/B/C 的刚性线程-寄存器映射、以及 Reduction/Broadcast/转置语义之间常常互相矛盾。传统编译器（如原生 Triton、原生 TileLang）只能用局部启发式规则插入昂贵的 SMEM 桥接或标量转置，造成严重 Bank Conflict、寄存器溢出（Spill）甚至触发同步阻塞。
2. **布局与流水线的非正交性（Layout-Coupled Pipeline）**：很多人直觉认为“先把 Layout 做好，再交给编译器原生流水线 Pass 就够了”。但实际情况是，**布局决策直接改变了流水线的物理拓扑与可行域**：
   - 一个布局选择是走寄存器直读（G2R）还是共享内存异步加载（G2S / TMA），直接决定 Warp Specialization（WS）是否合法；
   - 是否通过离线 `PrepackHBM` 消除片上转置、或用双线性对偶（Bilinear Dual）消除 `W_s` 临时共享内存壳、或保留一个 `M` 维度无关的 `V→VT` 转置桥，直接改写循环内 SMEM 占用量（决定是否越过 2-CTA 占有率悬崖）以及能否把转置卸载给 Producer Warpgroup；
   - 是否把 WGMMA 左操作数留在寄存器（RS-WGMMA）还是放回 SMEM（SS-WGMMA），直接改写寄存器压力与跨迭代计算重叠的可行性。

因此，LayPipe 的核心哲学不是做两个独立优化的“盲目笛卡尔积”，而是：
> **先用纯代数方法在 $\mathbb{F}_2$ 上全局求解出无损的、按硬件能力分簇的 Pareto 布局方案集合；再把每个布局方案投影为显式的“载体契约（Carrier Contract）”和异构调度图，由契约条件化地合成唯一结构合法的细粒度流水线空间；最后用 `ptxas` 硬件账本驱动的联合调优器在极小实测预算内锁定全局最优解。**

### 1.2 五层解耦架构总览

```mermaid
flowchart TD
    subgraph L1["1. 双前端图提取（DSL 前端）"]
        F1["Triton 前端（TTIR 解析）"]
        F2["TileLang 前端（TIR 解析）"]
    end

    subgraph L2["2. 统一扁平计算图 IR 与硬件规格（100% DSL 无关）"]
        IR["Flat Graph IR（节点 / 边 / 循环 / HBM 边界）+ ArchSpec（H100 / A100 / CDNA）"]
    end

    subgraph L3["3. 代数 Layout 引擎（Core 模块一）"]
        LA1["两层 GF(2) 布局与双向冲突推理"]
        LA2["统一轴等变传播定律（对偶 / 配对K / 吸收）"]
        LA3["四类消解机制 + 能力分组无损 Pareto 剪枝"]
        LA1 --> LA2 --> LA3
    end

    subgraph L4["4. 契约驱动条件 Pipeline 引擎（Core 模块二）"]
        PI1["异构调度图投影（TMA / TC / SFU / ALU / SMEM）"]
        PI2["三阶段 SMEM 核算 + 四道物理硬门控"]
        PI3["悬崖约束背包深度 + 条件化流水线合成"]
        PI1 --> PI2 --> PI3
    end

    subgraph L5["5. ptxas-First 联合调优与双后端零侵入降级"]
        TU["分层入围 + 波次并发编译 + ptxas 账本剪枝 + 动态 setmaxnreg 救援"]
        B1["TileLang 后端（TIR 重写 + Route B1 锁布局 + WSSchedule）"]
        B2["Triton/Gluon 后端（显式 @gluon.jit 发射，绕过原生黑盒 Pass）"]
        RP["共享离线 PrepackHBM 权重重排与缓存"]
        TU --> B1
        TU --> B2
        B1 --> RP
        B2 --> RP
    end

    F1 --> IR
    F2 --> IR
    IR --> LA1
    LA3 -->|"LayoutPlan + CarrierContracts"| PI1
    PI3 -->|"JointPlan (Tile, Layout, Pipeline)"| TU
```

### 1.3 三大架构不变量（为什么这样约束自己）

1. **核心求解器 100% DSL 无关**：核心层（IR、GF(2) 代数、冲突推理、轴等变传播、条件流水线合成、联合调优）不包含任何“如果是 Triton 就怎样、如果是 TileLang 就怎样”的条件分支。**原因**：保证论文与系统的理论普适性——无论是面向 TileLang、Triton 还是未来新增的 DSL，核心优化能力完全一致，且不会因为某一个前端的语法 quirk 污染代数模型。
2. **对上游编译器零 C++ 修改（Zero-Intrusion）**：不修改上游 TileLang 或 Triton 的任何一行 C++ 源码。**原因**：工业界 GPU 编译器迭代极快，侵入式魔改 C++ 会导致维护灾难且难以复现；LayPipe 通过前端标准 IR 提取 + 后端确定性 IR 变换（TileLang TIR 注解/重写、Triton 显式 Gluon 降级）实现对底层硬件指令的完全掌控。
3. **双后端 100% 参数严格对齐**：核心层综合出的每一个 `PipelinePlan` 决策维度（如 `num_stages`、`versions`、2-Consumer Split-M、`ping_pong`、`k_sub_stages`、`async_wgmma_overlap`、`cross_iter_compute_overlap`、`causal_mask_peel`、`prep_mode` 等），在 TileLang 与 Triton/Gluon 两个后端上全部真实生效、无哑参数。**原因**：防止调优空间失真和跨后端对比不公平——如果某参数只在一个后端生效，另一个后端就会在调优预算里浪费名额或无法公平表达同样的优化机理。

---

## 2. 统一中间表示（Flat Graph IR）与前端提取

### 2.1 数据驱动的硬件规格（`ArchSpec`）

LayPipe 不把 GPU 型号写死在逻辑判断中，而是用一张纯数据表 `ArchSpec` 描述硬件能力，统一覆盖 NVIDIA Hopper（H100 `sm_90a`）、Ampere（A100 `sm_80`）以及 AMD CDNA（MI250 `gfx90a`）：
- **MMA 指令几何（`MmaAtomSpec`）**：指令类型（`wgmma` / `mma.sync` / `mfma`）、单原子 `m_atom × n_atom × k_bits_atom`、warp 大小与 lane 位数、每个算子端口允许的物理存储域（`port_allowed_scopes`，例如 Hopper `wgmma` 允许 `lhs ∈ {reg, shared}`、`rhs ∈ {shared}`，而 Ampere `mma.sync` 要求 `lhs, rhs ∈ {reg}`）。
- **异步传输与同步原语**：是否支持 TMA（`supports_tma`）、是否支持 Warp Specialization（`supports_ws`）、是否支持硬件 2D warp 网格切分（`supports_2d_warp_grid`，A100 支持 `2×2` 而 Hopper 单 WG 强制 `4×1`）、`ldmatrix` 转置支持的位宽集合、WGMMA MN-Major 支持位宽集合。
- **容量与占有率悬崖**：SMEM 硬件上限（H100 `227 KB`、A100 `163 KB`）、**2-CTA 占有率悬崖阈值**（H100 `116 KB`、A100 `83 KB`，单 CTA 超过此线 SM 上就只能驻留 1 个 CTA）、SM 寄存器文件总量及 WS `setmaxnreg` 可选配额表。

**为什么这样设计**：硬件差异被完全收口为几何参数与合法域约束。当架构从 H100 切换到 A100 时，同一套求解引擎自动关闭 TMA/WS/WGMMA 跨迭代模调度，自动开启 Ampere `2×2` warp 网格、`cp.async` 早复槽环形缓冲和双侧（LHS/RHS）Sub-K。

### 2.2 扁平计算图（Graph）五元组抽象

两个前端分别解析 Triton 的 TTIR（文本 MLIR）与 TileLang 的 TIR（TVM AST），并将其归一化为完全同构的扁平计算图：

1. **节点（Node）**：仅包含 9 种纯算子原语——`load`、`store`、`wgmma`/`mma`、`elem`、`cast`、`reduce`、`broadcast`、`phi`（循环携带状态汇合点）。节点携带 tile 形状、数据类型与位宽、自由轴/归约轴、`allow_reduce_reorder` 语义标记、以及可选的语义属性（如因果掩码元信息、亚字节解包参数、标量标记）。
2. **边（Edge）**：携带逻辑形状、数据类型与位宽、目标端口（`lhs`/`rhs`/`acc`/`in`）、是否循环携带（`is_loop_carried`），以及**零拷贝视图变换（`view_matrix`, `view_perm`）**。
   - **为什么把转置折叠到边上**：像 `tl.trans(K)` 或 `T.gemm(..., transpose_B=True)` 或 `G_s[j, i]` 本身不产生计算，只是坐标轴置换。把它折叠成边上的 $\mathbb{F}_2$ 置换矩阵 `view_matrix`，就可以在不增加节点的情况下让布局沿着边无损穿越。
3. **循环信息（LoopInfo）**：记录循环层级、迭代变量名、估计迭代次数（支持静态定值与动态上界，如 Causal Attention 的 `(bx + 1) * BM // BK`）以及是否可流水化。
4. **HBM 边界（HbmBoundary）**：仅挂在 `load` / `store` 节点上，记录全局张量名、元素位宽、基址对齐偏移、每个逻辑位对应的物理字节步长 `bit_strides`、有效瓦片盒 `valid_shape`、可变性（`static_weight` 静态权重 / `dynamic` 动态激活 / `output_abi` 输出 ABI）以及是否带边界掩码。
   - **为什么显式区分 `static_weight` 与 `dynamic`**：只有 `static_weight`（模型推理期间不变的权重）才允许施加零在线代价的离线 `PrepackHBM`；动态输入（如自回归生成的 `V` 矩阵或在线激活）只能通过片上机制（Swizzle / 双边向量化转置 / 寄存器洗牌）消解冲突。

### 2.3 双前端提取的关键语义归一化

为了确保后续核心求解器看到的信息完全一致，前端提取完成了以下关键归一化工作：
- **循环携带状态精准识别**：预扫描循环体内“循环前已定义、循环内先读后写”的片上缓冲（如 FlashAttention 的 `acc_o`、`m_i`、`l_i`），插入显式 `phi` 节点并标记回边，避免把循环状态误判为临时局部变量。
- **亚字节解包树识别**：在 Triton 中自动穿透任意层级的位提取、移位与 `tt.join` / `tt.reshape` / `tl.interleave` 树（统一支持 `pack_factor = 2` 的 W4 与 `pack_factor = 4` 的 W2），将它们合并为单个带 `subbyte_unpack` 语义的 `cast` 节点；在 TileLang 中直接识别 `uint4`/`int4` 等原生亚字节缓冲类型。
- **循环内 0D/1D 动态 Scale 提取**：针对分组量化（如 Marlin W4A16 `g=128` 的 `S[(k*BK)//G, n]`）与分块量化（如 DeepSeek-V3 FP8 的 `1×128` 行尺度 `Sa` 与 `128×128` 标量尺度 `Sb`），前端根据并行循环变量出现在索引中的维度，精确推导出真实活跃瓦片形状（1D `(BN,)` 或 0D `()`）与步长，而不是错误提取整个全局矩阵的维度。
- **纯位宽转换与因果掩码自动探测**：将并行块中纯粹的 `dst[i,j] = cast(src[i,j])` 精确归类为 `cast` 节点（使 FP32 累加器向 FP16/FP8 左操作数的位宽重排可以零冲突衔接）；并自动识别 `q_off + i >= k * BK + j` 形式的因果掩码（兼容单独掩码以及 `if_then_else(cond, acc_s * sm_scale, -inf)` 融合缩放写法），为后续条件化因果剥离提供统一语义钩子。

---

## 3. Layout 引擎详解（核心一：纯几何 GF(2) 代数求解）

### 3.1 纯几何两层 GF(2) 扩展线性布局模型

LayPipe 将片上任意张量的逻辑坐标到硬件物理存储资源的映射，统一表示为二元有限域 $\mathbb{F}_2$ 上的仿射变换：

$$y = M x \oplus b \quad (\text{over } \mathbb{F}_2)$$

其中：
- **输出向量 $y \in \mathbb{F}_2^m$**：张量逻辑坐标的二进制位拼接（小端序：最内层轴占据最低逻辑位，与 C 连续行优先顺序一致）。
- **输入向量 $x \in \mathbb{F}_2^n$**：硬件资源坐标位，严格划分为**两层四域**，且**彻底去除传统布局系统里的“领域标签 $d$”**：
  - **$F_0$（单线程内部局部空间）**：由 $(V_{\text{slot}}, V_{\text{reg}})$ 组成。其中 $V_{\text{slot}}$ 专用于**亚字节元素（如 4-bit / 2-bit / 1-bit）的字节内槽位**（如 W4 占 1 位、W2 占 2 位），$V_{\text{reg}}$ 表示单线程寄存器索引位。
  - **$F_1$（线程并行空间）**：由 $(V_{\text{lane}}, V_{\text{warp}})$ 组成，分别表示 Warp 内线程号（NVIDIA 5 位 = 32 线程，AMD 6 位 = 64 线程）与 CTA 内 Warp 号。
- **广播/复制的自然表达**：如果 $M$ 的某一列全为 0，说明该硬件位变化时逻辑坐标不变——即该数据在对应线程维度上被自然**广播复制**（例如 1D 向量 `S[j]` 或 `m_i[i]` 在跨行/跨列线程间复制）。不需要额外发明“broadcast tag”。
- **外层 `repeat` 因子（支持任意 8 倍数非 2 的幂 Tile）**：
  - 真实大模型中常见 `N = 3072, 6144, 14336` 或为了寄存器/波次平衡需要 `BN = 48, 96, 192` 这类非 2 的幂 Tile。
  - 若硬把整个非 2 的幂维度塞进 $\mathbb{F}_2$ 会破坏线性空间封闭性；LayPipe 采用**因子分解**：对每个轴长度 $d$ 提取最大 2 的幂原子 $a = d \mathbin{\&} (-d)$ 与奇数重复因子 $R = d / a$（要求当 $R > 1$ 时 $a \ge 8$，如 `96 = 32 × 3`、`192 = 64 × 3`）。
  - 矩阵 $M$ 只在原子盒 $(a_0, a_1, \dots)$ 上做精确 $\mathbb{F}_2$ 映射，外层 `repeat = (R_0, R_1, ...)` 记录原子沿各轴的线性平铺次数。这样既保留了 $\mathbb{F}_2$ 矩阵求逆、Swizzle 合成与 128-bit 向量重排的全部代数性质，又无缝支持所有 8 倍数 `MMA_N`。

**为什么去掉领域标签 $d$，坚持纯几何两层表示**：
传统方案往往需要为“行优先”、“列优先”、“MMA-A”、“MMA-B”、“Swizzle-128B”维护几十条成对转换规则，组合爆炸且难以证明完备性。在 $\mathbb{F}_2$ 纯几何模型下，**一切布局等价性就是矩阵相等**，一切布局差异就是唯一可求的仿射变换 $\pi(y) = P y \oplus c$，Swizzle 存在性退化为线性代数秩条件，离线重排退化为矩阵求逆。

#### HBM 边界双守卫（Guard 1 与 Guard 1b）

为了让 HBM 上的全局张量与片上 $\mathbb{F}_2$ 空间安全对接，HBM 边界设两道守卫：
- **Guard 1（严格全折叠）**：仅当全局步长与瓦片全为 2 的幂（允许亚字节最低 `sub_bits` 位字节步长为 0）时，整个全局地址空间都可折叠进 $\mathbb{F}_2$。
- **Guard 1b（瓦片对齐 TMA / 瓦片内 Prepack 合法性）**：Guard 1 的严格超集。即使全局维度是非 2 的幂（例如 Llama-3 70B 的 `N = 14336 = 112 × 128`）或者瓦片含 8 倍数 `repeat` 因子（如 `48 × 64`、`64 × 192`），只要满足：① 基址 0 对齐；② 每个轴内部位步长呈线性倍增；③ 物理内层步长为 2 的幂、外层字节步长满足 16B TMA 对齐且是内层瓦片跨度的整数倍（零越界、零重叠），即可合法走硬件 TMA 与瓦片内 GF(2) 离线重排。

### 3.2 双向布局传播与三类冲突发现

LayPipe 不直接暴搜每条边的布局，而是先通过**两遍确定性不动点传播（Forward + Backward）**，用零代价把“没有分歧的边”全部确定下来，精准定位真正存在几何或存储域矛盾的最小冲突集合：

1. **Pass 1（前向传播 Forward）**：
   - **种子来源**：
     - 硬件刚性锚点（**硬锚点**）：`wgmma`/`mma` 输出累加器（按架构硬件 MMA-C 映射定死）；
     - 软偏好锚点（**软锚点**）：`load` 节点默认偏好 128-bit 合并访存布局（沿物理连续轴最大化连续元素位）。
   - **跨算子前推**：
     - `reduce`：沿非归约轴（`free_axes`）做行投影；
     - `broadcast`：记录源布局、保留轴（`kept_axes`）以及源头是否为硬锚点；
     - `elem` / `cast` / `phi`：合并所有前驱布局（`cast` 自动按目标位宽做 `F_0` 寄存器重打包）。若仅有一个唯一非矛盾布局则继续前推；若多路前驱矛盾，则在此处停下并记为 **Join Stop**。
   - **关键设计细节——硬锚点优先于软 1D Broadcast**：
     - 在 DeepSeek-V3 FP8 分块量化中，`acc = acc + dot * Sa[:, None] * Sb` 会把硬锚点 `dot`（来自 WGMMA 累加器）与软加载 1D `Sa` 在循环内汇合。若把软 1D `Sa` 与硬 `dot` 视为对等冲突，就会阻断累加器布局的顺畅传播；反过来，在 Marlin `W_f = cast(Wq_s) * S_f` 中，`Wq_s` 与 `S_f` 都是软加载，此时两者分歧必须老实形成 Join Stop，让下游的硬 MMA-B 布局自底向上统一主导，避免在 `elem` 节点上产生错误索引重排。
     - 因此合并规则精确区分了**“硬主干 vs 软广播”（允许软广播顺从硬主干）**与**“软主干 vs 软广播”（保留 Join Stop 交由下游硬锚点裁决）**。
2. **Pass 2（后向传播 Backward）**：
   - **种子来源**：`wgmma`/`mma` 的 `lhs`/`rhs`/`acc` 硬件刚性端口布局，`store` 的 128-bit 合并写布局。
   - **跨算子回拉**：通过边上 `view_matrix` 的逆矩阵回拉布局；若某多扇出节点收到的多个消费者回拉布局不一致，则停下并记为 **Fork Stop**。
   - 对循环内边先做一轮局部收敛，再放开全局传播，防止循环外初始化/尾声反客为主污染循环热区。
3. **冲突提取**：
   - 收集所有 **Fork 冲突**（一产多消分歧）、**Join 冲突**（多产一消分歧）以及普通边上的 **Fwd-Bwd 冲突**（几何矩阵不等或源/目标存储域交集为空）。

### 3.3 统一轴等变传播定律（核心代数引擎）

发现冲突 $(L_s \neq L_d)$ 后，最 naive 的做法是在冲突边原地插洗牌（Shuffle）或 SMEM 转置，代价极高。LayPipe 的核心代数突破在于**把冲突推离热区，直到碰到可以零代价吸收或离线消解的边界**——全部由一条统一的**轴等变传播定律**驱动：

给定某端口上从源布局 $L_s$ 到目标布局 $L_d$ 的差异，先在 $\mathbb{F}_2$ 上求解左仿射置换 $\pi = (P, c)$ 满足 $\pi(L_s) = L_d$（若跨视图边则先做共轭 $P' = V^{-1} P V$），并检查两大安全守卫：
- **守卫 1（Reduce Warp 局部性）**：推过 `reduce` 时，不允许把归约轴位分散到更多 Warp 上（防止引入跨 Warp SMEM AllReduce）。
- **守卫 2（Repeat 安全守卫）**：对非纯逐元素算子，禁止把携带 `repeat > 1` 的轴位与其它轴混叠，保证外层原子平铺结构不被破坏。

在守卫通过后，同一条定律按算子类型自动推导出不同的代数等价改写：

1. **GEMM / WGMMA（最核心的三大代数变换）**：
   - **配对归约轴置换（`paired_contraction_k`）**：由于 $A B = (A P_K)(P_K^{-1} B)$，如果左操作数 `lhs`（如 FP8 FlashAttention 中 `P = cast(acc_s)`）在 $K$ 轴上存在置换 $P_K$，可以直接沿 $K$ 轴“横向转弯”推送到兄弟操作数 `rhs`（如 `V`），保持输出 $C$ 完全不变。当 `V` 是静态权重（MLA）时，$P_K$ 直接被 `PrepackHBM` 零代价吸收；当 `V` 是动态矩阵（在线 FP8 FA）时，$P_K$ 被直接折叠进片上 2D 微块转置的编译期常量索引表中，**运行时 0 指令**！
   - **双线性对偶改写（`wgmma_bilinear_dual`）**：由于 $(A B)^T = B^T A^T$，在 Hopper WGMMA 上，硬件强制 `rhs` 必须在 SMEM 中、仅允许 `lhs` 在寄存器中（RS-WGMMA）。对于 Marlin 权重量化 GEMM（`X_s @ dequant(Wq_s)`），权重反量化结果 `W_f` 本在 `rhs` 寄存器中，原生编译器被迫把 `W_f` 写回 SMEM（`W_s`）再做 SS-WGMMA。LayPipe 通过轴等变定律自动触发双线性对偶：把 `C = X @ W` 改写为 **$C^T = W^T @ X^T$**——反量化后的 $W^T$ 合法地直接留在寄存器做 RS-WGMMA 左操作数，激活 $X^T$ 走 SMEM 右操作数，彻底删除 `W_s` 共享内存与全部读写指令，仅在循环外尾声转置写出 $C$！
   - **链式 GEMM 转置对偶（`gemm_transpose_dual`）**：同样基于 $(A B)^T = B^T A^T$，在 `act(A @ B)^T @ D`（Two-GEMM Chained）中把中间转置向上推过第一个 GEMM，直接由上游 Load 吸收，彻底消除两个 GEMM 之间的 SMEM 转置桥（并且严格检查 $N$ 轴满足 WGMMA 粒度对齐，兼容非方阵与 `repeat` 因子）。
2. **Reduce / Broadcast 的 Mech 0 零代价吸收**：
   - 仅动归约轴的置换推送到单输入 `reduce`（求和/求最大满足交换律）时，直接零代价吸收；
   - 仅动被丢弃广播轴的置换推送到 `broadcast` 时，直接零代价吸收；若动了保留轴，则投影到 1D 源边继续上推。
3. **逐元素算子（`elem`/`cast`/`phi`）**：
   - 向上/向下穿透所有输入/输出边；对于未被置换触及保留轴的广播兄弟边直接跳过，避免无意义的连带扰动。

传播搜索采用带深度上限的 AND-OR 树探索：每条可选路径都是一个完整的合法变换方案（`CandidatePlan`），记下其代价向量与修改足迹。

### 3.4 四类冲突消解机制与代数载体契约

当冲突最终落定在边界（HBM Load/Store）或无法继续推离的内部边时，LayPipe 通过 4 类机制生成具体的**载体契约（`CarrierContract`）**，明确写下每条边的物理作用域（`shared` / `reg`）、Swizzle 矩阵、SMEM 字节数、预期指令动作与离线重排动作：

| 机制层级 | 名称 | 核心实现方式 | 典型收益 |
| :--- | :--- | :--- | :--- |
| **Mech 0** | 代数零代价吸收 | Reduce 归约轴吸收、Broadcast 丢弃轴吸收、对偶消除 | 0 指令、0 SMEM、0 同步 |
| **Mech 1** | 纯寄存器消解 | 128-bit 全局直读 + Warp 内 `shfl.sync` / `prmt` 重排 | 0 SMEM，但会禁止 WS（因循环内 G2R 与 TMA WS 冲突） |
| **Mech 2** | 共享内存 Swizzle 与离线 `PrepackHBM` | ① **硬件 Swizzle 合成**：把读端口行/列映射写成 $\mathbb{F}_2$ 矩阵，自动求解满足 0-way Bank Conflict 且兼容 Hopper TMA（32B/64B/128B）或 Ampere `ldmatrix` 的最小异或 Swizzle。<br>② **128-bit 瓦片内 GF(2) 离线重排（`PrepackHBM`）**：对静态权重，精确反求片内置换矩阵 $P_{\text{tile}}$，把 HBM 权重按目标 MMA 寄存器映射的逆排列离线打散。运行期线程直接做 128-bit 合并 `ld.shared.v4`，**0 `shfl.sync`、0 标量 load、0 Bank Conflict**。<br>③ **通用亚字节投影与逐位插值解包**：对于任意 $b \in \{4, 2, 1\}$ 位量化权重（W4 / W2 / W1），提取 $P_{\text{tile}}$ 的最低 $\log_2(8/b)$ 列作为字节内基向量，把其余逻辑位压缩成 2D 字节张量，再用统一的“位提取 + 顺序 `join`/轴置换/重塑”还原逻辑张量，无需任何按精度手写的特化解包逻辑。 | 极致访存与计算吞吐，完全释放 Hopper TMA 与 WS 能力 |
| **Mech 3** | 显式 SMEM 桥接与双边向量化 2D 微块转置 | 当动态数据无法离线重排（例如 FP8 矩阵 `V` 必须在线从 `(K, N)` 转置为 K-major `(N, K)` 喂给 WGMMA 右操作数）时，分配辅助 SMEM 桥；并由 Core 契约直接推导出 **128-bit 输出 × 32-bit 输入的双边向量化微块尺寸 `(vr, vc)`**（对 8-bit 数据为 `16×4`）：读端 32-bit 向量读 + 片内寄存器转置（顺便把 `paired_contraction_k` 折叠成编译期常量索引！）+ 写端 128-bit 向量写，配合对角块异或 Swizzle 实现**读写双端 0 Bank Conflict、0 标量 `ld/st.shared.b8`**；同时若该桥仅喂给 GEMM 的 `rhs` 且不依赖 `M` 维，自动打上 **`is_m_independent_bridge`** 标签，授权后续 Pipeline 把它卸载给 Producer Warpgroup。 | 把动态 FP8 转置提速 5× 以上，并解锁 Producer-Transpose WS |

### 3.5 跨冲突组合与“按能力分组的无损帕累托剪枝”

一张计算图往往有多个冲突（如 FlashAttention 同时有 `Q`、`K`、`P`、`V`、`O` 多处约束）。LayPipe 的全局组合分三步：

1. **耦合分簇（Connected Components）**：先按修改足迹（涉及相同边或相同 `node_pi`）把冲突聚类成互不干扰的独立簇，簇内做兼容性校验（规则 A：同节点 `node_pi` 必须一致；规则 B：同边作用域与布局必须一致；规则 C：双线性对偶吞并兄弟边契约），簇间再组合，大幅压缩搜索规模。
2. **无冲突边双态物化**：对于本身没有几何冲突、但同时合法于 `reg` 与 `shared` 的关键边（如 WGMMA 的 `lhs` 可走 RS 也可走 SS；2D 循环内 Load 可走 G2S 也可走 G2R），有界展开其双态选择，避免漏掉更优的内存层次组合（1D/0D Scale 边固定留在 `reg`，不膨胀无用 SMEM 变体）。
3. **按硬件能力分组的无损帕累托剪枝（Capability-Grouped Pareto Pruning）**：
   - 比较布局优劣的 6 维资源代价向量为：`(-是否全G2S/TMA, 额外SMEM, 总SMEM, 全局访存扇区数, Bank冲突路数, 指令/同步开销)`。
   - **为什么必须“先按能力分组，再组内剪枝”，而不是全局一把剪枝？**
     - 举例：一个全 G2S 布局比 G2R 布局多花了一点 SMEM，但 G2S **解锁了 Hopper WS 与异步多级流水线**，而 G2R 会把 WS 彻底锁死；又如带 `PrepackHBM` 或 `producer_transpose` 能力的布局在静态 SMEM 上可能略高于某个朴素布局，但后续流水线收益巨大。
     - 如果跨能力直接做帕累托支配，就会把能解锁高级流水线的布局误杀在 Layout 阶段。因此 LayPipe 按 `(是否含G2R, 是否用Prepack, 是否用对偶/配对K, 是否含Producer可卸载桥)` 等能力签名分桶，**只在完全同等能力桶内部剔除严格劣解**，既把候选数从数千压缩到个位数，又保证对下游流水线 100% 无损。

---

## 4. Pipeline 引擎详解（核心二：Layout 耦合的条件流水线合成）

### 4.1 为什么 Pipeline 必须由 Layout 契约条件化驱动？

LayPipe 彻底摒弃了“把所有深度 `s ∈ {1..5}` × `{1G, WS}` × `{1C, 2C, PP}` × `{Sub-K}` 做笛卡尔积再全量编译”的蛮力范式，原因是绝大多数笛卡尔积组合要么物理非法（SMEM OOM、G2R 下开 WS、无重 SFU 开 Ping-Pong），要么与当前布局自相矛盾（布局没消除 `W_s` 壳还去做寄存器 Sub-K）。

LayPipe 通过**四步流水线合成**，从单个 `(Graph, LayoutPlan, ArchSpec)` 直接推导出**仅包含结构合法、架构对齐的精选 `PipelinePlan` 集合**。

```mermaid
flowchart LR
    LP["LayoutPlan（CarrierContracts + Rewrites）"] --> SG["1. 异构调度图 SchedGraph（零编译投影 + 7 项能力探测）"]
    SG --> SMEM["2. 精确三阶段 SMEM 模型 + 4 道物理硬门控"]
    SMEM --> KNAP["3. 悬崖约束背包深度求解 / Ampere 早复槽环"]
    KNAP --> SYN["4. 条件流水线合成（1G / WS / 2C / PP / Sub-K / Modulo / Causal Peel）"]
```

### 4.2 异构执行单元调度图（`SchedGraph`）零编译投影

在零编译、纯内存毫秒级开销下，引擎把计算图 + 载体契约投影为异构调度图 `SchedGraph`：
- **执行单元分类与解析周期模型**：把每个节点映射到 5 类硬件单元——`TMA/AsyncCopy`、`TC`（Tensor Core）、`SFU`（`exp`/`exp2`/`rsqrt`/`reduce`）、`ALU`、`SMEM`，依据硬件吞吐率（H100/A100 Tensor Core 速率、SFU 每 SM 16 ops/cycle、ALU 与访存带宽）估算出循环内各单元负载周期 `tc_cycles / sfu_cycles / alu_cycles / mem_cycles`。
- **七大结构能力自动探测（100% 通用图结构判定，零算子名硬编码）**：
  1. **重 SFU 探测（`has_heavy_sfu`）**：存在循环内归约或 `sfu_cycles ≥ 0.15 × tc_cycles`（自动命中 FlashAttention / MLA 等，决定是否值得开启 2-Consumer Split-M 与 Ping-Pong）。
  2. **因果掩码探测（`has_causal_mask`）**：循环内存在带因果掩码属性的逐元素节点（自动激活 `causal_mask_peel`）。
  3. **Sub-K 候选探测（`sub_k_candidates`）**：检测是否存在位于 MMA 寄存器操作数前的循环内 ALU 链（如反量化或门控乘法；Hopper 检查 `lhs` 或对偶后的 `rhs`，Ampere 检查双侧），且 $K$ 维可按硬件 $K$-atom 整除切分为 `k_sub ∈ {2, 4}`（并确保 2-bit/4-bit 亚字节切片后仍是整字节边界）。
  4. **多 GEMM 异步 WGMMA 重叠探测（`can_async_wgmma_overlap`）**：在 Hopper 上，当循环内存在 $\ge 2$ 个无直接迭代内 RAW 依赖的 GEMM（如 SwiGLU 的 Gate/Up 双 GEMM、MLA 的 `Q@K + Qpe@Kpe`），允许异步发射 `wgmma` 并延迟 `wait_wgmma`，让第二个反量化或第二个 GEMM 与第一个 WGMMA 硬件并发。
  5. **跨迭代计算模调度探测（`can_cross_iter_compute_overlap`）**：在 Hopper WS + 重 SFU 场景下，精确探测经典的两阶段链式图结构——恰好一个无循环携带输入的 Stage-1 SS-WGMMA（如 `Q@K^T`），经由中间 SFU/Reduce 链 RAW 依赖地馈送给恰好一个循环携带的 Stage-2 WGMMA（如 `P@V`），且两阶段读取的循环内异步 SMEM 加载集互不相交（`K_loads ∩ V_loads = ∅`）。
  6. **2-Consumer Split-M 合法性探测（`can_split_m_2cons`）**：要求 Hopper WS + 重 SFU + 无对偶重排 + 无不可卸载的循环内 `mech3` 桥 + 所有循环内 GEMM 有效 $M$ 维 $\ge 128$ 且可被 128 整除（确保 2 个 Consumer WG 各分得至少 64 行，匹配 WGMMA `m64` 粒度）+ 零跨行（`axis=0`）归约（保证上下半块 `[0:M/2]` 与 `[M/2:M]` 100% 数学独立）。
  7. **Producer 可卸载转置探测（`producer_transpose_edges`）**：在 Hopper WS 下，自动发现所有带 `is_m_independent_bridge` 标记的循环内 `mech3` 2D 转置边（如 FP8 FA 的 `V → VT`），触发 `producer_transpose` 模式。

### 4.3 三阶段 SMEM 精确容量核算与四道物理硬门控

LayPipe 不使用粗糙的“总瓦片字节 × 级数”估算，而是构建与硬件生命周期严格一致的**三阶段 SMEM 核算模型**：
- **Prologue 阶段（$S_{\text{pro}}$）**：循环前加载且循环内常驻的共享内存（如 FlashAttention 的 `Q_s`）。
- **Loop 阶段（$S_{\text{loop}}$）**：对多消费者共享同一物理缓冲的边先做去重；每个循环内异步加载缓冲按其**独立槽位深度 $V_b$** 计入 $V_b \cdot \text{tile\_bytes}_b$（若带辅助转置缓冲则额外计入 1 份辅助槽位）；若开启 WS 则精确计入每级 `full/empty` mbarrier（$8\text{B} \times 2 V_b$）、`producer_transpose` 额外屏障及 Ping-Pong 令牌屏障。
- **Epilogue 阶段（$S_{\text{epi}}$）**：写出缓冲（如 `O_s`）。在 2-Consumer WS 下，仅当 $S_{\text{epi}} \le S_{\text{pro}}$ 时允许尾声复用已死亡的 `Q_s` 空间；否则（例如 DeepSeek-V3 MLA FP8 `Q` 转 FP16 `O` 时 $S_{\text{epi}} > S_{\text{pro}}$）必须计为共存开销。
- 最终峰值占用为 $\max(S_{\text{pro}},\; S_{\text{pro}} + S_{\text{loop}} + S_{\text{mbar}} + S_{\text{epi\_extra}},\; S_{\text{epi}})$。

在此基础上，所有候选方案在编译前必须通过**四道零代价物理硬门控（Hard Gates）**：
1. **Gate 1（SMEM 物理上限墙）**：严格满足 $\text{SMEM} \le S_{\text{cap}}$（H100 227KB / A100 163KB），消灭 OOM 编译失败。
2. **Gate 2（架构与功能合法性墙）**：拦截一切硬件/语义冲突组合（例如 A100 上禁止 WS/2C/Ping-Pong/Async-WGMMA；有循环内 G2R 时禁止 WS；2C WS 强制 8-warp 对齐；`ping_pong` 强制依赖 2C WS；`cross_iter_compute_overlap` 强制依赖 Hopper WS + 链式两阶段图 + `num_stages ≥ 2` 且不能与 `ping_pong` 或 `k_sub > 1` 混用；`producer_transpose` 强制依赖存在可卸载转置边）。
3. **Gate 3（循环次数与级数裁剪墙）**：若已知小循环次数 $T$，禁止无意义的过度预取深度（$V_b \le T + 1$）。
4. **Gate 4（非对称环形缓冲合法性墙）**：校验每个异步缓冲深度 $V_b \in [1, \text{num\_stages}]$，确保不会因为缓冲深度超限引发同步相位错乱。

### 4.4 悬崖约束背包求解器（Cliff-Constrained Knapsack）与 Ampere 早复槽环

传统编译器只能给循环内所有输入张量设置**完全相同的全局流水级数**（例如 `num_stages = 3` 代表 `K`、`V`、`Kpe` 全部分配 3 份槽位）。这在异构多缓冲算子（如 DeepSeek-V3 MLA：`K` 32KB、`VT` 32KB、`Kpe` 4KB）中会造成灾难性浪费：要么全用 3 级直接爆 SMEM / 跌破 2-CTA 悬崖，要么被迫全体降到 2 级损失访存掩盖！

LayPipe 引入**悬崖约束背包 Pareto 求解器**：
- **价值与代价建模**：对每个循环内异步加载缓冲 $b$，依据其“是否可 Early-Release（即是否在本迭代远早于循环末尾就被最后消费，如 `K` 在 Softmax 前就释放了，而 `V` 要活到 `P@V` 结束）”以及首次使用次序，建立递增且边际递减的延迟掩盖价值函数 $U_b(V_b)$，代价为 $C_b(V_b) = V_b \cdot (\text{tile\_bytes}_b + \text{mbar}_b)$。
- **双阈值精确求解**：分别在**2-CTA 占有率悬崖预算（H100 116KB / A100 83KB）**和**单 CTA 硬件上限预算（H100 227KB / A100 163KB）**下做动态规划/有界搜索，直接解出诸如 **`(V_K=2, V_VT=3, V_Kpe=4)`** 这样人类手写极难猜全的非对称深度组合——把宝贵的 SMEM 精准投给生命周期最长或体积最小、性价比最高的缓冲。
- **Ampere FIFO 安全早复槽环形缓冲（A100 专属机制）**：
  - Ampere 的 `cp.async` 只有单一全局 FIFO 提交队列（`commit_group` / `wait_group(N)`），不像 Hopper 有按缓冲独立的 `mbarrier`。若盲目给不同缓冲配任意深度，会导致 FIFO 队头阻塞或覆盖未用完的槽位。
  - LayPipe 证明了在 Ampere 上当提前预取量 $L = S - 1 \ge 2$ 时，所有满足 **Early-Release** 条件（包括所有 S2R 加载到寄存器的权重/激活）的缓冲**只需分配 $L$ 个槽位**（在最后一次 S2R 读完 + 屏障后立刻就地复写当前槽位），而非 Early-Release 缓冲分配 $S = L + 1$ 个槽位，二者共享同一个 $L$ 步 FIFO `commit_group`。这一机制在不破坏 FIFO 顺序的前提下，为每个早释放缓冲硬省下整整 1 级 SMEM，帮助 A100 算子精准卡进 83KB 2-CTA 占有率悬崖内！

### 4.5 契约驱动的条件流水线合成全空间

在前述能力探测、硬门控和背包深度求解的约束下，LayPipe 条件化地合成两大类流水线：

#### A. 1-Group 同步/异步流水线（H100 与 A100 通用）
1. **依赖安全异步优先列表调度**：基于 Kahn 拓扑排序，严格保留所有迭代内依赖，在可执行队列中按优先级排序：`异步 Copy (3) > GEMM/TC (2) > Early-Release 消费者 (1) > 普通 ALU/Store (0)`，保证异步拷贝尽早发射、早释放缓冲尽早腾空。
2. **逐缓冲 `last_use` 立即预取（`per_buf_last_use_prefetch`）**：不同于原生流水线把所有预取挤在循环末尾，LayPipe 在每个缓冲的最后一次消费点之后立即发起该缓冲下个迭代的异步预取，显著延长访存与计算的真实重叠窗口。
3. **叠加组合**：按能力开关条件化叠加背包非对称深度（H100）/ FIFO 早复槽环（A100）、Sub-K 微流水（`k_sub ∈ {2, 4}`）、Hopper 多 GEMM 异步 WGMMA 重叠（`async_wgmma_overlap`）以及因果掩码剥离（`causal_mask_peel`）。

#### B. Hopper Warp-Specialized（WS）多角色分工流水线族
在支持 WS 且无循环内 G2R 的 Hopper 场景下，将 CTA 划分为 Producer（负责 TMA 异步搬运与可选数据预处理）与 Consumer（负责 Tensor Core / SFU / ALU），通过环形 `full`/`empty` mbarrier 解耦，条件化合成四类分工模式与两项高级计算调度：

1. **四种角色分工模式（`prep_mode`）**：
   - `consumer`（标准模式）：Producer 专职 TMA 搬运，Consumer 负责全部计算（同时生成按缓冲独立屏障与轻量单融合屏障两种变体，避免轻量 2-缓冲 GEMM 因拆分屏障引入额外开销）。
   - `producer_unified` & `producer_split`（数据预处理卸载）：当图中存在可提前剥离到 Producer 侧的纯数据准备算子时，把预处理合入 Producer（4 warp 异步优先）或拆成独立预处理 WG，进一步解放 Consumer 计算流。
   - **`producer_transpose`（Producer 卸载 2D 向量化转置）**：当 Layout 阶段产出带 `is_m_independent_bridge` 标记的 `V → VT` 转置桥时，让 Producer WG0 一边用 TMA 拉取下一轮原始 `V[k+1]`，一边把当前轮 `V[k]` 做零 Bank 冲突双边向量化转置写入 `VT[k]` 的消费者环形缓冲中——**实现 `TMA(V[k+1]) || Transpose(V[k]) || Consumer_WGMMA(VT[k-1])` 三级并发！**
2. **2-Consumer Split-M 与 Ping-Pong 调度（`num_consumer_groups = 2`）**：
   - 在重 SFU 且 $M \ge 128$ 的算子上，将原本 1 个 8-warp Consumer 拆分为 **2 个独立的 4-warp Consumer Warpgroup**，沿 $M$ 维切分为上下两个 `M/2` 子块，共享同一组由 Producer 广播拉取的 `K`/`V` SMEM 环形缓冲（零重复 TMA 流量！）。
   - 同时合成两种同步形态：**解耦 2-Consumer（`ping_pong = False`）**——两个 Consumer 各自独立推进，零跨 WG 锁步开销；以及 **令牌错峰 Ping-Pong（`ping_pong = True`）**——通过一对跨 WG mbarrier 令牌强制 WG1 做 TC 时 WG2 做 SFU。
3. **跨迭代计算模调度（`cross_iter_compute_overlap = True`）**：
   - 专门针对两阶段链式 `GEMM1 → SFU → GEMM2`（如 FlashAttention），实现 FlashAttention-3 同款的 **WarpGroup 内跨迭代软件流水**：
     ```
     Prologue:  async_wgmma(GEMM1[0] -> acc_s_next)
     Loop k:
       wait_wgmma(1)                    // 仅等 GEMM1[k]，让上一轮 GEMM2[k-1] 继续在 TC 异步运行！
       SFU_1[k] (mask/max/exp2/sum)     // 与 WGMMA(GEMM2[k-1]) 真正跨迭代并行重叠！
       if k > 0: wait_wgmma(0)          // 此时才排空 GEMM2[k-1]，保证 acc_o 写安全
       SFU_2[k] (rescale acc_o, cast P)
       async_wgmma(GEMM2[k] -> acc_o)   // 异步发射 P[k] @ V[k]
       if k+1 < N:
         async_wgmma(GEMM1[k+1] -> acc_s_next) // 提前发射下一迭代 Q @ K[k+1]^T，与 GEMM2[k] 重叠！
     Epilogue:  wait_wgmma(0)
     ```
   - 通过引入双缓冲累加器 `acc_s_next` 与精确定位 `wait_wgmma(1)` / `wait_wgmma(0)`，在不引入跨 WG 锁步令牌的前提下，让单 Consumer（1C）和双 Consumer（2C）内部都能把 TC 与 SFU 吞吐压榨到极致。
4. **Causal Attention 动态循环剥离（`causal_mask_peel = True`）**：
   - 对于下三角因果注意力 `q_base + i >= k * BK + j`，循环总迭代次数本就动态收缩到 `ceil((q_base + BM) / BK)`；在此基础上，LayPipe 精确计算出一个 **CTA 内所有线程完全一致（CTA-uniform）的安全主块边界**：
     $$\text{main\_iters} = \left\lfloor \frac{\max(0,\; q_{\text{base}} + (k_{\text{step}} - BK) + \mathbb{I}[\ge])}{k_{\text{step}}} \right\rfloor$$
   - 对所有满足 `k < main_iters` 的内部完整块，100% 保证无须掩码：直接用统一的分支守卫 `if k >= main_iters:` 跳过全部逐元素比较与选择指令（若掩码与缩放融合在一起，则在 `else` 分支只跑纯无分支缩放）。
   - **为什么用 CTA-uniform 守卫而不是把整个循环裂成两个完全独立的 TMA 循环？** 因为 CTA-uniform 分支在 Warp 内零分歧、仅占极小标量开销，却能**完美保持单一连续的 TMA/cp.async 环形流水线不中断**，同时无缝叠加 1G、WS、2C、Ping-Pong 与跨迭代模调度（`_cm_cp`），而且在 H100 和 A100 上完全通用。

---

## 5. `ptxas`-First 硬件反馈联合调优引擎

### 5.1 为什么采用 `ptxas`-First 而不是纯代价模型或暴力网格搜索？

- **纯静态解析模型不够准**：GPU 性能在寄存器溢出（哪怕 16B local memory spill）和 SM 占有率悬崖处呈**阶跃断崖式跌落**，纯高层 FLOPs/字节解析模型无法提前知道 `ptxas` 最终会分配 168 还是 172 个寄存器。
- **暴力全量 GPU 测速太慢**：跨 Tile × Layout × Pipeline × `setmaxnreg` 配额的组合有上百个，逐一串行编译再上卡测速耗时数分钟。

LayPipe 的解法是 **“解析分层入围 + 确定性并发编译 + `ptxas` 静态账本硬剪枝 + 动态寄存器反馈救援”**：

```mermaid
flowchart TD
    S0["全体合法 JointPlan（Tile × Layout × Pipeline）"] --> S1["1. Roofline 评分 + 深度优先分层入围（按 LayoutFamily × PipelineMode 分桶）"]
    S1 --> S2["2. 确定性波次并发编译（ThreadPoolExecutor, compile_workers）"]
    S2 --> S3["3. 内容哈希 IR 去重 + 解析 ptxas 账本（regs / spill / smem / cta_per_sm）"]
    S3 -->|"spill > 0B"| S4{"WS 模式且有更高 Consumer 寄存器配额？"}
    S4 -->|"是"| S5["动态 setmaxnreg 抬升救援（如 40/232 → 24/240）"]
    S5 --> S3
    S4 -->|"否"| S6["记录该族最小溢出深度 killed_min_stage（剪掉同族更深级数）"]
    S3 -->|"spill == 0B"| S7["上 GPU 实测中位数耗时 + 数值精度校验"]
    S7 -->|"WS 且可冲 2-CTA 占有率"| S8["动态 setmaxnreg 瘦身试探（如 168 reg 解锁 2 CTA/SM）"]
    S8 --> S7
    S7 --> S9["输出全局最优 JointPlan 与完整账本"]
```

### 5.2 四大关键机制设计原因

1. **深度优先分层入围（Depth-First Stratified Shortlist）**：
   - 将候选按 `(LayoutFamily, PipelineMode)` 分桶，桶内优先确保**每个不同的流水线深度（`s=2`、`s=3` 非对称、`s=4` 非对称）至少先各占 1 个名额**，再填满剩余桶配额，最后在各桶间轮询交错排布。
   - **原因**：防止某个高分浅层变体占满全部实测预算，把真正最优的深层非对称或跨迭代模调度挤出搜索预算。
2. **确定性波次并发编译（`compile_workers`）**：
   - 后端底层降级与 `nvcc`/`ptxas` 子进程均可释放 Python GIL 并行执行。调优器按波次（每波最多 `min(compile_workers, 剩余预算)` 个未被剪枝的候选）并发提交编译，但**严格按原 shortlist 顺序串行消费账本、更新剪枝状态与上 GPU 独占测速**。
   - **原因**：在获得 **2.5×–2.85× 冷编译加速**的同时，保证最终测量序列、剪枝决策与 `ir_sha256` 轨迹与单线程 **100% 逐位确定性一致**，且 GPU 测速完全串行零干扰。
3. **`ptxas` 零溢出门控与单调族剪枝（`killed_min_stage`）**：
   - 解析编译产物的真实寄存器数、本地内存 Spill 字节数、静态 SMEM 与 SM 理论占有率。只要某家族在深度 `d` 发生寄存器 Spill，就立即登记 `killed_min_stage[family] = d`——因为更深的流水级数 `d' > d` 只会增加活跃变量，不可能消除溢出，直接整支跳过，连编译都省掉。
   - **固有溢出自适应回退（Inherent-Spill Fallback）**：对于某些物理上必然需要超过 256 寄存器/线程的超宽算子（例如 `D=512` 的 DeepSeek-V3 MLA，仅累加器 `acc_o` 就逼近寄存器天花板），若所有 0-spill 候选全军覆没，调优器自动放宽阈值到 `min_base_spill + tolerance`，从最低 Spill 候选中选出最优解，绝不返回空解。
4. **动态 `setmaxnreg` 双向反馈救援**：
   - **向上救援**：当 WS 方案在默认寄存器配额（如 Producer 40 / Consumer 232）下发生溢出时，自动按硬件合法配额阶梯上调 Consumer 寄存器上限（如 `24 / 240`）重编救活；
   - **向下瘦身解锁 2-CTA**：当某 4-warp WS 方案虽无溢出但寄存器略超 168 导致 SM 仅能驻留 1 个 CTA 时，自动试探收紧配额以冲刺 2 CTA/SM 占有率红利。

---

## 6. 零侵入双后端对齐降级与离线重排

### 6.1 为什么两个后端采取不同的“零侵入控制策略”？

- **TileLang 后端**本身允许在 TIR 层面显式写入 `layout_map`、自定义 `T.Parallel` 循环体、流水线注解（`tl_pipeline_stage` / `tl_pipeline_order`）以及类型化 Warp Specialization 调度原语（`T.WSSchedule`）。因此 LayPipe 直接对输入 `PrimFunc` 做精确的 **TIR-to-TIR 确定性重写**，再用原生 TileLang 编译。
- **Triton 后端**原生的布局推断与软件流水线 Pass 藏在 C++ MLIR 内部，高层 `@triton.jit` 无法指定自定义 GF(2) `SharedLinearLayout`、显式 `mbarrier` 环形缓冲、非对称深度、2-Consumer Split-M 或跨迭代模调度。如果仅靠改几个 `num_stages`/`num_warps` 传给原生 Triton，LayPipe 的核心优化就会被原生 Pass 覆盖甚至无视。
  - **解法**：LayPipe 借助 Triton 官方内置的显式底层方言 **Gluon（`@gluon.jit`）**，将求解出的 `(LayoutPlan, PipelinePlan)` **直接降级为显式指定每一个 SMEM Layout、每一个 Register Layout、每一条 TMA/`cp.async` 指令、每一根 `mbarrier` 与 `warpgroup_mma` 异步等待点**的完整 `@gluon.jit` 内核！这既做到 **0 行 Triton C++ 修改**，又 100% 绕开了原生黑盒布局/流水线 Pass，实现了与 TileLang 的完全对等控制。

### 6.2 TileLang 后端降级流程

1. **代数图重写**：
   - `wgmma_bilinear_dual` / `gemm_transpose_dual`：翻转全局权重形状、翻转片上累加器与操作数形状、删除 `W_s` 临时共享内存壳复制、用 TVM 符号替换重写仿射 Group-Scale 索引（如 `S[(k*BK)//G, bx*BN+j]`）、并把输出转置推迟到循环外尾声。
   - `paired_contraction_k`：在两个 GEMM 之间插入或折叠 $P_K$ 轴置换，并按多 WG 约束强制 `FullRow` 避免跨 WG 拆行。
2. **离线 `PrepackHBM` 与片上 128-bit 读取**：把预打包权重接入 `repack_fns`，在循环内插入 `f2_perm_2d_to_tir_expr` 生成的 128-bit 向量加载（含 `repeat` 因子分块取余 `vi % h_atom` 与高位偏置保留）。
3. **双边向量化 2D SMEM 转置**：自动捕获 8-bit SMEM-to-SMEM 转置循环，降级为对角块 Swizzle + 线程私有微块 `loc[vr, vc]` / `loc_t[vc, vr]` 的三阶段向量读写，把 `paired_contraction_k` 折叠为编译期常量寄存器索引。
4. **Route B1 严格 `layout_map` 锁定**：把 LayPipe 求解的精确 SMEM Swizzle 布局与 GF(2) 逆矩阵 Fragment 布局直接注入根节点 `layout_map`（包含对 `wgmma_a` 外层 `K` 步与 `repeat` 顺序的精确对齐，以及跨架构测试保护：仅当目标与宿主机 MMA ISA 一致时锁定 ISA 专属 Fragment）。
5. **流水线降级**：
   - 先做因果掩码剥离（纯自复制跳过整块，融合缩放生成 SSA 干净的无掩码 `else` 块）；
   - 再应用 Sub-K 切片（配合双缓冲微块与异步 `wgmma`）或多 GEMM 异步 `wgmma` 重叠；
   - 最后按角色数降级为 1-Group `tl_pipeline_stage`/`tl_pipeline_order` 或类型化 `T.WSSchedule`（完整支持非对称深度、动态 `setmaxnreg`、2-Consumer Split-M、Ping-Pong、`producer_transpose` 以及跨迭代模调度 `wait_wgmma(1)`）；对上游 TMA 不支持的亚字节全局缓冲自动安全关闭 TMA/WS 避免底层崩溃。

### 6.3 Triton/Gluon 后端降级流程

1. **统一布局注册表**：按目标架构把每个张量映射到精确的 Gluon 布局——Hopper 使用 `NVMMASharedLayout`、`SharedLinearLayout`（128-bit GF(2) Prepack 专用）、`NVMMADistributedLayout` 与 `DotOperandLayout`；Ampere 使用 `SwizzledSharedLayout`、`BlockedLayout`（128-bit `cp.async` 合并读，亚字节物理 `uint8` 强制按 `max(8, elem_bits)` 保证 16B 宽度）与 `MmaV2` 寄存器布局。
2. **通用亚字节解包发射**：无论是 W4（`pf=2`）还是 W2（`pf=4`）还是任意 GF(2) 字节内基向量，统一按“以字节视图加载 SMEM → 逐槽位掩码移位/类型转换/反量化 → 沿字节内基向量轴逐层 `gl.join` + 轴置换 + `gl.reshape` 还原目标逻辑形状”生成零 `shfl.sync`、满 128b/64b 向量访存的 Gluon 代码。
3. **多模式流水线代码发射器**：
   - **Hopper 1-Group**：支持单深度与背包多深度分组预取、逐缓冲 `last_use` 立即预取、Sub-K 切片、Async WGMMA 与因果掩码剥离。
   - **Hopper WS（1C / 2C / Producer-Prep / Producer-Transpose）**：生成完整显式 `mbarrier` 环形缓冲与 `@gluon.jit` 角色分支，内置 `setmaxnreg`、2-Consumer Split-M 独立/Ping-Pong 调度、Producer-Offload 2D 转置、跨迭代计算模调度（`wait_wgmma(1)` + 双缓冲 `acc_s_next`）、以及因果掩码剥离（`_main_iters`）。
   - **Ampere 1-Group**：基于 `ampere.async_copy` 与 `ampere.mma_v2` 发射零 Hopper 依赖代码，完整支持 FIFO 安全早复槽环形缓冲（`V_early = S - 1`）、双侧 Sub-K、循环内 1D Scale 加载、GF(2) 亚字节 Prepack 解包以及因果掩码剥离（`_main_iters`）。

### 6.4 共享离线 `PrepackHBM` 重排层

双后端共享同一套通用 PyTorch 离线重排生成器和运行时缓存：
- **通用 2D GF(2) 瓦片重排**：按 $P_{\text{strip}}$ 生成查找表 LUT，在任意 `(..., N, K)` 权重上按 `(H, W)` 条带独立并行重排，支持可选前置转置、以及亚字节透明解包→重排→末维重打包。
- **1D 轴向重排**：服务于 `paired_contraction_k` 静态权重（如 MLA 的 `VT`）。
- **亚字节安全纯转置重排**：即使不走 GF(2) 块内重排，亚字节权重做 2D 转置时也会先解包末维、逻辑转置后再重打包末维，严格维持底层的末维打包 ABI。

---

## 7. 端到端全流程实例推演

通过四个代表性算子，可以直观看到 LayPipe 如何把 Layout、Pipeline、调优与双后端串成闭环：

### 实例 1：Marlin W4A16 Group-Wise (`g=128`) 量化 GEMM
1. **前端提取**：识别 `Wq` 为 `uint4` 静态权重（亚字节 `pf=2`），`S[(k*BK)//G, n]` 为循环内 1D 组级 Scale（活跃形状 `(BN,)`），`dequant` 为 `cast + elem`。
2. **Layout 求解**：`W_f` 在 Hopper WGMMA 右操作数寄存器中触发存储域冲突 → 轴等变定律自动应用 **双线性对偶（$C^T = W^T X^T$）**，把 `W_f` 合法放到左操作数寄存器并删除 `W_s` 共享内存壳；同时对 `Wq` 反求 128-bit GF(2) 瓦片内置换矩阵 $P_{\text{tile}}$，导出通用亚字节字节投影与离线 `PrepackHBM` 契约；1D Scale 保留在寄存器随广播投影自动对齐。
3. **Pipeline 合成与调优**：探测到寄存器内反量化链 → 合成 1G（含逐缓冲 `last_use` 与背包深度）、WS（含 Sub-K `k_sub=2`）候选；调优器通过并发编译与 `ptxas` 零溢出门控自动选出最优配置（`lds128` 满向量读、`shfl=0`、`spill=0`）。

### 实例 2：FP8 FlashAttention `V:(S,D)`（动态非转置 `V`）
1. **前端提取**：识别 `Q, K, V` 为动态 FP8 输入（不可 `PrepackHBM`），两阶段 `QK → Softmax → PV`。
2. **Layout 求解**：`P = cast(acc_s)` 在 $K$ 维与 FP8 WGMMA-A 存在步幅差异 → 轴等变定律触发 **`paired_contraction_k`** 把 $P_K$ 推向 `V`；同时 `V` 处于 row-major 需转置为 K-major 喂给 `PV` 右操作数 → 生成带 `16×4` 双边向量微块与 **`is_m_independent_bridge`** 标记的 Mech 3 契约，并把 $P_K$ 折叠进微块转置常量索引表（0 运行时开销）。
3. **Pipeline 合成与调优**：`SchedGraph` 探测到 `has_heavy_sfu` + `producer_transpose_edges` + `can_split_m_2cons` + `can_cross_iter_compute_overlap` → 自动合成 **`ws_pt_d3_1v_2c_cm`**（Producer WG0 重叠 TMA(`V[k+1]`) 与 2D 向量化转置 `V[k]→VT[k]`，两个 4-warp Consumer WG 各自并行推进 `GEMM1[k+1] || SFU[k] || GEMM2[k]`）。最终在 H100 上达到手写 FA3 3.0 FP8 的 **94%**，领先原生 Triton **2.48×**、原生 TileLang **5.29×**。

### 实例 3：FP16 Causal FlashAttention-3
1. **前端提取**：识别动态循环上界 `(pid_m + 1) * BM` 与下三角掩码 `offs_m >= offs_n`（含 TileLang 融合缩放写法）。
2. **Layout 求解**：保持 `Q, K, V` 全 TMA Swizzle 与 `P` 纯寄存器 RS-WGMMA（零 `mech3` 桥）。
3. **Pipeline 合成与调优**：双后端从同一个核心合成器获得 **100% 相同的 19 种方案标签**，自动启用 **`_cm_cp`**（2-Consumer Split-M + 跨迭代模调度 + CTA-uniform `_main_iters` 主块掩码剥离），并经动态 `setmaxnreg` 配额选择锁定零溢出最优解。

### 实例 4：DeepSeek-V3 FP8 MLA（`D=512, D_pe=64`）
1. **前端提取**：识别循环内三个异构大小输入 `K`（32KB）、`VT`（32KB）、`Kpe`（4KB）及 `Q@K + Qpe@Kpe` 双 GEMM。
2. **Layout 求解**：`VT` 静态权重经 `paired_contraction_k` + 离线 1D 轴重排零代价对齐，`K` / `Kpe` 走 TMA Swizzle。
3. **Pipeline 合成与调优**：`SchedGraph` 精准核算 `Q_s`（32KB）与 FP16 `O_s`（64KB）不可完全复用的 SMEM 峰值，**悬崖约束背包求解器**自动解出非对称深度（如 `V_K=2, V_VT=3, V_Kpe=4`），`ptxas` 遇到宽累加器固有溢出时自动启用自适应回退，最终性能超越 FlashInfer BatchMLA **1.56×**。

---

## 8. 系统边界与设计取舍

清晰界定系统边界是 LayPipe 保持简洁与理论完备的关键：

- **LayPipe 核心覆盖的范畴**：单 CTA 内部的全局代数布局推理与冲突消除（含离线静态权重重排、亚字节通用映射、8 倍数外层 `repeat` 因子）、由布局契约条件化驱动的 CTA 内异步流水线合成（含背包非对称深度、Ampere 早复槽环、2-Consumer Split-M / Ping-Pong、Producer 数据/转置卸载、Sub-K、Async WGMMA、跨迭代计算模调度与因果掩码剥离）、以及 `ptxas` 硬件反馈引导的联合调优与双后端零侵入降级。
- **有意留在边界之外的正交层面**：
  - **图级算子融合决策**（如超大 Batch 下把量化 GEMM 拆成独立反量化 + cuBLAS 还是融合为单核，属于上层图编译器决策）；
  - **跨 CTA 的 Grid 级调度**（如 Persistent CTA 动态任务窃取、Causal 反向负载均衡、2-CTA Cluster TMA Multicast）；
  - **ISA/SASS 级微指令近似与位技巧**（如手写 LOP3 魔数偏置反量化、FP8 低精度周期晋升 `fast_accum`）。

这些层面与 LayPipe 的单 CTA Layout + Pipeline 求解完全正交，可以作为未来独立的上下游扩展无缝叠加，而不会破坏现有核心的数学统一性与双后端零侵入特性。
