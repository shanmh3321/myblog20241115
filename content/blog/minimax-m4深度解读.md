+++
title = "MiniMax-M4 深度解读：一份\"算力受限条件下的系统优化教科书\""
date = 2026-12-12
+++

> 论文：*MiniMax-M4: Scaling Model Intelligence Under Compute Constraints*
> 规格：2.74T 总参数 / 66B 激活参数 / 1M 上下文 / 原生多模态 MoE
> 一句话总结：**这不是一篇"我们又训了个更大的模型"的论文，而是一篇"在给定算力与硬件异构性的前提下，如何把 FLOPs、字节、瓦特三种资源同时压到极限"的工程总纲。**

---

## 0. 为什么这篇论文值得逐行读

大多数模型技术报告的结构是：架构 → 数据 → 训练 → 评测。M4 报告也是这个结构，但它的**权重分配完全不同**：架构 7 页、训练与推理基础设施 15 页、后训练（含 RL 基础设施）30 页。真正的贡献密度集中在第 3 章和第 6.4 节。

它想解决的问题可以写成一句目标函数：

```
最大化  Intelligence / (可用算力 × 时间)
s.t.  硬件异构（含非 NVIDIA 加速器）、HBM 容量不足、功率墙、故障率随规模上升
```

围绕这个目标，论文做了四个层次的"资源再分配"，且每一层都有可验证的数字：

| 层次 | 瓶颈 | 手段 | 量化收益 |
|---|---|---|---|
| 模型架构 | KV 容量 + 注意力算术强度 | MSA2（共享 KV MQA + 细粒度块稀疏 + 压缩索引 + 索引前瞻） | 训练 BF16 前向 **3.98×**、反向 **1.54×**；推理 FP8 prefill **4.48×**、decode **8.00×**（相对 MSA） |
| 存储层级 | 长会话 KV 装不进 HBM | MFlashKV：KV 直接放 SSD + 前瞻预取 | 上下文可超出 HBM 容量而不牺牲延迟 |
| 训练系统 | 流水线气泡、通信、故障停机 | combined-1F1B、UltraEP 异步副本、MagiSparse、KL 预取、三级视觉负载均衡、Agent 化 RCA | MFU/ETTR 是显式优化目标 |
| 推理系统 | 功率墙、小 batch 权重访存 | 功率感知调度、AFD、Fast MegaEngine 常驻 megakernel、专用 indexer 卡 | prefill 延迟 −6%（一半来自下游升频）、单请求 100 tps @ 1589 tps/chip |

后训练再叠一层算力经济学：**RL 只花了预训练算力预算的 21%**（mid-training 20%），却拿到了"未见饱和"的曲线。

---

## 1. 先做算术：M4 真正的成本结构在哪里

任何一个"极致利用"的故事都必须先把账算清楚。用论文给的参数做量级推演（以下为本文推算，论文未直接给出）：

**激活参数视角的单 token 计算量**

```
C_forward ≈ 6 × N_active = 6 × 66e9 ≈ 396 GFLOPs / token
```

对比 2.74T 稠密模型（16.4 TFLOPs/token），MoE 结构带来约 **41×** 的计算节省。这是它能"以 2.74T 之身跑在 Ascend 950DT 上"的第一层原因——但只是第一层。

**KV 缓存视角的单 token 存量**

MSA2 的 Main Branch 用 MQA：128 个 query head 共享 **1 个** KV head，每层每 token 只缓存一个 `d=256` 的共享向量（K 与 V 复用同一张量）。

```
68 层 × 256 维 × 1 byte(FP8) ≈ 17.4 KB / token
```

这有多小？传统 MHA（128 KV head）在同等维度下是它的 128 倍；即便对比 DeepSeek 风格 MLA，也是数倍到十数倍的差距。**1M token 全量历史 ≈ 17.4 GB**。

**decode 视角的单 token 访存**

```
权重：66B active × 0.5 byte (FP4) ≈ 33 GB / step（batch 内可摊销）
KV  ：68 层 × 2048 选中 token × 256 B ≈ 35.6 MB / token
```

结论非常关键，也是全篇的隐藏主线：

> **在 2.74T/66B 这个尺度上，decode 是"权重访存绑定"的。KV 读取量比权重读取量小三个数量级。**

所以 MSA2 的目标不是"省带宽"，而是：
1. **省容量**（容量决定并发数 → 决定吞吐与单位成本）；
2. **把注意力这一步的算术强度拉高**，让它在 roofline 上不再是一个"内存绑定的小算子"，否则它会在 pipeline 里变成无法与 MoE 交叠的串行尾巴。

这就是为什么论文说"选择更少的 token 并不必然让稀疏注意力更快"——它把稀疏注意力的性能问题正确地归因为**算术强度、MMA tile 利用率、padding/masking 开销**，而不是"FLOPs 太多"。

---

## 2. MSA2：把架构当作 roofline 的函数来解

第 2.1 节给了四个架构改进，第 3.1 节给了它们对应的 roofline 推导。**这是全文技术密度最高的部分，也是最容易被读者跳过的部分。** 逐个讲透：

### 2.1 Q/KV 头比 = 128：一个"为了 MMA tile 形状"而设的超参

设 N 个 query head 共享 1 个 KV head，比例为 r = N_q/N_kv。前向两个矩阵乘的 FLOPs 与访存：

```
FLOPs_MMA = 2·r·N·d_q·d + 2·r·N·d·d_v = 2·r·N·d·(d_q + d_v)
IO        = N·(m_q + m_o) + r·N·m_kv          (选中 KV 数据在 r 个 query head 间复用)
=> FLOPs/IO ≈ 2r(d_q+d_v) / m_kv
```

**算术强度对 r 线性增长。** 更妙的是第二重收益：把 128 个 query head 排在 score 矩阵的行方向上，行维天然足够大，**不需要 padding 就能填满 MMA tile**。论文原文说得很直白："with too few query heads per KV head, this dimension may require padding to meet MMA shape requirements."

换句话说，r=128 同时解决三件事：
- KV 复用率（带宽）
- MMA tile 利用率（算力）
- softmax/SFU 开销被更多矩阵乘摊薄

而 r=1 的另一面是**反向传播的梯度通信量下降一个数量级**：128 个 head 共享同一份 KV，global gradient accumulation 的流量直接除以 128。

### 2.2 head dim = 256：为了"喂饱 MMA，饿死 SFU"

这一条是全篇最精细的定量论证。现代 GPU 上矩阵单元吞吐的增长速度远快于 SFU（指数运算）。于是：

```
n_exp = N·h·S                       (指数运算次数，随序列长度线性)
FLOPs_MMA / n_exp = 2(d_q + d_v)     (每个指数背后有多少矩阵乘)
```

**head dim 越大，每个 score 背后的矩阵乘越多，softmax 的相对成本越低。** 但 d 不能无限大：反向传播需要同时驻留操作数、中间结果、梯度累加器，d 增大会挤压片上缓冲，逼出更小的 compute tile，反而降低复用率与 MMA 吞吐。

结论：d=256 是"MMA/SFU 平衡"与"反向大 tile 可驻留"的交叉点。作者把这种取参方式称为 co-design——**参数不是搜出来的，是解出来的。**

### 2.3 共享 K/V 张量：把反向的 atomic 流量砍到 1/2

这段推导是全文最"硬核"的一处，值得完整复述。

反向传播有两种遍历顺序：

- **Q-outer / KV-inner**：一个 workgroup 处理"同一位置的、共享 KV head 的 r 个 query head"，K/V 与 dO 在片上复用，dQ 在片上累加（写一次）。代价：不同 query tile 对同一 KV 位置的梯度贡献必须**全局原子累加**。
- **KV-outer / Q-inner**：以一个逻辑 KV block 为任务，K/V/dK/dV 全部本地复用本地归约；代价：每个选中 block 都要**重读** Q 和 dO，且 dQ 需跨 block 全局累加。

在同一选中 token 预算下，两者的重复读比例为：

```
IO_read-route / IO_re-read-outer = (r − 1) / r     →   r 越大，Q-outer 越占优
```

r=128 且 block 只有 16 token 时，Q-outer 完胜。但它留下一个尾巴：

```
单独 K/V 的 atomic 流量 ≈ 8·r·N·(d + d_v)
```

作者的对策堪称"一个数据布局改动换一半通信"：**让 K 和 V 共用同一块底层张量**，kernel 在片上先把 dK、dV 两份梯度合并，再发出**一次**原子累加：

```
atomic 流量 ≈ 8·r·N·d      →  降为原来的 d/(d+d_v)
```

这就是论文里"shared KV"最有价值的隐藏收益——它表面上是省容量，实质上是**省反向的原子带宽与争用**。

### 2.4 block = 16：不是为了精度，是为了 4 KiB 页对齐

MSA 用 block=128、k=16（约 2048 token 预算）；MSA2 反过来用 **block=16、k=128**，选择粒度细 8 倍，预算仍为 2048 token。

两个理由：

**（a）对齐硬件传输粒度。** 16 token × d=256 × 1 byte(8-bit KV) = **恰好 4096 字节 = 一个 SSD page**。论文明确写着"eliminating read amplification"。这一条是 MFlashKV 能成立的前提：**如果 block 不对齐页，SSD offload 的收益会被读放大吃掉。**

**（b）TopK 的工程化。** 1M 上下文 / 16 = 65,536 个候选，block ID 恰好 16 bit；score 用 FP16 的保序 16-bit 编码，与 block ID 打包进一个 32-bit key，于是"比较分数"和"携带 ID"变成一次原生 32-bit 比较 + subgroup 归约。**TopK 从两次数据流变成一次数据流。**

同时明确拒绝了 token 级选择（block=1）：候选池爆炸、索引位宽变大、内存碎片化，跨 HBM/SSD 的连续段假设失效。

> **一条可迁移的原则：稀疏注意力的 block size 不是一个"精度超参"，它是"存储层级 + ISA 位宽 + MMA tile"三者的公约数。**

### 2.5 rotary-free values：一个被低精度放大的正确性问题

这段很短但信息量极大。Main Branch 的 value 只取 256 维中的**非旋转 192 维**（`c = [c_rot; c_non-rot]`）。为什么不像 DeepSeek-V4 那样用 VO-RoPE 在输出端反向旋转抵消位置信息？

作者的论证是**数值层面的**：反向旋转的抵消只在精确算术下成立。当中间表示以 BF16/FP8 存储时，旋转对内部的 outlier 通道造成不可逆的舍入误差，在自注意力位置（q=k，即 trailing token 的 value 梯度）上相对误差尤其严重。

所以正确做法是**根本不做第二次旋转**——用 192 维非旋转 value 换取零逆旋转，同时保留完整的 256 维 key，不增加共享 KV 占用。

> 这是"低精度全栈"反向塑造模型架构的典型案例：**一个在高精度下无害的数学技巧，在 FP8/BF16 全链路里会变成一个 bug。**

### 2.6 索引前瞻（lookahead）：把"依赖"变成"调度窗口"

这是 MSA2 与所有 DSA 类方法的**结构性差异**，也是整篇论文最优雅的设计。

标准稀疏注意力里，第 ℓ 层的 block 选择依赖第 ℓ 层的输入 → 选择 → 取 KV → 注意力，是一条纯串行链，无法与任何东西交叠。

MSA2 让第 ℓ 层的 Index Branch 去看第 ℓ−2 层的残差流（**MoE 之前**的状态）：

```
x_ℓ = RMSNorm_{ℓ-2}(u_{ℓ-2})     (u = 第 ℓ-2 层 attention 之后、MoE 之前的残差)
```

但第 ℓ 层**仍然用自己的 indexer 参数、自己的 norm、自己的 query**，只是"输入提前了两层"。于是关键收益出现：

```
调度窗口 = 2 个 MoE block + 1 个 attention block
```

在这段时间里可以完成：
- indexer 打分与前缀和（与 expert-parallel 的 dispatch/combine 通信重叠）
- 从 host memory / SSD **异步预取**选中的 KV block（与计算重叠）

代价也很清楚，论文诚实地列了出来：前 2 层没有前瞻、必须走关键路径；并且 selection 用的是**代理状态**（可能已经过时两层）而非精确的当前状态。这是一个用极小的选择质量损失，换取整条链路的可流水化——**用 2 层的语义近似，买下整个系统的重叠能力。**

### 2.7 效果

Figure 6 给出的相对 kernel 吞吐（相对 MSA=1×，只计注意力 kernel 本身）：

| 工作负载 | MSA2 相对 MSA |
|---|---|
| BF16 前向（训练） | **3.98×** |
| BF16 反向（训练） | 1.54× |
| FP8 prefill（推理） | **4.48×** |
| FP8 decode（推理） | **8.00×** |

反向只有 1.54× 是完全合理的：反向无法像前向那样"只算选中的 2048 个 token"，它需要重算概率、需要原子累加 KV 梯度。**这也解释了为什么共享 KV 张量的 atomic 优化是必需品而不是锦上添花。**

---

## 3. MFlashKV：把 KV 踢出 HBM，但让延迟不变

### 3.1 问题为什么会出现

按 17.4 KB/token 算，单个 1M 会话只有 17 GB。但工程现实是：
- 多轮 agent 会话必须**保留完整历史**（因为下一轮的稀疏选择可能落到任何历史 block，不能像滑窗那样丢弃）；
- 权重在 FP4 下约 1.37 TB，本身就吃掉超级节点的大部分 HBM；
- 并发会话数 × 历史长度 的乘积增长远快于 HBM 容量增长。

于是冷历史必须外置。但"外置"在常规实现里等于"延迟灾难"，因为取数在关键路径上。

### 3.2 三件事组合起来才成立

1. **页对齐的 KV 布局**（第 2.4 节）：16 token × 256 dim × 1B = 4 KiB，读一次就是一次页读，无读放大。
2. **前瞻 indexer 提供的提前量**：选择在第 ℓ−2 层就产生，取数有 2 个 MoE + 1 个 attention 的时间。
3. **GPU 驱动的异步 I/O**：拆成两个 kernel——
   - *submission kernel*：发出计划内的读，**然后返回**（不允许常驻的 I/O polling kernel 占着 SM）；
   - *completion kernel*：在注意力消费之前校验完成、建立数据可见性。

配合 planner 做三件事：按 query 位置**去重**选择、解析 cache hit、为缺失 block 预**留** HBM slot；prefill 期的选择用于**预热** decode 缓存。

> 这是"用软件前瞻换取存储层级扩展"的标准范式：**把容量问题转换成调度问题。**

---

## 4. 训练侧：把气泡、通信、停机都折算成算力损失

第 3.2 节的每一个设计都在回答同一个问题：**在一个 2.74T 模型的大规模训练里，实际浪费掉的算力在哪里？**

### 4.1 流水线：combined-1F1B + 交错 VPP

配置：PP=4、VPP=2、8 个 micro-batch。前向与反向在**同一时间窗口内并发**，ViT 被完全解耦：

- ViT 在**所有 rank 上复制**，其前向在 LLM 前向-反向调度开始前处理全局 batch 的所有视觉输入；
- LLM 调度结束后，**重算 ViT 激活**再跑 ViT 反向；
- ViT 计算与 LLM 的**参数 all-gather、梯度 reduce** 重叠。

### 4.2 为什么**不**用 activation offloading

这条决策非常能说明作者的取舍标准：

> "我们使用 selective recomputation 而不是 activation offloading，因为 host-device 传输会与基于 RDMA 的 MoE token dispatch/combine **争抢同一份互联带宽和内存带宽**。"

也就是说：**省显存的手段本身要花带宽，而带宽正是 MoE 训练最稀缺的资源。** 同样的逻辑也解释了为什么要在用完立刻释放 MoE 激活、FC1 输出、EP 通信缓冲、permutation 梯度——峰值显存是靠"生命周期管理"压下来的，不是靠搬走。

### 4.3 UltraEP：把"副本"从关键路径上摘掉

UltraEP 原本的设计有两个致命点，都与 1F1B 重叠冲突：
- dispatch 要等副本权重就绪 → **dispatch 变成了隐式屏障**；
- 计算 kernel 必须在下一层 MoE 开始前归约完副本梯度。

重设计：

| 原问题 | 解法 |
|---|---|
| dispatch 等权重 | 副本权重**只在 expert GEMM 前需要**，因此在配对的 attention 前向期间发送，GEMM 前才 wait；用 per-peer release/acquire 协议确认传输完成（不再靠 dispatch 充当屏障） |
| 副本梯度归约抢算力 | 走 GPU **DMA copy engine** 批量传输，与异步 bulk-copy unit 驱动的本地归约流水化，把算力留给重叠中的 attention 反向 |
| 长尾延迟 | 移除"副本清空缓冲前的跨 rank 等待"——这是长尾的主要来源 |

> 关键词：**通信不该占用计算单元，能用 copy engine 的事不要用 SM 做。**

### 4.4 MagiSparse + KL 反向预取：跨分支依赖挖掘

MSA2 有 Index / Main 两个分支，二者存在"计算阶段不依赖远端历史"的空隙，正好用来重叠通信：

- 前向：index 交换 ∥ main 分支投影；main KV 交换 ∥ indexer 打分 + TopK
- 反向：一个分支的历史交换/梯度归约 ∥ 另一个分支的反向计算

更关键的是 **KL 反向预取**：indexer 的 KL 反向**只依赖前向张量和已保存的统计量**，不依赖下游注意力梯度。所以它可以在 **MoE dispatch-backward 之前**执行：

```
无预取：MLP fwd → 等 MoE → 重算+注意力反向          （大量暴露的 wait）
有预取：MLP fwd ∥ (K/V 交换) → 稀疏重放+KL 反向 ∥ MoE dispatch bwd → 注意力反向
```

Figure 10 用 "dashed gray = exposed wait" 明确标注了被消除的等待。**这是"把不依赖的算子提前，用语义分析换重叠率"的范本。**

### 4.5 视觉编码器的三级负载均衡

即使 ViT 与 LLM 解耦，ViT 内部的不均衡仍会拖累端到端。三级从粗到细、可独立开关：

1. **DP 级**：不按 global batch 位置绑样本，而是**加载前**按预估 ViT 成本预分配样本到 DP rank，只交换 per-sample 元数据；可选 step 轮转 + 跨节点 tie-break，避免大图永远落在 rank 0。
2. **Image 级**：样本内分辨率差异大时，用 min-heap LPT 把**单张图**从过载 rank 迁到空闲 rank，成本模型对 patch 数**二次**（反映注意力计算）。
3. **Token 级**：单张超高分辨率图/长视频仍可能独占，用**虚拟 CP 组**每轮评估 token 负载与尾部严重度，仅当 `max/mean > 1.5` 时才启用 ViT-CP，且只对 transformer block 沿 token 切分，并相应缩放复制权重的梯度。

> 精妙之处：**不做"永远开着"的静态 CP**，而是阈值触发的弹性 CP。静态 CP 在负载均衡时纯属额外通信开销。

### 4.6 故障：把停机时间写成可优化的公式

论文直接给出损失分解：

```
T_lost = T_detect + T_diagnose + T_restart + T_reload
```

前两项靠 **Agent 驱动的根因分析**压缩，后两项靠**快速恢复**压缩。三层遥测（硬件 / 中间件 / 应用）之上，核心工具是 **MGraph**：

- 把运行期延迟映射到**全 rank 执行依赖图**，结构相同的 rank 共享图模板（全集群快速分析）；
- 用**关键路径分析 + what-if 回放**（把可疑算子延迟重置为健康基线，估计可回收的 step 时间）定位根因算子与根因 rank。

这解决了同步训练里最反直觉的一件事：**一块降频的 GPU 会让所有依赖它的 rank 一起变慢，于是"等待者"看起来才是慢的。** 没有依赖图，你只会不断修受害者。

恢复侧：C++ 扩展预编译进镜像、Triton kernel 与 autotune 结果共享缓存、数据集索引每节点只取一次、checkpoint 预取进 page cache、启动 warm-up 预热集合通信与 JIT。

Checkpoint 走异步：训练只在"参数与优化器状态拷进 pinned /dev/shm"时暂停，随后把 buffer 引用交给后台 worker——**刻意避开可扩展分配器段下的跨进程 GPU 内存共享**。这些 buffer 同时兼作节点本地内存级 checkpoint tier，异步落盘。

> 这套东西的直接产出是 **ETTR（Effective Training Time Ratio）**——一个比 MFU 更诚实的指标：它把"你买了但没在算的小时数"也算进去了。

---

## 5. 推理侧：功率墙是新的 roofline（全文最反直觉的一节）

第 3.3.4 节值得单独拿出来讲，因为它推翻了一个行业默认假设。

### 5.1 现象

当 3.1 与 3.3.3 的设计把访存停顿和流水线气泡都消掉之后，**持续 prefill 会先撞到功率墙，而不是算力墙**。此时：

> "孤立算子的延迟不再能可加地预测端到端延迟。"

观测：compute 密集的 QKV / output projection 从第一层起就运行在受限频率上；而中等强度的 MSA2 注意力与 MoE grouped GEMM **从接近标称 boost 频率开始，随后逐层变慢**。

原因被归到两套硬件功率管理时间尺度的耦合：一个快速保护机制限制瞬时高功率下的频率，一个较慢的自适应控制基于多个观测窗口的累计功耗调整频率。而**频率状态是跨计算资源共享的**——于是高功耗的 projection 给后续的 attention / MoE 留下了一个"低频率遗产"。

### 5.2 决定性实验

把 projection 替换成**时长匹配的占位算子**（持续张量计算 + 访存，但保持在有效功率约束之下），**不做任何其他改动**：

- 下游未修改的算子加速约 **10%**；
- **这个收益超过了直接把 projection 整个删掉。**

> **给一个 kernel 塑形功率，比删掉它的工作更有利于它的后继者。**

也就是说，一个算子的真实成本 = 它自己的时间 + **它留给后续算子的频率外部性**。

### 5.3 由此推出的三条编程原则

**(a) 接受硬件降频，而不是规避它。**
动态功率 `P_dyn ∝ C·V²·f`，在考虑的电压-频率区间内有效指数 α > 2，故

```
E_op = P_dyn / f ∝ f^(α−1)
```

降频是**降低功耗需求的高效手段**。实测中，限制活跃计算资源或串行化流水线虽能避免撞墙，却使受限算子自身延迟上升 **60%~150%**——比降频差得多。

**(b) 面向能耗而非延迟做 kernel 调优。**
对于"频率不敏感、受功率约束"的 projection，不去追单算子最快，而是**在固定算术工作量下最小化 E_op**：tile 顺序、数据布局变换、协作式数据复用，减少 off-chip 访存与 cache 访问。降低 attention output projection 的访存与能耗后，**多层 prefill 延迟降低近 6%，其中一半以上来自下游算子变快。**

**(c) 流水线级功率预算与评测方法论。**
当通信在关键路径上时，**刻意降低并发计算流的资源利用率**，以保住关键路径的频率余量。评测上：候选 kernel 必须按全阶段/端到端评估，用 **ABBA 交错**抵消热漂移与频率历史漂移，并按**实测运行频率**做 profiling——"本地中性甚至略慢"的 kernel，只要下游频率恢复的收益更大，就应当采纳。

> **这一节的方法论价值超过它的结论价值。** 它意味着：在功率受限的推理集群里，kernel 基准测试的传统做法（孤立、warm-cache、取最快）系统性地给出错误答案。

---

## 6. 小 batch 的极限：Fast MegaEngine

聚合吞吐（AFD、continuous batching）解决的是"每芯片多少 token"；单请求低延迟解决的是"每个用户多少 tps"。M4 两条腿都做。

### 6.1 结构

- **8 路张量并行**切分权重流量；
- 整个 decode step 是**一条常驻 kernel 链**：每层每 GPU 两个 persistent kernel（attention 侧 + MoE 侧），网格 = 每 CU 一个 workgroup；
- workgroup 内部分工：**consumer 线程组**驱动 MMA，**producer 线程组**用异步 bulk-copy 把权重页与 KV 行推进 barrier ring。

### 6.2 通信的实现细节（这里藏着大量工程价值）

- TP 的 all-reduce 折叠进 kernel：output projection 的 reduce-scatter、MoE 输出的 all-gather，都是把 **16 字节、带 epoch tag 的记录直接 push 进对端 arena**（一张映射进所有 GPU 地址空间的缓冲）；
- 接收 workgroup 只 poll 自己需要的 tag，**数据和 tag 用一次 single-copy-atomic load 一起读**；
- **不用 grid barrier，不用集合通信库，没有任何一步与 host 同步。**

性能账：68 层 = **136 个 kernel（indexer rank 上 137 个）**，构成一条"早依赖启动"的链——kernel 的 consumer 线程在**触发后继之前**才等待前驱网格，而不是在 kernel 入口等；于是先完成的 workgroup 在前驱排空时就已把 CU 交给下一个 kernel。整个 step 重放为**两张捕获好的执行图，中间无 host 工作**。

### 6.3 专用 indexer rank

8 卡中拿 1 卡专门跑 Index Branch：rank0 持有全部 68 层的 index 投影与压缩索引缓存，只服务 index head；其余卡分担 Main Branch 的 128 个 query head。

```
rank0 在第 ℓ 层 kernel 内计算第 ℓ+1 层的 index（输入 u_{ℓ-1} 在 ℓ-1 层 MoE 结束即确定）
 → top-128 在"没有 routed expert 工作"的 MoE workgroup 上执行
 → block ID 作为记录 push 进第 ℓ+1 层 attention rank 的 arena
 → 第 ℓ+1 层 attention 的 producer 组发现 ID 已发布，直接预取恰好 2048 个 token
```

前两层仍在关键路径上选择，第 2 层之后索引选择基本完全被 Main Branch 注意力掩盖。**这是"前瞻 = 换核"的极致版本：不看前瞻，多卡方案根本无从谈起。**

---

## 7. AFD 与 EP 宽度：用算术强度公式选出"甜点"

第 3.3.3 节把一个系统配置问题变成了可解析的公式。这是本文最值得抄走的一段推导。

### 7.1 单个 routed expert 的算术强度

`d=7168`、`d_ff=5120`、FP4（4 bit，含 scale 元数据）。处理 `x` 个 token：

```
FLOPs ≈ 6·x·d·d_ff          权重字节 ≈ 34·d·d_ff/... （FP4 下）
激活流量 a(x) = x·(4 + 24 + 2) 字节   (FP4 FC1 输入 + FP4 中间写/读 + BF16 FC2 输出)

I_FFN(x) = 6x/(34 + x) → 渐近 I_max = 6；半饱和点 x_1/2 = 34 tokens
```

含义：**x 远小于 34 时完全被权重读绑定；x 增大到几十个 token 才进入计算绑定区。** 换句话说，decode 的 expert 需要**攒够 batch** 才有意义。

### 7.2 三条攒 batch 的路，为什么只选 AFD

| 路径 | 手段 | 问题 |
|---|---|---|
| 增大单 rank 并发 c_o | 更多请求 | 受延迟 SLO 约束 |
| 增大 EP 宽度 E | 聚合更多 rank 的 token | 通信 fan-out 上升，dispatch/combine 成为瓶颈 |
| **AFD** | 把多个 attention rank 的 token 聚进**固定宽度**的 FFN 组 | attention 侧 batch 不变、EP 组不扩宽 |

```
x_AFD ≈ (m · k · w) / (12 · ...)     (m = 每 attention rank 的 micro-batch 请求数，w = attention rank 数)
```

### 7.3 EP16 为什么是甜点（Figure 12）

- EP8：FFN 权重读时间翻倍 → 每层延迟上升 → decode TPS 受限；
- **EP32：每个 expert 的"有用 token 批量"并不比 EP16 更大，但 FFN–combine 的交叉时间几乎减半**；
- 交叉点提前意味着 FFN 阶段更快，那么 attention 阶段也必须同步变快，否则 attention 成为新瓶颈；而缩短 attention 时间需要更小的 per-rank micro-batch，这会把 attention 推到其高效饱和区**以下**，反而降低 GPU 利用率和端到端吞吐。

> **EP16 不是"平衡"的结果，是"两端都不可再让"的结果。** 这类"最小可行宽度"的论证在工程上极其有用。

### 7.4 四项协同优化（缺一不可）

1. **跨 micro-batch 的 shared-expert 融合**：shared expert 输出要等 routed dispatch→FFN→combine 完成才被消费，因此多个 micro-batch 的 shared-expert 输入可以合成一个 GEMM，摊销权重读；
2. **小 batch MSA2 kernel + INT8 combine**：combine 流量减半；
3. **两级均衡**：粗粒度按容量配比 attention/FFN，运行时在 FFN 的"扁平内存绑定区"内调 micro-batch 数与大小；
4. **EP16 组宽**（见上）。

---

## 8. RL 的算力经济学：scale-out-then-scale-in

第 6 章的核心不是算法，而是**"如何把 RL 算力花得不浪费"**。

### 8.1 结构

```
Scale Out：28 个领域专家 RL 并行训练（7+ 领域：Coding 9、Terminal&Agent 6、Computer Use 4、Design 2、Science 2、Cyber 1、Finance 2、其他 2）
Scale In ：MOPD（multi-teacher on-policy distillation）合并为单一模型
```

总账：**mid-training 20%、RL 21% 的预训练算力预算**，且曲线未见饱和。

### 8.2 MOPD 为什么"便宜"

MOPD 用 **sampled-token supervision**：student 自己 rollout，**frozen teacher 只对同一批 sampled token 在同一上下文下打分**，用 log-prob 差作为稠密 token 级信号。

省在两处，都很关键：
1. **不需要 expert rollout** —— 否则每个专家都要一套独立的环境集群（这是 RL 成本的大头）；
2. **不需要物化或传输 vocab 大小的专家分布** —— 只传一个标量 log-prob。

因此专家的成本从"生成"降级为"批量 prefill 打分"，可以直接跑在 Forge 上。

### 8.3 Forge：把 RL 的四种浪费逐一消除

**(a) 浪费一：进程内角色错配。** Rollout 与 Trainer **共享同一加速器池**，RL Scheduler 按迭代阶段动态切换节点角色；rollout 内部 EPD 分离（Encode / Prefill / Decode），P/D 支持**在线原地热切换**。

**(b) 浪费二：KV 失效导致的全量重算。** 每轮权重更新使上一轮所有 KV 失效，所有轨迹必须在新权重下 **reprefill** 累积上下文。因此迭代一开始**全部 rollout 节点进入 Prefill 角色**以最大化 reprefill 吞吐。

**(c) 浪费三：长尾拖住 FIFO 窗口。** 组合三件事：
- **Unified Trajectory Predictor** 预测工具返回时间 / 剩余轮数 / 剩余 token；
- 提前把 top-k 长尾轨迹路由到 **Fast MegaEngine** 低延迟通道，"从源头压缩长尾"；
- 主池够一个训练 batch 就**立刻转 Trainer**，剩余长尾迁到 fast lane（**直接迁移 KV 上下文，避免 reprefill**，并记录分段 policy 版本与行为 log-prob 做 off-policy 修正）。

效果：**P90 staleness −37%、P99 −68%**，不损 rollout/training 吞吐。

**(d) 浪费四：调度滞后。** 论文有一段精彩的论证——**agentic RL rollout 不是开放世界在线服务**：总并发有界、每个会话的当前轮次/工具调用/累积上下文都被集中跟踪、每次工具调用完成必然确定性地进入下一轮或终止，连模拟用户轮次都是瞬时的。**所以未来推理需求是可计算的**，应当前瞻式调度而不是反应式 autoscaling。

具体：AFlow 维护 **Global Session Table** + 预测器，每 5 秒向 Forge 上报标准化状态；Forge 用在线采集的 prefill/decode profile 表构建前瞻成本模型（显式计入 HBM KV 容量约束与 **P/D 切换本身的成本**），求解 horizon 内最优 P/D 配比，仅当预计吞吐增益超过净收益阈值时才切换；短时尖峰交给队列吸收。

结果：**有效 rollout 吞吐相对固定 P/D 提升 51%，相对反应式滞后切换提升 13%**；原地 P/D 热切换 **5–10 秒**（除权重通信与 reshard 外几乎零额外开销，靠预留虚拟地址 + 按需映射物理显存 + 执行图预捕获实现）。

### 8.4 四个"双向"rollout–training 协同

**(1) Tree-MSA：前缀共享的训练。** Agent 轨迹天然是树（上下文压缩、历史重写、子 agent 调用造成长公共前缀）。按 MSA2 的 **KV block 边界**把同一轨迹的多次调用合并成一棵前缀树，一次算出共享前缀；模型侧用 tree attention 限制每个 token 只看自己分支的祖先路径，再用 position mapping 反合并以计算 per-call loss —— **loss 与梯度严格等价于独立序列训练**。

配套 **capacity-aware packing**：超出行容量 M 时，**main-path-first** 打包（先装最长主路径及其深分叉）而非插入序打包，避免跨行复制深前缀。而且 Tree-MSA 把 CP 的分区依据从"物理位置"改成"**实际可见祖先路径长度**"——在 tree mask 下索引扫描量正比于可见路径，而不是序列位置。

**(2) Rollout-driven EPLB：用 rollout 的真实路由替代历史外推。** 传统 EPLB 只能从历史 step 外推未来负载；而在半异步 RL 中，rollout 记录的 per-token 路由**就是**下一训练 step 的真实负载。

- 训练侧（受优化器状态显存 + 跨节点带宽双重约束，不能大规模动态复制专家）：
  - **跨节点 Expert Shuffle**（每 step 前置，聚合 mini-batch 路由计数，热专家与对端冷专家**连同参数和优化器状态一起迁移**，step 内固定）；
  - **节点内 Expert Duplication**（每层执行时把该层热专家权重经高带宽节点内互联流入对端**每层临时缓冲**，分摊 token 并反向归约梯度，**不增加常驻参数/优化器显存**）。
- Rollout 侧（无优化器状态负担）：**Rollout EPLB** 在权重同步时直接按 step n−1 的路由统计更新跨节点常驻专家映射与冗余副本槽位。

收益：**训练效率 +15%、rollout decode 吞吐 +18%、小 EP 场景 prefill 吞吐 +6%。**

**(3) DSpark + RAR：不让投机解码的收益随 RL 衰减。** 策略持续漂移会让 draft 的接受长度衰减。方案：DSpark 与策略**在线联合训练**（复用 backbone 隐状态，加权辅助损失，每步随权重同步到推理引擎）。

关键洞察在**监督位置的分布**：draft 最常在 target 的**高熵 token 位置**被拒，而这些位置恰好是后续投机块的**起始 anchor**；实际 rollout 的 anchor 在序列上分布**不均匀**。固定 anchor 预算下均匀采样，会把算力浪费在"已经高接受率的低熵位置"。**RAR（Rollout Anchor Replay）**记录 rollout 中真实 anchor 位置，训练时直接从这些位置采样。

效果（Figure 27，coding RL）：冻结 draft 的 EAL 从 4.42 衰减到 4.23；联合训练但不加 RAR **几乎无改善**（说明单纯均匀监督无效）；**联合训练 + RAR 稳定在 4.4–4.6 区间**。

**(4) Shared Vision Encoder。** 朴素多模态 RL 里每张图在 rollout 和 training 各算一次 ViT。当 ViT 与 projector 在 RL 中冻结、且预处理**逐位对齐**时，两次结果完全一致。于是把视觉编码拆到**共享的 Vision Encoder 节点**，rollout 产出的 embedding 直接写入全局 Storage Pool，trainer 与多轮 prefill 复用；cache miss 时把共享编码池当作"pipeline stage 0 之前的远程 stage"，按 micro-batch 流水线化并 RDMA 流式传给 trainer。

收益：**多模态 RL 端到端吞吐 +4.6%**，并且把原始图像张量与 ViT 激活从 trainer 显存里清出去、避免异构 ViT 计算破坏 LLM 的 PP 均衡。

### 8.5 MOPD 的专家时间复用

一个 MOPD 实验可能同时跑 **40+ 个垂域专家**打分，而请求量在域间**高度偏斜**。为每个专家独占实例会让大量加速器空转（Figure 23a）。

于是做**时间复用**，但前提是切换开销足够低：
- 从文件系统加载权重每次切换要 **>100 秒 I/O**，会把复用的收益全部吃掉；
- **Checkpoint Service** 预先把权重从文件系统加载进分布式存储池，切换时目标实例经 **RDMA 直接拉取权重分片**：3T 模型的切换延迟压到 **<10 秒**；
- 更进一步 **Delta-Based Hot-Switching**：域专家都从同一 base 微调而来，权重差很小；预计算、压缩、存入池中，切换时只拉增量并在加速器上解压。**压缩后的权重增量仅占完整 checkpoint 的 1%–10%**，于是存储池能常驻多得多的"待切换"专家。

调度策略：正常情况下仅当候选专家队列深度显著超过在役专家时才切换；一旦下一个训练 batch **仅仅卡在少数未打分样本上**，立即抢占式切到那个卡住 window head 的专家（Blocking Mode）。

> 这是"**把冷启动成本降到可复用阈值以下，就能把静态分配换成动态复用**"的教科书案例。

### 8.6 在线容错

RL 比预训练更难恢复：策略每步都变，无法每步同步 checkpoint；长轨迹不能在单实例崩溃时丢弃。所以按故障类型选最低成本恢复路径：每迭代异步快照（丢失上限 1 个迭代）→ HBM 常驻快速恢复（权重句柄按引用交给本地 holder daemon，替换实例 **≈7 秒**回收）→ 分级故障处理（瞬时故障原地重启，硬件故障换备用节点不重启作业）→ **可抢占备用池**（平时以低优先级跑 rollout 并贡献 DRAM/SSD 给全局 KV cache 与 Checkpoint Service）。

---

## 9. 精度：把 QAT 从预训练一路铺到 serving

M4 的低精度不是"部署时量化"，而是**从 1M 上下文 mid-training 开始，贯穿 SFT、RL rollout 与线上推理，共享同一套量化方案**。

| 范围 | 方案 | 关键细节 |
|---|---|---|
| routed MoE 专家线性层 | **block-scaled FP4** | 1D block-wise，**不用随机 Hadamard 变换**；per-token scaling 与 FP4 packing **融合**以避免中间访存 |
| attention 投影、shared expert | FP8 | — |
| 反向 | **BF16 GEMM + 反量化后的前向操作数** | 保持与量化前向一致 |
| 稀疏注意力 qkv | FP8 E4M3，**无 block scaling** | — |
| indexer Q/K | **block-scaled FP4** | 用反量化表示做 BF16 打分 → **训练时就暴露选择误差** |
| value 梯度 | 用重算分数 + log-sum-exp + **重放的 scaling 统计** 重建概率操作数 | 复现前向缩放与 FP8 舍入（Attn-QAT 思路） |

两个值得强调的点：

1. **"反向用 BF16 + 反量化前向操作数"** 是一个务实选择：既让反向数值稳定，又让前向-反向语义对齐（straight-through 的更精细版本）。
2. **FP4 RL 的隐性陷阱**：对 FP32 master weight 的微小更新可能在量化时**丢失**，无法传播到用于 rollout 的低精度参数，导致早期提升受限、收敛变慢。解法：master weight 从高精度 SFT 权重初始化，或同步到 FP4 参数时用**随机舍入**，且**按域独立启用**（按经验结果）。

---

## 10. 结果怎么读：Ascend 950DT 上的 1589 tps/chip 意味着什么

Figure 1b 的对比是全文的"点睛之笔"，但必须读对它。

**硬件对比（950DT vs GB300）**

| 指标 | 比值 |
|---|---|
| HBM 容量 | 144 vs 288 GB → **0.50×** |
| HBM 带宽 | 4 vs 8 TB/s → **0.50×** |
| FP8 峰值 | 1 vs 5 PF → **0.20×** |
| FP4 峰值 | 2 vs 15 PF → **0.13×** |

**结果**：M4（2.7T）在 950DT 上 **1,589 tps/chip @ 100 tps/user**，与 GB300 上更小的同行持平，超过全部 GB200 基线。

**正确的解读方式**：这不是"国产卡更强"。这是在 **1/7.7 的 FP4 峰值算力**下达到同等吞吐，说明——

> **M4 主动把工作负载从"算力绑定"迁移到了"访存/容量绑定"，再用 MSA2 + MFlashKV 把访存与容量也压下去。** 于是在一张算力弱、带宽弱、容量小的卡上，模型仍然跑得动。

这正是"用架构换硬件适配性"的商业价值：**可用算力池从"某一家旗舰卡"扩展到"异构多池"**，而这在算力受限的现实里，等价于算力总量的增加。论文开篇就把这点讲明了——"expanding our usable compute capacity across a broader range of accelerators"。

---

## 11. 批判性阅读：哪些是硬结论，哪些还没被验证

这部分论文没有写，但读的人必须自己补上。

**（1）固定 2048 token 的注意力预算是把双刃剑。**
预算不随上下文增长，所以 1M 上下文与 24K 上下文的注意力成本相同——这是能效的核心来源，也是 YaRN 可以**省掉 attention temperature scaling** 的原因（论文明确指出这一点，逻辑自洽）。但代价是：**1M 上下文里的有效召回率完全取决于 indexer 的选择质量**，而论文只给了 kernel 吞吐（Figure 6），**没有给"稀疏 vs 全注意力"的质量对比曲线**。这是最需要外部复现的部分。

**（2）indexer 前瞻用的是代理状态。**
`x_ℓ = RMSNorm_{ℓ-2}(u_{ℓ-2})` 是两层之前、MoE 之前的残差。理论上"第 ℓ 层的选择"与"第 ℓ−2 层的表示"之间的分布漂移会随深度累积。前 2 层不用前瞻（说明作者知道早期层最敏感），但**中间层与深层的影响没有任何 ablation**。

**（3）功率墙结论的可迁移性存疑。**
"接受降频优于限制资源"、"给 kernel 塑形功率比删掉它更好"这些结论**高度依赖具体加速器的 DVFS 行为**（快保护机制 + 慢自适应控制的双时间尺度、频率状态跨资源共享）。在功率管理策略不同的硬件上，系数（10%、6%、60–150%）会变。**方法论可迁移，数字不可迁移。**

**（4）"RL 只花 21% 预训练算力"需要谨慎解读。**
这个比例是按 FLOPs 计的。但 RL 的真实成本在**环境与沙箱**（CPU 侧、并发会话、工具执行），这些不计入加速器 FLOPs。论文用 MSynth/AFlow/Forge 大幅降低了这部分，但"21%"绝不等价于"RL 很便宜"。

**（5）自建基准与竞争力的边界。**
Table 2 显示 M4 在 FrontierCode-AA 2.0 上 33.0（开源第一，但远低于 Claude Fable 5.2 的 48.8），而 **Terminal Bench 4.1 上 56.6 明显低于 Kimi K3.1-Pro 的 68.2**。论文的诚实之处在于没有回避这些格子；但读者也应看到，"开源 SOTA"是**在特定基准组合上**成立的。结论部分作者自己也承认"a capability gap relative to frontier proprietary models remains"。

---

## 12. 可迁移的七条工程原则

把这篇论文压缩成可以拿去用的东西：

1. **先算 roofline，再定架构超参。** Q/KV 头比、head dim、block size 都是方程的解，不是搜索的结果。每个超参都要能回答"它优化了哪个比值"。
2. **稀疏性的敌人不是 FLOPs，是算术强度和碎片化。** 减少计算量却降低复用率、破坏 tile 形状、引入 padding，会得到更慢的 kernel。
3. **把容量问题转换成调度问题。** SSD 放 KV 的前提不是"SSD 快"，而是"页对齐 + 两层前瞻 + 异步提交/完成分离"。
4. **让"不依赖"的算子尽早跑。** KL 反向不依赖注意力梯度、indexer 不依赖当前层输入、shared expert 可以跨 micro-batch 融合——**语义依赖分析是最高性价比的优化来源**。
5. **通信不要占计算单元。** 能走 copy engine 的走 copy engine，能用常驻 kernel + peer arena + single-copy-atomic 的不要用集合通信库。
6. **在功率受限区间，kernel 的成本包含它留给后继者的频率外部性。** 评测必须端到端、ABBA 交错、按实测频率。孤立基准会骗你。
7. **把"冷启动/切换"成本压到复用阈值以下，静态分配就可以换成动态复用。** 3T 模型 <10 秒切换、P/D 5–10 秒热切换、7 秒 HBM 常驻恢复——这三个数字撑起了整个 Forge 的弹性。

---

## 结语

M4 报告最值得学的地方，是它把"计算资源"这个概念拆成了**四本账**并分别记账：

- **FLOPs**（由 MoE 稀疏度与 MMA tile 利用率决定）
- **字节**（由 KV 表示、block 对齐、访存复用决定）
- **容量**（由 KV/权重占用与存储层级决定）
- **瓦特**（由功率状态在算子间的传递决定）

大多数团队只记第一本账。而 M4 的四本账里，**后三本才是 2.74T 模型能够跑在 0.13× FP4 峰值算力硬件上的真正原因**。

它给出的最强信号不是"开源模型追上了闭源"，而是：**在算力受限的条件下，"每 FLOP 的智能"可以通过系统级的协同设计被显著改写——而且改写它的杠杆，主要不在算法，在系统。**
