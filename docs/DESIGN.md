# sypr-pool 设计文档

本文档说明 `include/sypr_pool/tensor_pool.hpp` 的核心架构、线程安全机制与性能权衡，供评审与维护参考。

---

## 1. 问题约束与设计目标

在音频多模型推理系统中，数据流同时存在以下特征：
1. **生产-消费线程分离**：模型 1 在 Worker A 上 `allocate()` 输出 Tensor，经由 `enqueue / future` 传给 Worker B 或主线程，最终在另一个线程析构。若简单把释放块放入当前线程的 `thread_local` 池，会导致 **A 持续向 OS 申请、B 无限囤积**（内存漂移）。
2. **跨帧异步生命周期**：部分 AI 模型异步运行，当前帧结束时主路径 Tensor 析构，但异步任务持有的 `view` 仍存活到后续帧。基于单 `owner` + `is_view` 布尔标记的所有权模型极易产生悬垂指针。
3. **帧间形状高度稳定**：每帧执行的算子与 Tensor 大小几乎不变，需要尽可能复用上一帧（甚至同一个 Cache Line）的内存，避免音频回调抖动。
4. **线程动态销毁零泄漏**：`alg` 销毁或线程池缩容时，原线程退出，但其分配的块可能仍被其他线程持有，不能提前销毁 `ThreadShard`（UAF），也不能漏释放（Memory Leak）。

---

## 2. 总体架构

```text
  Thread A (Owner)                         Thread B (Consumer)
 ┌────────────────────────────────┐       ┌─────────────────────────────┐
 │ tls_shard_ (ThreadShard*)      │       │ TensorBuffer::~TensorBuffer │
 │                                │       │   ref_count.fetch_sub(1)==1 │
 │  [Fast Path: 0锁/0原子]         │       │   hdr->owner != tls_shard_  │
 │   local_free[0..64] (LIFO栈)   │       └──────────────┬──────────────┘
 │        ▲             │         │                      │ CAS (release)
 │        │ drain       │ pop     │                      ▼
 │  ┌─────┴──────┐      ▼         │       ┌─────────────────────────────┐
 │  │remote_head ◄──────┼─────────┼───────│   Thread A's remote_head    │
 │  └────────────┘      │         │       │  (独立 Cache Line 防伪共享)   │
 │   (单次 exchange     ▼         │       └─────────────────────────────┘
 │    整链摘回，免ABA)  Tensor    │
 └────────────────────────────────┘
```

### 三条执行路径

| 路径 | 触发条件 | 同步原语 | 耗时特征 |
| :--- | :--- | :--- | :--- |
| **Local Fast Path** | `allocate()` 命中 `local_free[b]`，或释放时 `hdr->owner == tls_shard_` | **无锁、无原子指令** | 极快（几次指针读写 + LIFO 热缓存复用） |
| **Remote MPSC Path** | `hdr->owner != tls_shard_`（跨线程释放） | 1 次无锁 `compare_exchange_weak` 压入 `owner->remote_head` | 无锁，且通过 `alignas(64)` 与 owner 本地字段隔离，避免 False Sharing |
| **Batch Reclaim** | owner 分配时 `local_free[b]` 为空 | 1 次 `remote_head.exchange(nullptr, acquire)` 整链摘回 | 均摊 O(1)，将并发归还摊平为单线程分发 |

### 为什么天然没有 ABA 问题？

传统 Lock-Free 链表在多线程并发 **pop** 时才会遇到 ABA（需要版本号/Hazard Pointer/Epoch）。
在本设计中：
- 所有外部线程对 `remote_head` 只做 **Push（头插）**，从不 Pop；
- 只有 `owner` 本线程会调用 `remote_head.exchange(nullptr)` **一次性整条链表摘走**，不存在"先读 `head->next` 再 CAS 弹出单个节点"的过程；
- 线程退出时也只做一次 `exchange(kOrphanSentinel)`，之后外部线程读到哨兵直接还给 OS。

因此从根本上消除了 ABA。

---

## 3. BlockHeader 布局与对齐

```cpp
struct alignas(SYPR_POOL_ALIGNMENT) BlockHeader {
    ThreadShard* owner;                // 8B: 所属线程分片（用于跨线程归还路由）
    BlockHeader* next;                 // 8B: 空闲链表指针（仅入池后使用）
    std::atomic<uint32_t> ref_count;   // 4B: 侵入式原子引用计数
    uint16_t bucket;                   // 2B: 分桶索引（0xFFFF 表示超大块直通 OS）
    uint16_t reserved;                 // 2B
    size_t capacity;                   // 8B: 实际 payload 容量
}; // 默认 64 字节（32B 数据 + 32B 对齐填充）
```

- 分配时向 OS 申请 `sizeof(BlockHeader) + payload_bytes` 并按 `SYPR_POOL_ALIGNMENT`（默认 64B）对齐。
- 返回给业务的数据指针 `hdr->data() = (uint8_t*)hdr + sizeof(BlockHeader)` 天然 **64 字节对齐**，直接满足 AVX2 / AVX-512 / ARM NEON 与主流推理引擎（ONNX Runtime / NCNN / MNN / ExecuTorch 等）的对齐要求。
- 若后续业务需要 128B 对齐，编译期定义 `-DSYPR_POOL_ALIGNMENT=128` 即可。

---

## 4. Size Class 分桶策略（<= 25% 内部碎片）

- **最小桶**：`256 B`（`bucket = 0`）。
- **分桶规则**：在每个 2 的幂区间 $[2^k, 2^{k+1}]$ 内均匀切分 **4 个子桶**（如 `256, 320, 384, 448, 512, 640, 768, 896, 1024...`）。
- **默认上限**：`SYPR_POOL_MAX_MSB = 23`，即最大池化 `16 MiB`（共 65 个桶）。超过 `16 MiB` 的超大 Tensor 标记为 `kOversizedBucket (0xFFFF)`，直接走 OS 分配/释放，不污染线程缓存。
- **O(1) 无分支查表**：利用 `__builtin_clzll` / `_BitScanReverse64` 提取最高位并取其后 2 bit 作为子桶号，仅几条位运算指令即可完成映射，最坏内部浪费不超过 **25%**（远优于纯 2 的幂的 50%）。

---

## 5. 侵入式引用计数与 `Tensor` 所有权语义

用 `BlockHeader::ref_count` 替代原有的 `owner / is_view` 双状态：
- **构造 / 分配**：`ref_count = 1`（`relaxed`）。
- **浅拷贝（`Tensor b = a`）**：`ref_count.fetch_add(1, relaxed)`。无论是否跨帧、跨线程，只要任一拷贝/切片存活，底层内存绝不会被回收。
- **移动（`Tensor c = std::move(a)`）**：仅转移指针，**0 原子操作**。
- **析构（`release()`）**：
  ```cpp
  if (hdr->ref_count.load(std::memory_order_acquire) == 1 ||
      hdr->ref_count.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      deallocate(hdr);
  }
  ```
  1. 若单线程唯一持有（最常见情况），先通过 `load(acquire) == 1` 跳过 `fetch_sub` 原子 RMW 指令；同时 `acquire` 确保观测到此前其他线程释放引用前的全部写入。
  2. 多线程共享时走 `fetch_sub(1, acq_rel)`，仅最后一个将计数减为 0（返回旧值 1）的线程触发 `deallocate`。

---

## 6. 线程退出零泄漏与防 UAF：孤儿回收协议

这是每线程内存池最易出错的边界：线程 A 退出后，线程 B 可能仍持有 A 分配的 `TensorBuffer`，甚至 `main` 线程上的静态变量可能在 `TlsGuard` 之后才析构。

协议流程：
1. `ThreadShard` 堆上分配，`thread_local` 仅保存裸指针 `tls_shard_` 与局部守卫 `TlsGuard`。
2. **Fast Path 守卫**：`deallocate()` 直接检查 `hdr->owner == tls_shard_`，**绝不触发懒初始化**，既避免纯消费者线程白建 shard，又防止在 `thread_local` 析构阶段误重建 shard。
3. **线程退出时（`TlsGuard::~TlsGuard()`）**：
   - 立即将 `tls_shard_ = nullptr`，确保本线程后续其他 `thread_local` 对象析构时统一走 Remote Path。
   - 执行 `remote = s->remote_head.exchange(kOrphanSentinel, acq_rel)`，永久关闭跨线程归还入口，并原子取回所有已在 `remote_head` 中的块。
   - 释放 `local_free` 与 `remote` 中的全部块，统计本次共释放数量 `freed`。
   - 计算当前仍在外部存活的块数：`rem = total_created - freed`。
   - 执行 `if (s->orphan_live.fetch_add(rem, acq_rel) + rem == 0) destroy_shard(s);`。
4. **外部线程后续归还**：
   - 在 CAS 循环中读取 `head = owner->remote_head.load(acquire)`，若发现 `head == kOrphanSentinel`：
   - 直接调用 `free_os(hdr)` 归还给 OS；
   - 执行 `if (owner->orphan_live.fetch_sub(1, acq_rel) == 1) destroy_shard(owner);`。

**正确性证明**：
设在 `exchange(kOrphanSentinel)` 时，外部仍有 $N \ge 0$ 个尚未归还的块。
- 这 $N$ 个块中，任何在 `exchange` **之后**才读取 `kOrphanSentinel` 的外部线程，都会把 `orphan_live` 减 1（共减 $N$ 次）。
- 若有 $K \le N$ 个外部线程在 `TlsGuard` 执行 `fetch_add(N)` **之前**就完成了 `fetch_sub(1)`，则 `orphan_live` 依次经历 $0 \to -1 \to \dots \to -K$（均不等于 1，不会销毁 `shard`）；随后 `TlsGuard` 执行 `fetch_add(N)` 时，`(-K) + N = N - K`：
  - 若 $K = N$（所有块已在 `fetch_add` 前释放），结果为 0，由 `TlsGuard` 安全销毁 `shard`；
  - 若 $K < N$，剩余 $N - K$ 个线程继续减 1，最后第 $N$ 个线程的 `fetch_sub(1)` 返回旧值 1，由它唯一执行 `destroy_shard(owner)`。
- 全程无锁、无竞态、`shard` 必被销毁且仅被销毁一次，外部块全部归还 OS。

---

## 7. 容量上限与调优宏

为防止短时突发大帧或动态线程长期滞留内存，提供以下编译期可配宏（在 `#include` 前定义或通过 `-D` 传入）：

| 宏 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `SYPR_POOL_ALIGNMENT` | `64` | 头部与返回数据区对齐字节数（必须为 2 的幂且 `>= 64`） |
| `SYPR_POOL_MAX_MSB` | `23` | 最大池化指数（`1 << (MAX_MSB + 1)` = `16 MiB`），超过直通 OS |
| `SYPR_POOL_MAX_CACHED_BYTES_PER_THREAD` | `64 MiB` | 单线程本地缓存字节上限，超出直接还 OS |
| `SYPR_POOL_MAX_BLOCKS_PER_BUCKET` | `64` | 单桶最多缓存块数 |
| `SYPR_POOL_DEBUG_COUNTERS` | 未定义 | 启用后提供 `debug_live_os_blocks()` 与 `debug_live_shards()` 用于单测零泄漏校验 |
