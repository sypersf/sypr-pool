# sypr-pool

面向实时音频 AI 推理流水线的 **Header-Only、无锁、每线程独立分片（Per-Thread Shard）、零内存泄漏** C++17 Tensor 内存池。

专为以下场景设计：
- **跨线程申请与释放**：`alg` 内部通过 `enqueue / future` 线程池调度串/并联 AI 模型，线程 A 申请的 Tensor 常在线程 B 或主回调线程释放。
- **跨帧异步存活**：异步推理任务持有的 Tensor / View 需要跨越多个音频帧存活，而当前帧主路径已结束。
- **帧间空间复用**：每帧计算图与 Tensor 尺寸高度稳定，稳态下零系统调用、零锁、热 Cache Line 优先复用。
- **消除浅拷贝悬垂**：用 `BlockHeader` 内嵌侵入式原子引用计数替代脆弱的 `is_view / owner` 标记。

---

## 目录结构

```text
sypr-pool/
├── include/sypr_pool/
│   └── tensor_pool.hpp        # 核心单头文件库（零第三方依赖，C++17）
├── docs/
│   ├── DESIGN.md              # 架构原理、无锁/无ABA证明、孤儿线程回收协议
│   └── INTEGRATION_GUIDE.md   # 面向工程师与内部 AI 的开箱接入指南
├── examples/
│   └── audio_alg_demo.cpp     # 完整参考实现：enqueue/future 线程池 + Tensor + 跨帧异步
├── tests/
│   └── test_tensor_pool.cpp   # 单元 + 多线程竞态 + 孤儿线程 + 退出零泄漏测试
└── CMakeLists.txt
```

---

## 快速使用

只需把 `include/sypr_pool/tensor_pool.hpp` 加入头文件搜索路径（或通过 `add_subdirectory(sypr-pool)` 链接 `sypr::pool`）：

```cpp
#include "sypr_pool/tensor_pool.hpp"

// 1. 申请 64B 对齐的底层存储（引用计数初始为 1）
sypr::TensorBuffer buf = sypr::TensorBuffer::allocate(4096);

// 2. 浅拷贝（无悬垂风险，原子 +1）与移动（0 原子操作）
sypr::TensorBuffer view = buf;            // 可安全跨线程、跨帧传递
sypr::TensorBuffer moved = std::move(buf);

// 3. 修改前检查独占权（Copy-on-Write）
if (!moved.unique()) {
    // 若仍被异步模型持有，重新分配一份避免数据竞争
}

// 4. 任意线程析构自动归还给原分配线程，原线程退出后由孤儿协议安全释放回 OS
```

---

## 编译与验证

不依赖构建工具也可直接用 `clang++` / `g++` 运行完整测试与消毒器检查：

```bash
# ASan + UBSan + 严格编译警告 + 进程退出零泄漏断言
clang++ -std=c++17 -O2 -g -Wall -Wextra -Wpedantic -Werror \
  -Iinclude -DSYPR_POOL_DEBUG_COUNTERS -fsanitize=address,undefined \
  tests/test_tensor_pool.cpp -o /tmp/sypr_test_asan && /tmp/sypr_test_asan

# ThreadSanitizer（验证跨线程 MPSC 归还、孤儿线程退出与引用计数无数据竞争）
clang++ -std=c++17 -O2 -g -Wall -Wextra -Wpedantic -Werror \
  -Iinclude -DSYPR_POOL_DEBUG_COUNTERS -fsanitize=thread \
  tests/test_tensor_pool.cpp -o /tmp/sypr_test_tsan && /tmp/sypr_test_tsan

# 运行音频算法参考 Demo
clang++ -std=c++17 -O2 -g -Wall -Wextra -Wpedantic -Werror \
  -Iinclude -fsanitize=address,undefined \
  examples/audio_alg_demo.cpp -o /tmp/sypr_demo && /tmp/sypr_demo
```

---

## 文档导航

- **[架构与设计文档 (`docs/DESIGN.md`)](docs/DESIGN.md)**：Size Class 分桶、同线程 Fast Path、跨线程 MPSC 归还、为什么天然免 ABA、线程退出孤儿回收数学证明、内存序表。
- **[接入指南 (`docs/INTEGRATION_GUIDE.md`)](docs/INTEGRATION_GUIDE.md)**：如何把现有 `Tensor`（`operator=` 浅拷贝 + `view` 标记）平滑改造为 `sypr::TensorBuffer`，覆盖切片视图、外部内存包装、写时复制、`alg` 线程池共享建议及排查清单。
