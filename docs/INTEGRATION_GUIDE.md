# sypr-pool 接入指南

本文档是面向工程团队与代码助手的**开箱即用接入手册**，目标是将现有音频处理系统中的 `Tensor` 与 `alg` 推理线程池平滑接入 `sypr-pool`，消除浅拷贝悬垂并实现稳态零 OS 分配。

---

## 1. 引入方式（任选其一）

`sypr-pool` 是纯 C++17 单头文件库，无外部依赖：

- **方式 A（最简单文件拷贝）**：
  将 `include/sypr_pool/tensor_pool.hpp` 复制到目标工程的公共头文件目录（例如 `third_party/sypr_pool/tensor_pool.hpp` 或 `include/sypr_pool/tensor_pool.hpp`），业务代码仅需：
  ```cpp
  #include "sypr_pool/tensor_pool.hpp"
  ```
- **方式 B（CMake 子目录）**：
  ```cmake
  add_subdirectory(third_party/sypr-pool)
  target_link_libraries(your_audio_target PRIVATE sypr::pool)
  ```

> 编译要求：C++17 及以上（Linux/macOS/Android 需正常链接线程库 `-pthread`）。完全兼容 `-fno-exceptions` 与 `-fno-aligned-new`。

---

## 2. 现有 `Tensor` 改造方案（核心步骤）

### 改造前典型问题
原有 `Tensor` 通常包含类似成员：
```cpp
struct Tensor {
    void* data = nullptr;
    size_t bytes = 0;
    bool is_owner = false; // operator= 浅拷贝置为 false（view）
    // 缺陷：异步 AI 模型跨帧持有 view 时，原 owner 帧末析构 -> 悬垂引用！
};
```

### 改造后结构
保留你原有的 shape / stride / dtype / layout 等全部元信息，仅将底层内存管理替换为 **`sypr::TensorBuffer storage_` + `void* data_`**，并删除 `is_owner` / `is_view` 标志位：

```cpp
class Tensor {
public:
    Tensor() noexcept = default;

    // 1) 池化分配（替代原来的 malloc / new[]）
    static Tensor allocate(size_t bytes /*, shape, dtype...*/) {
        Tensor t;
        t.storage_ = sypr::TensorBuffer::allocate(bytes);
        t.data_ = t.storage_.data();
        t.bytes_ = t.data_ ? bytes : 0;
        return t;
    }

    // 2) 包装外部非自有内存（例如音频硬件采集缓冲、外部固定 buffer）
    //    storage_ 为空，析构时不会误释放外部指针
    static Tensor from_external(void* external_ptr, size_t bytes) noexcept {
        Tensor t;
        t.data_ = external_ptr;
        t.bytes_ = bytes;
        return t;
    }

    // 3) 浅拷贝（= 默认即安全的共享所有权，彻底解决跨帧/跨线程悬垂）
    Tensor(const Tensor&) noexcept = default;
    Tensor& operator=(const Tensor&) noexcept = default;

    // 4) 移动语义（0 原子操作）
    Tensor(Tensor&& o) noexcept
        : storage_(std::move(o.storage_)),
          data_(std::exchange(o.data_, nullptr)),
          bytes_(std::exchange(o.bytes_, 0)) {}

    Tensor& operator=(Tensor&& o) noexcept {
        if (this != &o) {
            storage_ = std::move(o.storage_);
            data_ = std::exchange(o.data_, nullptr);
            bytes_ = std::exchange(o.bytes_, 0);
        }
        return *this;
    }

    ~Tensor() = default;

    // 5) 偏移切片视图（slice / view）：共享同一个 storage_ 引用计数
    Tensor slice(size_t offset_bytes, size_t sub_bytes) const noexcept {
        assert(offset_bytes + sub_bytes <= bytes_);
        Tensor sub;
        sub.storage_ = storage_;
        sub.data_ = static_cast<uint8_t*>(data_) + offset_bytes;
        sub.bytes_ = sub_bytes;
        return sub;
    }

    // 6) 原地写前保护（Copy-on-Write）
    //    若该 Tensor 曾被浅拷贝给异步模型，原地写入前必须调用 ensure_unique()
    void ensure_unique() {
        if (!storage_ || !storage_.unique()) {
            Tensor fresh = allocate(bytes_);
            if (bytes_ > 0 && data_) {
                std::memcpy(fresh.data_, data_, bytes_);
            }
            *this = std::move(fresh);
        }
    }

    void* data() noexcept { return data_; }
    const void* data() const noexcept { return data_; }
    size_t bytes() const noexcept { return bytes_; }

private:
    sypr::TensorBuffer storage_; // 8 字节 RAII 引用计数句柄
    void* data_{nullptr};        // 支持偏移视图与外部指针
    size_t bytes_{0};
};
```

> 完整可运行代码见 [`examples/audio_alg_demo.cpp`](../examples/audio_alg_demo.cpp)。

---

## 3. 逐项检查清单（给接入 AI / 开发者的执行步骤）

1. **替换内存分配与释放点**：
   - 将 `Tensor` 内部原有的 `malloc` / `aligned_alloc` / `new uint8_t[]` 替换为 `sypr::TensorBuffer::allocate(bytes)`。
   - 删除 `~Tensor()` 中的手动 `free` / `delete[]` 以及 `is_owner` / `is_view` 判断。
2. **检查自定义拷贝构造函数与 `operator=`**：
   - 若原 `Tensor` 手写了拷贝构造 / `operator=`（只复制指针并把 `is_owner` 设为 `false`），请改为默认拷贝（`= default`）或显式拷贝 `storage_` + `data_` + 元数据。
   - 务必显式实现移动构造与移动赋值（清空源对象的 `data_` 与尺寸），避免被移动后的空对象还保留悬垂 `data_`。
3. **排查原地修改（In-place Mutation）**：
   - 全局搜索会直接写入 `tensor.data()` 的算子（如原地增益、原地 FFT、就地激活）。
   - 如果该 `Tensor` 可能同时被另一条并行分支或跨帧异步任务读取，请在写入前调用 `ensure_unique()`，或改为输出到新 `Tensor::allocate()`。
4. **外部缓冲封装（Non-owning View）**：
   - 若 `alg::process(float* pcm, ...)` 入口把外部硬件/宿主 buffer 包装成 `Tensor` 输入给模型，使用 `from_external()`（`storage_` 保持默认空），不要对外部指针调用 `BlockHeader::from_data()`。
5. **检查跨帧异步任务持有的对象**：
   - 异步推理 lambda/task 捕获 `Tensor` 时请**按值捕获**（`[input_tensor]` 或 `[v = std::move(view)]`），不要按引用捕获局部变量，也不要提取裸指针 `float*` 跨帧保存。

---

## 4. `alg` 与线程池架构建议

1. **避免线程数量爆炸**：
   - `sypr-pool` 是 **Per-Thread Shard** 架构，总缓存占用上限约为 `活跃分配线程数 × 单帧峰值`。
   - 如果系统中有十几个 `alg` 且每个 `alg` 都自建独立线程池，线程总数过高会导致缓存放大与调度抖动。**强烈建议多个 `alg` 共享一个公共推理线程池**（或按实时优先级分高/低 2 个池）。
2. **硬实时音频线程防首帧抖动（Pre-warm）**：
   - 稳态下零系统调用，但第 $1 \sim K$ 帧（$K$ 为异步流水线深度）会触发 `posix_memalign` / `_aligned_malloc`。
   - 若 `alg::process()` 直接运行在音频实时回调线程上，请在 `alg::init()` 阶段空跑 $2 \sim 4$ 帧完成内存池预热，确保进入实时流后不再触碰 OS 分配器。
3. **动态调整缓存与主动回收**：
   - 默认单线程缓存上限为 `64 MiB`（可通过 `-DSYPR_POOL_MAX_CACHED_BYTES_PER_THREAD=...` 调整）。
   - 若某些长期存活的后台线程偶发申请了大块内存后进入长时间空闲，可在切歌 / 休眠 / 场景切换时调用 `sypr::TensorPool::trim_current_thread()` 立即把空闲块还给 OS。
4. **超大 Tensor 自动直通 OS**：
   - 超过 `16 MiB`（可通过 `-DSYPR_POOL_MAX_MSB=...` 调整）的分配不入池缓存，防止大权重/长缓冲长期霸占线程配额。

---

## 5. 常见踩坑（Anti-Patterns）

- ❌ **把 `tensor.data()` 裸指针交给异步任务，而异步任务未持有 `Tensor`**：仍会悬垂！必须传递 `Tensor`（或 `sypr::TensorBuffer`）本身以维持引用计数。
- ❌ **保留原 `operator=` 置空 `storage_` 仅拷贝 `data_`**: 会退化回老版本的悬垂模型。
- ❌ **两个线程同时对同一个 `Tensor` 底层内存进行读写（无 `ensure_unique()`）**：引用计数只保护内存不被提前释放，不等于数据内容的读写互斥锁。写操作必须独占（`unique()`）。
- ❌ **用外部指针初始化 `TensorBuffer`**：`TensorBuffer` 只能由 `TensorBuffer::allocate()` 构造；外部指针走 `Tensor::from_external()`。

---

## 6. 接入后验收标准

1. **Sanitizer 全绿**：接入工程后，带负载跑一遍 `ASan + UBSan` 与 `TSan`，无 UAF、无数据竞争、无内存泄漏。
2. **稳态零分配验证**：在 `alg::warmup()` 后连续运行 N 帧（如 50~500 帧），对工作线程查询 `sypr::TensorPool::current_thread_stats().os_allocs`，增量应为 **0**（或仅在偶发峰值时出现一次）。
3. **退出零泄漏**：在测试二进制编译选项加上 `-DSYPR_POOL_DEBUG_COUNTERS`，进程退出前销毁全部 `alg` 和线程池后，验证：
   - `sypr::detail::debug_live_os_blocks().load() == 0`
   - `sypr::detail::debug_live_shards().load() == 0`
