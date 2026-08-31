// Disk-backed PLE row store: rows read straight from the checkpoint's fp8 shard tensors
// through an extent table (PleRowSource in ple_ssd.py). Engine-thread only, no locks.
// Duplicate rows in one fill dedup into ONE batched read round; no RAM cache and no
// per-sequence state. Hash reference: tests/models/qwen4_exp/test_ple_disk.py.
// Platform seams: TableFile (O_DIRECT+pread; Win: NO_BUFFERING), BatchReader (io_uring, IOCP,
// pread-pool fallback = the portable shape), cumemop_* (dlopen libcuda; Win: nvcuda).
// BatchReader::drain() must leave no read able to touch the bounce buffer; PleStore::close()
// then frees it and drops the checkpoint handles, and is what ~PleStore runs.

#include <algorithm>
#include <array>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <malloc.h>
#include <windows.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__linux__) && __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#define PLE_HAS_IO_URING 1
#else
#define PLE_HAS_IO_URING 0
#endif

#include <torch/extension.h>

namespace py = pybind11;

namespace {

constexpr int64_t kPage = 4096;
constexpr int64_t kSpanMax = 2 * kPage;  // a row is <= one page, so it spans at most two
constexpr unsigned kBatchEntries = 64;
// fio on this class of disk: pread saturates at ~16 threads; more only adds latency
constexpr unsigned kReaderThreads = 16;

// ---- portability shims ----

using NativeFd = std::intptr_t;
static_assert(sizeof(NativeFd) >= sizeof(void *), "NativeFd must hold a Windows HANDLE");

void release_store_i64(int64_t *ptr, int64_t value) {
#if defined(_WIN32)
  InterlockedExchange64(reinterpret_cast<volatile LONG64 *>(ptr), static_cast<LONG64>(value));
#else
  __atomic_store_n(ptr, value, __ATOMIC_RELEASE);
#endif
}

uint8_t *page_aligned_alloc(size_t bytes) {
#if defined(_WIN32)
  void *p = _aligned_malloc(bytes, static_cast<size_t>(kPage));
  if (p == nullptr) throw std::bad_alloc();
  return static_cast<uint8_t *>(p);
#else
  void *p = nullptr;
  if (posix_memalign(&p, kPage, bytes) != 0) throw std::bad_alloc();
  return static_cast<uint8_t *>(p);
#endif
}

void page_aligned_free(void *p) noexcept {
#if defined(_WIN32)
  _aligned_free(p);
#else
  free(p);
#endif
}

#if defined(_WIN32)
std::runtime_error win_error(const std::string &what, DWORD error) {
  return std::runtime_error(what + ": Win32 error " + std::to_string(error));
}

std::wstring wide_path(const std::string &path) {
  if (path.empty()) throw std::runtime_error("empty checkpoint path");
  int count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.data(),
                                  static_cast<int>(path.size()), nullptr, 0);
  if (count <= 0) throw win_error(path + ": UTF-8 path conversion", GetLastError());
  std::wstring wide(static_cast<size_t>(count), L'\0');
  if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.data(),
                          static_cast<int>(path.size()), wide.data(), count) != count)
    throw win_error(path + ": UTF-8 path conversion", GetLastError());

  DWORD needed = GetFullPathNameW(wide.c_str(), 0, nullptr, nullptr);
  if (needed == 0) throw win_error(path + ": GetFullPathNameW", GetLastError());
  std::vector<wchar_t> full_buf(static_cast<size_t>(needed));
  DWORD got = GetFullPathNameW(wide.c_str(), needed, full_buf.data(), nullptr);
  if (got == 0 || got >= needed) throw win_error(path + ": GetFullPathNameW", GetLastError());
  std::wstring full(full_buf.data(), got);
  if (full.rfind(L"\\\\?\\", 0) == 0 || full.size() < 248) return full;
  if (full.rfind(L"\\\\", 0) == 0) return L"\\\\?\\UNC\\" + full.substr(2);
  return L"\\\\?\\" + full;
}

// FILE_FLAG_NO_BUFFERING constrains read offsets and lengths to the volume's LOGICAL sector size
// and buffer addresses to the device's AlignmentRequirement; PhysicalBytesPerSectorFor* are
// performance/atomicity hints, not access requirements, so they must not veto direct I/O.
// Returns "" when kPage-aligned spans into the kPage-aligned bounce buffer are legal here.
std::string no_buffering_reason(HANDLE h) {
  FILE_STORAGE_INFO storage{};
  FILE_ALIGNMENT_INFO alignment{};
  if (!GetFileInformationByHandleEx(h, FileStorageInfo, &storage, sizeof(storage)))
    return "FileStorageInfo: Win32 error " + std::to_string(GetLastError());
  if (!GetFileInformationByHandleEx(h, FileAlignmentInfo, &alignment, sizeof(alignment)))
    return "FileAlignmentInfo: Win32 error " + std::to_string(GetLastError());
  const uint64_t sector = storage.LogicalBytesPerSector;
  if (sector == 0 || (sector & (sector - 1)) != 0)
    return "logical sector size " + std::to_string(sector) + " is not a power of two";
  if (sector > static_cast<uint64_t>(kPage))
    return "logical sector size " + std::to_string(sector) + " exceeds the " +
           std::to_string(kPage) + "-byte read span";
  // AlignmentRequirement is a FILE_*_BYTE_ALIGNMENT mask: 0 = any address, 0x1ff = 512 bytes.
  const uint64_t buffer_alignment = static_cast<uint64_t>(alignment.AlignmentRequirement) + 1;
  if (buffer_alignment > static_cast<uint64_t>(kPage))
    return "device buffer alignment " + std::to_string(buffer_alignment) + " exceeds " +
           std::to_string(kPage);
  return {};
}

// One manual-reset event per reader thread. pread_min keeps at most one OVERLAPPED alive per
// thread and never returns while it is pending, so two operations can never share the event --
// which is all a CreateEventW/CloseHandle pair per row was buying.
HANDLE thread_read_event() {
  struct ThreadEvent {
    HANDLE handle = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    DWORD error = handle == nullptr ? GetLastError() : 0u;
    ~ThreadEvent() {
      if (handle != nullptr) CloseHandle(handle);
    }
  };
  static thread_local ThreadEvent event;
  if (event.handle == nullptr) throw win_error("CreateEventW", event.error);
  return event.handle;
}
#endif

// Why unbuffered reads are unavailable for `path`, or "" when they are available. Diagnostic
// seam: it lets a caller (and the Windows tests) tell "this device/filesystem cannot do
// unbuffered reads" apart from "the store failed to take the direct path".
std::string direct_io_status(const std::string &path) {
#if defined(_WIN32)
  const std::wstring wpath = wide_path(path);
  HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ,
                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                         OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
  if (h == INVALID_HANDLE_VALUE)
    return "CreateFileW(FILE_FLAG_NO_BUFFERING): Win32 error " + std::to_string(GetLastError());
  std::string reason = no_buffering_reason(h);
  CloseHandle(h);
  return reason;
#else
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
  if (fd < 0) return std::string("open(O_DIRECT): ") + std::strerror(errno);
  ::close(fd);
  return {};
#endif
}

// Stream memops for the flag-sync fast path, resolved from the driver at runtime.
// PLE_CUDAAPI mirrors cuda.h's CUDAAPI (__stdcall on Win32, empty elsewhere) so the pointers
// carry the driver's calling convention without dragging the CUDA headers into this file.
#if defined(_WIN32)
#define PLE_CUDAAPI __stdcall
#else
#define PLE_CUDAAPI
#endif

using CuMemOp64Fn = int(PLE_CUDAAPI *)(void *stream, unsigned long long addr,
                                       unsigned long long value, unsigned int flags);
using CuDeviceGetFn = int(PLE_CUDAAPI *)(int *device, int ordinal);
using CuDeviceGetAttributeFn = int(PLE_CUDAAPI *)(int *value, int attribute, int device);
CuMemOp64Fn g_cu_write64 = nullptr;
CuMemOp64Fn g_cu_wait64 = nullptr;
CuDeviceGetFn g_cu_device_get = nullptr;
CuDeviceGetAttributeFn g_cu_device_get_attribute = nullptr;
constexpr unsigned kCuWaitValueGeq = 0x0;
constexpr unsigned kCuWriteDefault = 0x0;
// CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS. The deprecated v1 bits (92/93) report 0 on
// Windows WDDM even where the v2 entry points work, so only this one may gate the fast path.
constexpr int kCuAttrCanUse64BitStreamMemOps = 122;

void *cumemop_dlopen() {
#if defined(_WIN32)
  // The driver is already mapped whenever a CUDA context exists, so pin that copy; only fall
  // back to a System32-scoped load, never the default search order, which would also accept an
  // nvcuda.dll dropped next to the interpreter.
  HMODULE pinned = nullptr;
  if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_PIN, L"nvcuda.dll", &pinned) &&
      pinned != nullptr)
    return pinned;
  return LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
  void *h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (h == nullptr) h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
  return h;
#endif
}

void *cumemop_dlsym(void *h, const char *name) {
#if defined(_WIN32)
  return reinterpret_cast<void *>(GetProcAddress(static_cast<HMODULE>(h), name));
#else
  return dlsym(h, name);
#endif
}

bool cumemop_resolve() {
  static bool resolved = [] {
    void *h = cumemop_dlopen();
    if (h == nullptr) return false;
    // 11.7+ made the v2 entry points the default; older drivers export only the v1 names with
    // the same signature.
    auto memop = [h](const char *v2, const char *v1) {
      void *p = cumemop_dlsym(h, v2);
      return reinterpret_cast<CuMemOp64Fn>(p != nullptr ? p : cumemop_dlsym(h, v1));
    };
    g_cu_write64 = memop("cuStreamWriteValue64_v2", "cuStreamWriteValue64");
    g_cu_wait64 = memop("cuStreamWaitValue64_v2", "cuStreamWaitValue64");
    g_cu_device_get = reinterpret_cast<CuDeviceGetFn>(cumemop_dlsym(h, "cuDeviceGet"));
    g_cu_device_get_attribute =
        reinterpret_cast<CuDeviceGetAttributeFn>(cumemop_dlsym(h, "cuDeviceGetAttribute"));
    return g_cu_write64 != nullptr && g_cu_wait64 != nullptr;
  }();
  return resolved;
}

// Bounded capability query, so the functional probe is never the first thing to find out that a
// WAIT would sit on this stream forever: 1 = the driver reports 64-bit stream memops for this
// device, 0 = it does not, -1 = unknown (pre-12.2 driver without the attribute). -1 means the
// caller must decide from the functional probe alone.
int memops_supported(int ordinal) {
  if (!cumemop_resolve()) return 0;
  if (g_cu_device_get == nullptr || g_cu_device_get_attribute == nullptr) return -1;
  int device = 0;
  if (g_cu_device_get(&device, ordinal) != 0) return -1;
  int value = 0;
  if (g_cu_device_get_attribute(&value, kCuAttrCanUse64BitStreamMemOps, device) != 0) return -1;
  return value != 0 ? 1 : 0;
}

int memop_write(uintptr_t stream, uintptr_t addr, uint64_t value) {
  if (!cumemop_resolve()) return -1;
  return g_cu_write64(reinterpret_cast<void *>(stream), addr, value, kCuWriteDefault);
}

int memop_wait_geq(uintptr_t stream, uintptr_t addr, uint64_t value) {
  if (!cumemop_resolve()) return -1;
  return g_cu_wait64(reinterpret_cast<void *>(stream), addr, value, kCuWaitValueGeq);
}

// WAIT(>=1) then RESET: resetting first would race a fast host signal and deadlock the stream.
void memop_wait_reset(uintptr_t stream, uintptr_t flag_addr) {
  if (memop_wait_geq(stream, flag_addr, 1) != 0 || memop_write(stream, flag_addr, 0) != 0)
    throw std::runtime_error("stream memops rejected in capture; set FREETOKEN_PLE_SYNC=gate");
}

void signal_flag(uintptr_t flag_addr) {
  release_store_i64(reinterpret_cast<int64_t *>(flag_addr), 1);
}

// ---- TableFile: platform seam for on-disk files ----

// Read up to len (EOF may short it); fewer than need bytes is an error.
void pread_min(NativeFd fd, uint8_t *buf, int64_t len, int64_t need, int64_t off) {
  int64_t done = 0;
#if defined(_WIN32)
  // One overlapped read, no retry: a regular-file ReadFile returns the full request unless it
  // reaches EOF, and re-issuing at buf+done/off+done would break FILE_FLAG_NO_BUFFERING
  // alignment whenever the short count is not sector-sized. A short read is EOF, and the
  // `need` check below is what decides whether that is acceptable.
  HANDLE h = reinterpret_cast<HANDLE>(fd);
  OVERLAPPED ov{};
  ov.Offset = static_cast<DWORD>(static_cast<uint64_t>(off) & 0xffffffffu);
  ov.OffsetHigh = static_cast<DWORD>(static_cast<uint64_t>(off) >> 32);
  ov.hEvent = thread_read_event();
  ResetEvent(ov.hEvent);
  bool started = ReadFile(h, buf, static_cast<DWORD>(len), nullptr, &ov) != FALSE;
  if (!started) {
    const DWORD error = GetLastError();
    if (error == ERROR_IO_PENDING)
      started = true;  // completing asynchronously; GetOverlappedResult waits on ov.hEvent
    else if (error != ERROR_HANDLE_EOF)
      throw win_error("ReadFile", error);
  }
  if (started) {
    DWORD got = 0;
    if (GetOverlappedResult(h, &ov, &got, TRUE)) {
      done = static_cast<int64_t>(got);
    } else {
      const DWORD error = GetLastError();
      if (error != ERROR_HANDLE_EOF) throw win_error("GetOverlappedResult", error);
    }
  }
#else
  int native = static_cast<int>(fd);
  while (done < len) {
    ssize_t got = ::pread(native, buf + done, len - done, off + done);
    if (got < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error(std::string("pread: ") + std::strerror(errno));
    }
    if (got == 0) break;
    done += got;
  }
#endif
  if (done < need)
    throw std::runtime_error("short read at offset " + std::to_string(off) + ": got " +
                             std::to_string(done) + " of " + std::to_string(need));
}

class TableFile {
 public:
  explicit TableFile(const std::string &path) {
#if defined(_WIN32)
    const std::wstring wpath = wide_path(path);
    constexpr DWORD share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    constexpr DWORD common = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
    handle_ = CreateFileW(wpath.c_str(), GENERIC_READ, share, nullptr, OPEN_EXISTING,
                          common | FILE_FLAG_NO_BUFFERING, nullptr);
    direct_ = handle_ != INVALID_HANDLE_VALUE;
    if (direct_ && !no_buffering_reason(handle_).empty()) {
      CloseHandle(handle_);
      handle_ = INVALID_HANDLE_VALUE;
      direct_ = false;
    }
    if (handle_ == INVALID_HANDLE_VALUE) {
      handle_ = CreateFileW(wpath.c_str(), GENERIC_READ, share, nullptr, OPEN_EXISTING, common, nullptr);
      direct_ = false;
    }
    if (handle_ == INVALID_HANDLE_VALUE) throw win_error(path, GetLastError());
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(handle_, &size)) {
      DWORD error = GetLastError();
      CloseHandle(handle_);
      handle_ = INVALID_HANDLE_VALUE;
      throw win_error(path + ": GetFileSizeEx", error);
    }
    size_ = size.QuadPart;
#else
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    direct_ = fd_ >= 0;
    if (fd_ < 0) {
      fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
      direct_ = false;
    }
    if (fd_ < 0) throw std::runtime_error(path + ": " + std::strerror(errno));
    struct stat st{};
    if (fstat(fd_, &st) != 0) {
      ::close(fd_);
      throw std::runtime_error(path + ": fstat: " + std::strerror(errno));
    }
    size_ = st.st_size;
    if (!direct_) posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
#endif
  }

  ~TableFile() {
#if defined(_WIN32)
    if (handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
#else
    if (fd_ >= 0) ::close(fd_);
#endif
  }

  TableFile(const TableFile &) = delete;
  TableFile &operator=(const TableFile &) = delete;

  bool direct_io() const { return direct_; }
  NativeFd native_fd() const {
#if defined(_WIN32)
    return reinterpret_cast<NativeFd>(handle_);
#else
    return static_cast<NativeFd>(fd_);
#endif
  }
  int64_t size() const { return size_; }

  void discard_cache(int64_t off, int64_t len) const {
#if !defined(_WIN32)
    if (!direct_) posix_fadvise(fd_, off, len, POSIX_FADV_DONTNEED);
#else
    (void)off;
    (void)len;
#endif
  }

 private:
#if defined(_WIN32)
  HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
  int fd_ = -1;
#endif
  bool direct_ = false;
  int64_t size_ = 0;
};

// ---- BatchReader: platform seam for parallel positioned reads ----

// Pipelined: at most capacity() reads in flight; wait_one() returns a finished tag to refill.
class BatchReader {
 public:
  virtual ~BatchReader() = default;
  virtual const char *name() const = 0;
  virtual unsigned capacity() const = 0;
  virtual void attach(NativeFd fd) { (void)fd; }
  virtual void submit(unsigned tag, NativeFd fd, uint8_t *buf, int64_t len, int64_t need,
                      int64_t off) = 0;
  virtual unsigned wait_one() = 0;
  // reap every in-flight read so stale completions cannot leak into the next fill
  virtual void drain() noexcept = 0;
};

class ThreadPoolBatchReader final : public BatchReader {
 public:
  ThreadPoolBatchReader() {
    const unsigned n = std::max(1u, std::min(kReaderThreads, std::thread::hardware_concurrency()));
    for (unsigned i = 0; i < n; i++) workers_.emplace_back([this] { work(); });
  }

  ~ThreadPoolBatchReader() override {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    work_cv_.notify_all();
    for (auto &w : workers_) w.join();
  }

  const char *name() const override { return "pread-pool"; }
  unsigned capacity() const override { return kBatchEntries; }

  void submit(unsigned tag, NativeFd fd, uint8_t *buf, int64_t len, int64_t need,
              int64_t off) override {
    {
      std::lock_guard<std::mutex> lock(mu_);
      queue_.push_back(Req{tag, fd, buf, len, need, off});
      in_flight_++;
    }
    work_cv_.notify_one();
  }

  unsigned wait_one() override {
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [this] { return !done_.empty(); });
    Done d = std::move(done_.front());
    done_.pop_front();
    in_flight_--;
    if (!d.error.empty()) throw std::runtime_error(d.error);
    return d.tag;
  }

  void drain() noexcept override {
    // wait out all in-flight reads: a late worker write must not race the slot's reuse
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [this] { return done_.size() == in_flight_; });
    in_flight_ = 0;
    done_.clear();
  }

 private:
  struct Req {
    unsigned tag;
    NativeFd fd;
    uint8_t *buf;
    int64_t len;
    int64_t need;
    int64_t off;
  };
  struct Done {
    unsigned tag;
    std::string error;
  };

  void work() {
    for (;;) {
      Req r;
      {
        std::unique_lock<std::mutex> lock(mu_);
        work_cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
        if (stop_) return;
        r = queue_.front();
        queue_.pop_front();
      }
      Done d{r.tag, {}};
      try {
        pread_min(r.fd, r.buf, r.len, r.need, r.off);
      } catch (const std::exception &e) {
        d.error = e.what();
      }
      {
        std::lock_guard<std::mutex> lock(mu_);
        done_.push_back(std::move(d));
      }
      done_cv_.notify_one();
    }
  }

  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable work_cv_, done_cv_;
  std::deque<Req> queue_;
  std::deque<Done> done_;
  size_t in_flight_ = 0;
  bool stop_ = false;
};

#if PLE_HAS_IO_URING

// Minimal single-issuer io_uring: submit up to `entries` reads, wait for all.
class IoUringBatchReader final : public BatchReader {
 public:
  IoUringBatchReader() = default;

  bool init(unsigned entries) {
    struct io_uring_params p{};
    fd_ = (int)syscall(__NR_io_uring_setup, entries, &p);
    if (fd_ < 0) return false;
    sq_size_ = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
    cq_size_ = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) sq_size_ = cq_size_ = std::max(sq_size_, cq_size_);
    sq_ptr_ = mmap(nullptr, sq_size_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_,
                   IORING_OFF_SQ_RING);
    if (sq_ptr_ == MAP_FAILED) return false;
    cq_ptr_ = (p.features & IORING_FEAT_SINGLE_MMAP)
                  ? sq_ptr_
                  : mmap(nullptr, cq_size_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                         fd_, IORING_OFF_CQ_RING);
    if (cq_ptr_ == MAP_FAILED) return false;
    sqes_size_ = p.sq_entries * sizeof(io_uring_sqe);
    sqes_ = (io_uring_sqe *)mmap(nullptr, sqes_size_, PROT_READ | PROT_WRITE,
                                 MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_SQES);
    if (sqes_ == MAP_FAILED) return false;

    auto at = [&](void *base, uint32_t off) { return (uint8_t *)base + off; };
    sq_tail_ = (uint32_t *)at(sq_ptr_, p.sq_off.tail);
    sq_mask_ = (uint32_t *)at(sq_ptr_, p.sq_off.ring_mask);
    sq_array_ = (uint32_t *)at(sq_ptr_, p.sq_off.array);
    cq_head_ = (uint32_t *)at(cq_ptr_, p.cq_off.head);
    cq_tail_ = (uint32_t *)at(cq_ptr_, p.cq_off.tail);
    cq_mask_ = (uint32_t *)at(cq_ptr_, p.cq_off.ring_mask);
    cqes_ = (io_uring_cqe *)at(cq_ptr_, p.cq_off.cqes);
    entries_ = p.sq_entries;
    lens_.assign(entries_, 0);
    sq_shadow_tail_ = *sq_tail_;
    return true;
  }

  ~IoUringBatchReader() override {
    if (sqes_ && sqes_ != MAP_FAILED) munmap(sqes_, sqes_size_);
    if (cq_ptr_ && cq_ptr_ != MAP_FAILED && cq_ptr_ != sq_ptr_) munmap(cq_ptr_, cq_size_);
    if (sq_ptr_ && sq_ptr_ != MAP_FAILED) munmap(sq_ptr_, sq_size_);
    if (fd_ >= 0) ::close(fd_);
  }

  const char *name() const override { return "io_uring"; }
  unsigned capacity() const override { return entries_; }

  void submit(unsigned tag, NativeFd fd, uint8_t *buf, int64_t len, int64_t need,
              int64_t off) override {
    io_uring_sqe *sqe = &sqes_[sq_shadow_tail_ & *sq_mask_];
    std::memset(sqe, 0, sizeof(*sqe));
    sqe->opcode = IORING_OP_READ;
    sqe->fd = static_cast<int>(fd);
    sqe->addr = (uint64_t)(uintptr_t)buf;
    sqe->len = (uint32_t)len;
    sqe->off = (uint64_t)off;
    sqe->user_data = tag;
    sq_array_[sq_shadow_tail_ & *sq_mask_] = sq_shadow_tail_ & *sq_mask_;
    sq_shadow_tail_++;
    __atomic_store_n(sq_tail_, sq_shadow_tail_, __ATOMIC_RELEASE);
    lens_[tag] = need;
    to_submit_++;
    in_flight_++;
  }

  unsigned wait_one() override {
    for (;;) {
      uint32_t head = *cq_head_;
      uint32_t ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
      if (head != ctail) {
        const io_uring_cqe &cqe = cqes_[head & *cq_mask_];
        const unsigned tag = (unsigned)cqe.user_data;
        const int res = cqe.res;
        __atomic_store_n(cq_head_, head + 1, __ATOMIC_RELEASE);
        in_flight_--;
        if (res < 0)
          throw std::runtime_error(std::string("io_uring read: ") + std::strerror(-res));
        if (res < lens_[tag]) throw std::runtime_error("io_uring short read");
        return tag;
      }
      const unsigned to_submit = to_submit_;
      long rc = syscall(__NR_io_uring_enter, fd_, to_submit, 1, IORING_ENTER_GETEVENTS, nullptr, 0);
      if (rc < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error(std::string("io_uring_enter: ") + std::strerror(errno));
      }
      // partial submission is legal (signal, transient alloc); the rest stay in the ring
      to_submit_ = to_submit - (unsigned)rc;
    }
  }

  void drain() noexcept override {
    while (in_flight_ > 0) {
      uint32_t head = *cq_head_;
      uint32_t ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
      if (head != ctail) {
        __atomic_store_n(cq_head_, head + 1, __ATOMIC_RELEASE);
        in_flight_--;
        continue;
      }
      const unsigned to_submit = to_submit_;
      long rc = syscall(__NR_io_uring_enter, fd_, to_submit, 1, IORING_ENTER_GETEVENTS, nullptr, 0);
      if (rc < 0) {
        if (errno != EINTR) return;
        continue;
      }
      to_submit_ = to_submit - (unsigned)rc;
    }
  }

 private:
  int fd_ = -1;
  void *sq_ptr_ = nullptr, *cq_ptr_ = nullptr;
  io_uring_sqe *sqes_ = nullptr;
  size_t sq_size_ = 0, cq_size_ = 0, sqes_size_ = 0;
  uint32_t *sq_tail_ = nullptr, *sq_mask_ = nullptr, *sq_array_ = nullptr;
  uint32_t *cq_head_ = nullptr, *cq_tail_ = nullptr, *cq_mask_ = nullptr;
  io_uring_cqe *cqes_ = nullptr;
  unsigned entries_ = 0;
  uint32_t sq_shadow_tail_ = 0;
  unsigned to_submit_ = 0;
  unsigned in_flight_ = 0;
  std::vector<int64_t> lens_;
};

#endif  // PLE_HAS_IO_URING

#if defined(_WIN32)
// How long drain() waits for one completion packet that a finished read still owes the port.
// Safety never depends on this: the reads are already terminal when the loop runs.
constexpr DWORD kDrainPacketWaitMs = 5000;

// The io_uring analogue: one OVERLAPPED per bounce slot, every file bound to one private
// completion port. wait_one() takes its ready tag from the port, but drain() needs a stronger
// guarantee than packet delivery -- PleStore frees the bounce buffer right after the reader dies,
// so no OVERLAPPED may still be referenced by the kernel when drain() returns. Each OVERLAPPED
// therefore also carries its own event, which CancelIoEx + GetOverlappedResult(wait) turn into a
// per-slot terminal state independent of the port.
class IocpBatchReader final : public BatchReader {
 public:
  IocpBatchReader() = default;
  IocpBatchReader(const IocpBatchReader &) = delete;
  IocpBatchReader &operator=(const IocpBatchReader &) = delete;
  IocpBatchReader(IocpBatchReader &&) = delete;
  IocpBatchReader &operator=(IocpBatchReader &&) = delete;

  bool init() {
    for (unsigned tag = 0; tag < slots_.size(); tag++) {
      slots_[tag].tag = tag;
      slots_[tag].ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
      if (slots_[tag].ov.hEvent == nullptr) return false;
    }
    port_ = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 0);
    return port_ != nullptr;
  }

  ~IocpBatchReader() override {
    drain();
    if (port_ != nullptr) CloseHandle(port_);
    for (Slot &slot : slots_)
      if (slot.ov.hEvent != nullptr) CloseHandle(slot.ov.hEvent);
  }

  const char *name() const override { return "iocp"; }
  unsigned capacity() const override { return kBatchEntries; }

  void attach(NativeFd fd) override {
    HANDLE h = reinterpret_cast<HANDLE>(fd);
    if (CreateIoCompletionPort(h, port_, 0, 0) != port_)
      throw win_error("CreateIoCompletionPort(file)", GetLastError());
  }

  void submit(unsigned tag, NativeFd fd, uint8_t *buf, int64_t len, int64_t need,
              int64_t off) override {
    if (unclaimed_)
      throw std::runtime_error("IOCP port holds unclaimed completions; recreate the store");
    if (tag >= slots_.size()) throw std::runtime_error("IOCP tag out of range");
    Slot &slot = slots_[tag];
    if (slot.active) throw std::runtime_error("IOCP slot reused while active");
    HANDLE event = slot.ov.hEvent;
    slot.ov = OVERLAPPED{};
    slot.ov.hEvent = event;
    slot.ov.Offset = static_cast<DWORD>(static_cast<uint64_t>(off) & 0xffffffffu);
    slot.ov.OffsetHigh = static_cast<DWORD>(static_cast<uint64_t>(off) >> 32);
    slot.need = need;
    slot.posted = false;
    slot.file = reinterpret_cast<HANDLE>(fd);
    ResetEvent(event);
    if (!ReadFile(slot.file, buf, static_cast<DWORD>(len), nullptr, &slot.ov)) {
      const DWORD error = GetLastError();
      if (error == ERROR_HANDLE_EOF) {
        // Nothing was started, so nothing will ever touch buf; hand wait_one() a synthetic
        // packet so this reports as a short read in submit order like every other failure.
        slot.posted = true;
        slot.active = true;
        if (!PostQueuedCompletionStatus(port_, 0, 0, &slot.ov)) {
          const DWORD post_error = GetLastError();
          retire(slot);
          throw win_error("PostQueuedCompletionStatus", post_error);
        }
        return;
      }
      if (error != ERROR_IO_PENDING) throw win_error("ReadFile(IOCP)", error);
    }
    // Synchronous success still queues a packet: FILE_SKIP_COMPLETION_PORT_ON_SUCCESS is unset.
    slot.active = true;
  }

  unsigned wait_one() override {
    for (;;) {
      DWORD transferred = 0;
      ULONG_PTR key = 0;
      OVERLAPPED *ov = nullptr;
      const BOOL ok = GetQueuedCompletionStatus(port_, &transferred, &key, &ov, INFINITE);
      // GetLastError() first: every later Win32 call would overwrite the read's status.
      const DWORD error = ok ? ERROR_SUCCESS : GetLastError();
      (void)key;
      if (ov == nullptr) throw win_error("GetQueuedCompletionStatus", error);
      Slot *slot = slot_of(ov);
      // A packet drain() could not claim in time belongs to a read that is already terminal;
      // skipping it is the only correct reading, and submit() has refused to reuse the slot.
      if (slot == nullptr || !slot->active) continue;
      const unsigned tag = slot->tag;
      const int64_t need = slot->need;
      const bool posted = slot->posted;
      retire(*slot);
      if (!ok && error != ERROR_HANDLE_EOF) throw win_error("IOCP read", error);
      if (posted || static_cast<int64_t>(transferred) < need)
        throw std::runtime_error("IOCP short read: got " + std::to_string(transferred) + " of " +
                                 std::to_string(need));
      return tag;
    }
  }

  // Post-condition: the kernel references none of these OVERLAPPEDs (nor the bounce slots they
  // read into) any more, so the caller may free the bounce buffer. Cancel every started read,
  // then wait each one out on its own event; only then take back the packets they owe the port.
  void drain() noexcept override {
    if (port_ == nullptr) return;
    for (Slot &slot : slots_)
      if (slot.active && !slot.posted) CancelIoEx(slot.file, &slot.ov);
    size_t owed = 0;
    for (Slot &slot : slots_) {
      if (!slot.active) continue;
      if (!slot.posted) {
        DWORD transferred = 0;
        // bWait=TRUE on this slot's own event, so the wait cannot be satisfied by some other
        // read on the same file. It returns once the OVERLAPPED is complete or aborted; the
        // result is irrelevant here, reaching a terminal state is the whole point.
        GetOverlappedResult(slot.file, &slot.ov, &transferred, TRUE);
      }
      owed++;
      retire(slot);
    }
    while (owed > 0) {
      DWORD transferred = 0;
      ULONG_PTR key = 0;
      OVERLAPPED *ov = nullptr;
      GetQueuedCompletionStatus(port_, &transferred, &key, &ov, kDrainPacketWaitMs);
      // No packet dequeued (timeout, or a port that has stopped delivering). Every read is
      // already terminal, so this is a bookkeeping miss, not a use-after-free -- but the leftover
      // packet would be delivered to whichever fill reuses that slot, so poison the reader
      // instead. Unreachable while the port is healthy: each read queues exactly one packet.
      if (ov == nullptr) break;
      owed--;
    }
    unclaimed_ = unclaimed_ || owed > 0;
  }

 private:
  struct Slot {
    OVERLAPPED ov{};
    unsigned tag = 0;
    int64_t need = 0;
    HANDLE file = INVALID_HANDLE_VALUE;
    bool active = false;
    bool posted = false;  // synthetic completion, no I/O ever started
  };
  static_assert(offsetof(Slot, ov) == 0, "OVERLAPPED must be the first IOCP slot field");

  // `active` alone tracks outstanding work: a separate counter could disagree with it, and this
  // one cannot underflow or leave drain() waiting for a completion that already arrived.
  void retire(Slot &slot) noexcept {
    slot.active = false;
    slot.posted = false;
  }

  Slot *slot_of(OVERLAPPED *ov) noexcept {
    const auto base = reinterpret_cast<std::uintptr_t>(slots_.data());
    const auto raw = reinterpret_cast<std::uintptr_t>(ov);
    if (raw < base) return nullptr;
    const std::uintptr_t delta = raw - base;
    if (delta % sizeof(Slot) != 0 || delta / sizeof(Slot) >= slots_.size()) return nullptr;
    return slots_.data() + delta / sizeof(Slot);
  }

  HANDLE port_ = nullptr;
  std::array<Slot, kBatchEntries> slots_{};
  bool unclaimed_ = false;
};
#endif

std::unique_ptr<BatchReader> make_batch_reader(bool use_io_uring) {
#if defined(_WIN32)
  if (use_io_uring) {
    auto iocp = std::make_unique<IocpBatchReader>();
    if (iocp->init()) return iocp;
  }
#elif PLE_HAS_IO_URING
  if (use_io_uring) {
    auto ring = std::make_unique<IoUringBatchReader>();
    if (ring->init(kBatchEntries)) return ring;
  }
#else
  (void)use_io_uring;
#endif
  return std::make_unique<ThreadPoolBatchReader>();
}

// ---- row store (platform-free) ----

int64_t wrap_mul(int64_t a, int64_t b) {
  return (int64_t)((uint64_t)a * (uint64_t)b);
}

int64_t pos_mod(int64_t v, int64_t m) {
  int64_t r = v % m;
  return r < 0 ? r + m : r;
}

class PleStore {
  struct Extent {
    const TableFile *file;
    int64_t base;
  };

 public:
  PleStore(std::vector<std::string> paths, std::vector<int64_t> extent_file,
           std::vector<int64_t> extent_base, int64_t rows_per_extent, int64_t row_bytes,
           int64_t row_stride, std::vector<int64_t> multipliers, std::vector<int64_t> head_vocab_sizes,
           std::vector<int64_t> head_offsets, int64_t eos_token_id, bool use_io_uring)
      : row_bytes_(row_bytes),
        row_stride_(row_stride),
        rows_per_extent_(rows_per_extent),
        mult_(std::move(multipliers)),
        sizes_(std::move(head_vocab_sizes)),
        offsets_(std::move(head_offsets)),
        eos_(eos_token_id) {
    if (mult_.size() != 3 || sizes_.size() != offsets_.size() || sizes_.empty())
      throw std::runtime_error("PLE hash geometry: want 3 multipliers and equal-length head tables");
    if (row_bytes_ > kPage)
      throw std::runtime_error("PLE row_bytes " + std::to_string(row_bytes_) +
                               " exceeds a page; bounce slots assume one-page rows");
    for (const std::string &p : paths)
      files_.push_back(std::make_unique<TableFile>(p));
    const int64_t extent_bytes = (rows_per_extent_ - 1) * row_stride_ + row_bytes_;
    for (size_t e = 0; e < extent_file.size(); e++) {
      const size_t fi = (size_t)extent_file.at(e);
      const int64_t base = extent_base.at(e);
      if (base + extent_bytes > files_.at(fi)->size())
        throw std::runtime_error(paths[fi] + ": extent needs " +
                                 std::to_string(base + extent_bytes) + " bytes, file has " +
                                 std::to_string(files_[fi]->size()));
      extents_.push_back(Extent{files_[fi].get(), base});
    }
    reader_ = make_batch_reader(use_io_uring);
    for (const auto &file : files_) reader_->attach(file->native_fd());
    bounce_ = page_aligned_alloc((size_t)reader_->capacity() * kSpanMax);
  }

  ~PleStore() { close(); }

  PleStore(const PleStore &) = delete;
  PleStore &operator=(const PleStore &) = delete;

  // Release the reader and the checkpoint files without waiting for the garbage collector: on
  // Windows the shard handles live as long as the store, which blocks anything that wants the
  // checkpoint directory exclusively. Idempotent, and reader first -- a read that is still
  // running must not land in freed bounce memory, and its file must outlive it.
  void close() noexcept {
    reader_.reset();
    if (bounce_ != nullptr) {
      page_aligned_free(bounce_);
      bounce_ = nullptr;
    }
    pending_.clear();
    pending_index_.clear();
    extents_.clear();
    files_.clear();
    closed_ = true;
  }

  bool closed() const { return closed_; }

  // Row ids for the token at w[2] with context (w[0], w[1]); mirrors NGramEmbedding.row_ids incl. the eos barrier.
  void hash_rows(const int64_t *w, int64_t *rows) {
    const int64_t prev1 = w[1];
    const int64_t prev2 = prev1 == eos_ ? eos_ : w[0];
    const int64_t bigram = wrap_mul(w[2], mult_[0]) ^ wrap_mul(prev1, mult_[1]);
    const int64_t trigram = bigram ^ wrap_mul(prev2, mult_[2]);
    const size_t half = sizes_.size() / 2;
    for (size_t h = 0; h < sizes_.size(); h++)
      rows[h] = pos_mod(h < half ? bigram : trigram, sizes_[h]) + offsets_[h];
  }

  // Hash and queue one run: tokens_addr holds n+2 ids, the leading two are context. No I/O until flush().
  void stage(uintptr_t tokens_addr, int64_t n, uintptr_t staging_addr) {
    require_open("stage");
    const int64_t *tokens = reinterpret_cast<const int64_t *>(tokens_addr);
    uint8_t *staging = reinterpret_cast<uint8_t *>(staging_addr);
    const size_t heads = sizes_.size();
    std::vector<int64_t> rows(heads);
    for (int64_t i = 0; i < n; i++) {
      hash_rows(tokens + i, rows.data());
      for (size_t h = 0; h < heads; h++)
        request_row(rows[h], staging + ((size_t)i * heads + h) * row_bytes_);
    }
  }

  // One batched disk round for everything staged; signals even when nothing was.
  void flush(uintptr_t signal_addr) {
    require_open("flush");
    flush_pending();
    if (signal_addr) signal_flag(signal_addr);
  }

  std::string io_backend() const {
    require_open("io_backend");
    size_t direct = 0;
    for (const auto &f : files_) direct += f->direct_io() ? 1 : 0;
    std::string s = reader_->name();
#if defined(_WIN32)
    if (direct == files_.size()) return s + ", NO_BUFFERING";
#else
    if (direct == files_.size()) return s + ", O_DIRECT";
#endif
    return s + ", buffered " + std::to_string(files_.size() - direct) + "/" +
           std::to_string(files_.size()) + " files";
  }

 private:
  struct Pending {
    const TableFile *file;
    int64_t read_off;
    int64_t read_len;
    int64_t row_off;  // row payload start inside the read buffer
    std::vector<uint8_t *> dsts;
  };

  void require_open(const char *what) const {
    if (closed_) throw std::runtime_error(std::string("PleStore is closed: ") + what);
  }

  // Queue dst on this fill's pending batch; duplicate rows fan out from one read.
  void request_row(int64_t row_id, uint8_t *dst) {
    auto pit = pending_index_.find(row_id);
    if (pit != pending_index_.end()) {
      pending_[pit->second].dsts.push_back(dst);
      return;
    }
    const Extent &ext = extents_[row_id / rows_per_extent_];
    const int64_t off = ext.base + (row_id % rows_per_extent_) * row_stride_;
    Pending p{ext.file, off, row_bytes_, 0, {dst}};
    if (ext.file->direct_io()) {
      // full aligned span even past EOF; truncating would break direct-I/O alignment
      p.read_off = off & ~(kPage - 1);
      p.row_off = off - p.read_off;
      p.read_len = ((off + row_bytes_ + kPage - 1) & ~(kPage - 1)) - p.read_off;
    }
    pending_index_.emplace(row_id, pending_.size());
    pending_.push_back(std::move(p));
  }

  // Read every pending row in reader-capacity batches and fan out the copies.
  void flush_pending() {
    if (pending_.empty()) return;
    struct Cleanup {
      PleStore *s;
      ~Cleanup() {
        s->pending_.clear();
        s->pending_index_.clear();
      }
    } cleanup{this};

    const unsigned cap = reader_->capacity();
    const size_t total = pending_.size();
    std::vector<size_t> tag_pending(cap);
    size_t next = 0;
    auto submit_slot = [&](unsigned tag) {
      const Pending &p = pending_[next];
      tag_pending[tag] = next++;
      reader_->submit(tag, p.file->native_fd(), bounce_ + (size_t)tag * kSpanMax, p.read_len,
                      p.row_off + row_bytes_, p.read_off);
    };
    try {
      for (unsigned tag = 0; tag < std::min((size_t)cap, total); tag++) submit_slot(tag);
      for (size_t completed = 0; completed < total; completed++) {
        const unsigned tag = reader_->wait_one();
        const Pending &p = pending_[tag_pending[tag]];
        const uint8_t *row = bounce_ + (size_t)tag * kSpanMax + p.row_off;
        for (uint8_t *dst : p.dsts) std::memcpy(dst, row, row_bytes_);
        p.file->discard_cache(p.read_off, p.read_len);
        if (next < total) submit_slot(tag);
      }
    } catch (...) {
      reader_->drain();
      throw;
    }
  }

  int64_t row_bytes_, row_stride_, rows_per_extent_;
  std::vector<int64_t> mult_, sizes_, offsets_;
  int64_t eos_;
  std::vector<std::unique_ptr<TableFile>> files_;
  std::vector<Extent> extents_;
  std::unique_ptr<BatchReader> reader_;
  uint8_t *bounce_ = nullptr;

  std::vector<Pending> pending_;
  std::unordered_map<int64_t, size_t> pending_index_;
  bool closed_ = false;
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  py::class_<PleStore>(m, "PleStore")
      .def(py::init<std::vector<std::string>, std::vector<int64_t>, std::vector<int64_t>,
                    int64_t, int64_t, int64_t, std::vector<int64_t>,
                    std::vector<int64_t>, std::vector<int64_t>, int64_t, bool>(),
           py::arg("paths"), py::arg("extent_file"), py::arg("extent_base"),
           py::arg("rows_per_extent"), py::arg("row_bytes"), py::arg("row_stride"),
           py::arg("multipliers"),
           py::arg("head_vocab_sizes"), py::arg("head_offsets"), py::arg("eos_token_id"),
           py::arg("use_io_uring") = true)
      .def("stage", &PleStore::stage, py::arg("tokens_addr"), py::arg("n"),
           py::arg("staging_addr"), py::call_guard<py::gil_scoped_release>())
      .def("flush", &PleStore::flush, py::arg("signal_addr") = 0,
           py::call_guard<py::gil_scoped_release>())
      .def("io_backend", &PleStore::io_backend)
      // drain() can block on outstanding reads, so give up the GIL like flush() does
      .def("close", &PleStore::close, py::call_guard<py::gil_scoped_release>())
      .def("closed", &PleStore::closed);
  m.def("memop_write", &memop_write, py::arg("stream"), py::arg("addr"), py::arg("value"));
  m.def("memop_wait_geq", &memop_wait_geq, py::arg("stream"), py::arg("addr"), py::arg("value"));
  m.def("memop_wait_reset", &memop_wait_reset, py::arg("stream"), py::arg("flag_addr"));
  m.def("signal_flag", &signal_flag, py::arg("flag_addr"));
  m.def("memops_supported", &memops_supported, py::arg("device_ordinal"));
  m.def("direct_io_status", &direct_io_status, py::arg("path"));
}
