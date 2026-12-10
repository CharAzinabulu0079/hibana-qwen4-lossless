// SPDX-License-Identifier: Apache-2.0
// PLE table rows from the host shards in one call, without the GIL, in two passes: preadv2(RWF_NOWAIT) copies every
// cached row (a syscall that never blocks), then the rows it left are read blocking, one per pool thread, so the
// misses' NVMe latencies overlap however few rows the call has.
//
// Also implements PleLruDir: SlackTier (arXiv:2611.13413) 8-way set-associative exact LRU directory for a bounded
// GPU row-level PLE cache (~1 GiB), resolving row IDs to GPU slot indices and reading only cache misses from NVMe.
#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <sys/uio.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <vector>

#ifndef RWF_NOWAIT
#define RWF_NOWAIT 0x00000008
#endif

namespace {

constexpr int64_t kChunk = 4;  // rows a worker claims at a time in the non-blocking pass
constexpr int64_t kRowsPerHelper = 16;  // rows per woken helper thread in the non-blocking pass
constexpr int64_t kLruWays = 8;

struct Job {
  const int32_t* fds;
  const int64_t* offsets;  // byte offset of each shard's first row in its file
  const int64_t* shard;
  const int64_t* local;
  uint8_t* out;
  int64_t n;
  int64_t row_bytes;
  int64_t* missed;  // rows the non-blocking pass left, read blocking in the second pass
  bool blocking = false;  // the second pass: next indexes `missed`
  std::atomic<int64_t> nmissed{0};
  std::atomic<int64_t> next{0};
  std::atomic<int64_t> hits{0};
  std::atomic<int64_t> misses{0};
  std::atomic<int64_t> errors{0};
};

std::atomic<bool> g_nowait{true};  // cleared when the filesystem refuses RWF_NOWAIT (ZFS: EOPNOTSUPP)

bool read_full(int fd, uint8_t* dst, int64_t size, int64_t off) {
  int64_t got = 0;
  while (got < size) {
    ssize_t r = pread(fd, dst + got, size - got, off + got);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    got += r;
  }
  return true;
}

void work(Job* job) {
  const int64_t rb = job->row_bytes;
  int64_t hits = 0, misses = 0, errors = 0;
  if (job->blocking) {  // one row at a time: each is an NVMe read
    const int64_t m = job->nmissed.load();
    for (int64_t k; (k = job->next.fetch_add(1)) < m;) {
      const int64_t i = job->missed[k], s = job->shard[i];
      if (read_full(job->fds[s], job->out + i * rb, rb, job->offsets[s] + job->local[i] * rb)) {
        ++misses;
      } else {
        ++errors;
      }
    }
  } else {
    for (;;) {
      int64_t lo = job->next.fetch_add(kChunk);
      if (lo >= job->n) break;
      int64_t hi = std::min(lo + kChunk, job->n);
      for (int64_t i = lo; i < hi; ++i) {
        const int64_t s = job->shard[i];
        struct iovec iov = {job->out + i * rb, static_cast<size_t>(rb)};
        ssize_t r = g_nowait.load(std::memory_order_relaxed)
                        ? preadv2(job->fds[s], &iov, 1, job->offsets[s] + job->local[i] * rb, RWF_NOWAIT) : -1;
        if (r == rb) {
          ++hits;
          continue;
        }
        if (r < 0 && errno == EOPNOTSUPP) g_nowait.store(false);
        // EAGAIN (not cached), a short read (a row across a page boundary, half cached): the blocking pass reads it
        job->missed[job->nmissed.fetch_add(1)] = i;
      }
    }
  }
  job->hits += hits;
  job->misses += misses;
  job->errors += errors;
}

class Pool {
 public:
  explicit Pool(int threads) {
    for (int t = 0; t < threads; ++t) workers_.emplace_back([this] { loop(); });
  }

  // Runs `job` on `helpers` workers (at most the pool's) and the calling thread; returns when all rows are read.
  // Only the helpers wake. One call at a time: concurrent callers wait their turn.
  void run(Job* job, int helpers) {
    std::lock_guard<std::mutex> call(call_mu_);
    helpers = std::min(helpers, static_cast<int>(workers_.size()));
    if (helpers > 0) {
      std::unique_lock<std::mutex> lock(mu_);
      job_ = job;
      tickets_ = helpers;
      pending_ = helpers;
    }
    for (int i = 0; i < helpers; ++i) cv_.notify_one();
    work(job);
    if (helpers > 0) {
      std::unique_lock<std::mutex> lock(mu_);
      done_.wait(lock, [this] { return pending_ == 0; });
    }
  }

 private:
  void loop() {
    for (;;) {
      Job* job;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] { return tickets_ > 0; });
        --tickets_;
        job = job_;
      }
      work(job);
      std::unique_lock<std::mutex> lock(mu_);
      if (--pending_ == 0) done_.notify_one();
    }
  }

  std::mutex call_mu_, mu_;
  std::condition_variable cv_, done_;
  Job* job_ = nullptr;
  int tickets_ = 0;
  int pending_ = 0;
  std::vector<std::thread> workers_;
};

Pool* pool(int threads) {
  static std::mutex mu;
  static Pool* instance = nullptr;
  std::lock_guard<std::mutex> lock(mu);
  if (!instance) instance = new Pool(threads);  // leaked on exit so static destruction never races blocked workers
  return instance;
}

void run_gather_job(const int32_t* fds, const int64_t* offsets, const int64_t* shard, const int64_t* local,
                    uint8_t* out, int64_t n, int64_t row_bytes, int64_t threads,
                    int64_t& out_hits, int64_t& out_misses, int64_t& out_errors) {
  if (n <= 0) {
    out_hits = out_misses = out_errors = 0;
    return;
  }
  Job job;
  job.fds = fds;
  job.offsets = offsets;
  job.shard = shard;
  job.local = local;
  job.out = out;
  job.n = n;
  job.row_bytes = row_bytes;
  std::vector<int64_t> missed(n);
  job.missed = missed.data();
  Pool* p = pool(static_cast<int>(threads));
  p->run(&job, static_cast<int>(std::min<int64_t>((n + kRowsPerHelper - 1) / kRowsPerHelper - 1, threads)));
  const int64_t m = job.nmissed.load();
  if (m > 0) {
    job.blocking = true;
    job.next = 0;
    p->run(&job, static_cast<int>(std::min<int64_t>(m - 1, threads)));
  }
  out_hits = job.hits.load();
  out_misses = job.misses.load();
  out_errors = job.errors.load();
}

std::tuple<int64_t, int64_t, int64_t> gather(torch::Tensor fds, torch::Tensor offsets, torch::Tensor shard,
                                             torch::Tensor local, torch::Tensor out, int64_t threads) {
  TORCH_CHECK(fds.device().is_cpu() && offsets.device().is_cpu() && shard.device().is_cpu() && local.device().is_cpu() && out.device().is_cpu(),
              "PLE gather tensors must be on the host");
  TORCH_CHECK(fds.dtype() == torch::kInt32 && offsets.dtype() == torch::kInt64, "fds int32, offsets int64");
  TORCH_CHECK(shard.dtype() == torch::kInt64 && local.dtype() == torch::kInt64, "shard and local rows int64");
  TORCH_CHECK(out.dtype() == torch::kUInt8 && out.dim() == 2 && out.is_contiguous(), "out uint8 [n, row_bytes], contiguous");
  TORCH_CHECK(shard.numel() == out.size(0) && local.numel() == out.size(0), "one shard and local row per output row");
  TORCH_CHECK(fds.is_contiguous() && offsets.is_contiguous() && shard.is_contiguous() && local.is_contiguous(), "contiguous inputs");
  int64_t hits = 0, misses = 0, errors = 0;
  if (out.size(0) > 0) {
    pybind11::gil_scoped_release release;
    run_gather_job(fds.data_ptr<int32_t>(), offsets.data_ptr<int64_t>(), shard.data_ptr<int64_t>(),
                   local.data_ptr<int64_t>(), out.data_ptr<uint8_t>(), out.size(0), out.size(1), threads,
                   hits, misses, errors);
  }
  return {hits, misses, errors};
}

inline void touch_lru(uint64_t& order, int way) {
  int pos = 0;
  for (int p = 0; p < kLruWays; ++p) {
    if (static_cast<int>((order >> (p * 8)) & 0xFFULL) == way) {
      pos = p;
      break;
    }
  }
  if (pos == 0) return;
  const uint64_t low_mask = (1ULL << (pos * 8)) - 1ULL;
  const uint64_t high_mask = (pos == kLruWays - 1) ? 0ULL : (~0ULL << ((pos + 1) * 8));
  order = (order & high_mask) | ((order & low_mask) << 8) | static_cast<uint64_t>(way);
}

inline int64_t hash_set(int64_t rid, int64_t num_sets) {
  uint64_t h = static_cast<uint64_t>(rid) * 0x9E3779B97F4A7C15ULL;
  h ^= h >> 30;
  h *= 0xBF58476D1CE4E5B9ULL;
  h ^= h >> 27;
  return static_cast<int64_t>(h % static_cast<uint64_t>(num_sets));
}

class PleLruDir {
 public:
  PleLruDir(int64_t num_sets, int64_t max_overflow)
      : num_sets_(num_sets),
        max_overflow_(max_overflow),
        tags_(static_cast<size_t>(num_sets * kLruWays), -1),
        lru_(static_cast<size_t>(num_sets), 0x0706050403020100ULL),
        epoch_(static_cast<size_t>(num_sets * kLruWays), 0) {
    if (num_sets <= 0 || max_overflow <= 0) {
      throw std::invalid_argument("PleLruDir: num_sets and max_overflow must be > 0");
    }
    overflow_rids_.reserve(static_cast<size_t>(max_overflow));
  }

  // Probe row_ids [N] in the 8-way exact LRU directory, resolve GPU slot indices into out_slots [N],
  // record missed (slot, row_id) into miss_slots [>=N], and gather only missed rows from PleTable into miss_out.
  // Returns (n_misses, hits, misses, evictions, overflows, page_cache_hits, nvme_reads, errors).
  std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t> lookup_and_gather(
      torch::Tensor fds,
      torch::Tensor offsets,
      torch::Tensor starts,
      torch::Tensor row_ids,
      torch::Tensor out_slots,
      torch::Tensor miss_slots,
      torch::Tensor miss_out,
      int64_t threads,
      bool begin_batch) {
    TORCH_CHECK(fds.device().is_cpu() && offsets.device().is_cpu() && starts.device().is_cpu()
                && row_ids.device().is_cpu() && out_slots.device().is_cpu()
                && miss_slots.device().is_cpu() && miss_out.device().is_cpu(),
                "PleLruDir tensors must be on CPU");
    TORCH_CHECK(fds.dtype() == torch::kInt32 && offsets.dtype() == torch::kInt64 && starts.dtype() == torch::kInt64,
                "fds int32, offsets/starts int64");
    TORCH_CHECK(row_ids.dtype() == torch::kInt64 && out_slots.dtype() == torch::kInt64 && miss_slots.dtype() == torch::kInt64,
                "row_ids, out_slots, miss_slots must be int64");
    TORCH_CHECK(miss_out.dtype() == torch::kUInt8 && miss_out.dim() == 2 && miss_out.is_contiguous(),
                "miss_out must be contiguous uint8 [cap, row_bytes]");
    TORCH_CHECK(row_ids.is_contiguous() && out_slots.is_contiguous() && miss_slots.is_contiguous()
                && fds.is_contiguous() && offsets.is_contiguous() && starts.is_contiguous(),
                "contiguous inputs required");
    const int64_t n = row_ids.numel();
    TORCH_CHECK(out_slots.numel() >= n && miss_slots.numel() >= n && miss_out.size(0) >= n,
                "output buffers must hold at least row_ids.numel() entries");

    const int64_t* rids = row_ids.data_ptr<int64_t>();
    int64_t* oslots = out_slots.data_ptr<int64_t>();
    int64_t* mslots = miss_slots.data_ptr<int64_t>();
    const int32_t* fds_p = fds.data_ptr<int32_t>();
    const int64_t* offs_p = offsets.data_ptr<int64_t>();
    const int64_t* starts_p = starts.data_ptr<int64_t>();
    const int64_t n_shards = starts.numel();
    uint8_t* mout_p = miss_out.data_ptr<uint8_t>();
    const int64_t rb = miss_out.size(1);

    int64_t n_misses = 0;
    int64_t hits = 0, misses = 0, evictions = 0, overflows = 0;
    int64_t pc_hits = 0, nvme_reads = 0, errors = 0;

    pybind11::gil_scoped_release release;
    std::vector<int64_t> miss_rids;
    miss_rids.reserve(static_cast<size_t>(std::min<int64_t>(n, 1024)));

    {
      std::lock_guard<std::mutex> lock(mu_);
      if (begin_batch) {
        ++cur_epoch_;
        if (cur_epoch_ == 0) {
          std::fill(epoch_.begin(), epoch_.end(), 0);
          cur_epoch_ = 1;
        }
        overflow_rids_.clear();
      }
      const int64_t cache_cap = num_sets_ * kLruWays;
      for (int64_t i = 0; i < n; ++i) {
        const int64_t rid = rids[i];
        if (rid < 0 || rid > INT32_MAX) {
          throw std::out_of_range("PleLruDir: row_id out of int32 range");
        }
        const int32_t rid32 = static_cast<int32_t>(rid);
        const int64_t s = hash_set(rid, num_sets_);
        const int64_t base = s * kLruWays;
        int hit_way = -1;
        for (int w = 0; w < kLruWays; ++w) {
          if (tags_[base + w] == rid32) {
            hit_way = w;
            break;
          }
        }
        if (hit_way >= 0) {
          touch_lru(lru_[s], hit_way);
          epoch_[base + hit_way] = cur_epoch_;
          oslots[i] = base + hit_way;
          ++hits;
          continue;
        }
        // Check if already placed in current batch's overflow region (intra-batch duplicate)
        int ov_hit = -1;
        for (size_t k = 0; k < overflow_rids_.size(); ++k) {
          if (overflow_rids_[k] == rid32) {
            ov_hit = static_cast<int>(k);
            break;
          }
        }
        if (ov_hit >= 0) {
          oslots[i] = cache_cap + ov_hit;
          ++hits;
          continue;
        }
        // Miss: prefer an empty way first, else pick LRU way not pinned in current batch
        int victim = -1;
        for (int w = 0; w < kLruWays; ++w) {
          if (tags_[base + w] == -1) {
            victim = w;
            break;
          }
        }
        if (victim < 0) {
          const uint64_t order = lru_[s];
          for (int p = kLruWays - 1; p >= 0; --p) {
            const int w = static_cast<int>((order >> (p * 8)) & 0xFFULL);
            if (epoch_[base + w] != cur_epoch_) {
              victim = w;
              break;
            }
          }
        }
        int64_t slot = 0;
        if (victim >= 0) {
          if (tags_[base + victim] != -1) ++evictions;
          tags_[base + victim] = rid32;
          epoch_[base + victim] = cur_epoch_;
          touch_lru(lru_[s], victim);
          slot = base + victim;
        } else {
          if (static_cast<int64_t>(overflow_rids_.size()) >= max_overflow_) {
            throw std::runtime_error("PleLruDir: overflow capacity exhausted within single batch");
          }
          slot = cache_cap + static_cast<int64_t>(overflow_rids_.size());
          overflow_rids_.push_back(rid32);
          ++overflows;
        }
        oslots[i] = slot;
        mslots[n_misses] = slot;
        miss_rids.push_back(rid);
        ++n_misses;
        ++misses;
      }
      total_hits_ += hits;
      total_misses_ += misses;
      total_evictions_ += evictions;
      total_overflows_ += overflows;
      ++total_calls_;
    }

    if (n_misses > 0) {
      std::vector<int64_t> shard(static_cast<size_t>(n_misses));
      std::vector<int64_t> local(static_cast<size_t>(n_misses));
      for (int64_t m = 0; m < n_misses; ++m) {
        const int64_t rid = miss_rids[m];
        const int64_t* it = std::upper_bound(starts_p, starts_p + n_shards, rid);
        const int64_t s = static_cast<int64_t>(it - starts_p) - 1;
        shard[m] = s;
        local[m] = rid - starts_p[s];
      }
      run_gather_job(fds_p, offs_p, shard.data(), local.data(), mout_p, n_misses, rb, threads,
                     pc_hits, nvme_reads, errors);
    }

    return {n_misses, hits, misses, evictions, overflows, pc_hits, nvme_reads, errors};
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mu_);
    std::fill(tags_.begin(), tags_.end(), -1);
    std::fill(lru_.begin(), lru_.end(), 0x0706050403020100ULL);
    std::fill(epoch_.begin(), epoch_.end(), 0);
    cur_epoch_ = 0;
    overflow_rids_.clear();
  }

  std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t> counters() const {
    return {total_hits_, total_misses_, total_evictions_, total_overflows_, total_calls_};
  }

  void reset_counters() {
    std::lock_guard<std::mutex> lock(mu_);
    total_hits_ = total_misses_ = total_evictions_ = total_overflows_ = total_calls_ = 0;
  }

 private:
  int64_t num_sets_;
  int64_t max_overflow_;
  std::vector<int32_t> tags_;
  std::vector<uint64_t> lru_;
  std::vector<uint32_t> epoch_;
  uint32_t cur_epoch_ = 0;
  std::vector<int32_t> overflow_rids_;
  int64_t total_hits_ = 0;
  int64_t total_misses_ = 0;
  int64_t total_evictions_ = 0;
  int64_t total_overflows_ = 0;
  int64_t total_calls_ = 0;
  std::mutex mu_;
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gather", &gather, "PLE rows from the host shards: preadv2(RWF_NOWAIT), blocking pread for the misses, a native pool");
  pybind11::class_<PleLruDir>(m, "PleLruDir")
      .def(pybind11::init<int64_t, int64_t>())
      .def("lookup_and_gather", &PleLruDir::lookup_and_gather)
      .def("clear", &PleLruDir::clear)
      .def("counters", &PleLruDir::counters)
      .def("reset_counters", &PleLruDir::reset_counters);
}
