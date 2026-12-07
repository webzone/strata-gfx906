// gfx906_kit/gemm/rocblas_solution_table.hpp - Engine-agnostic rocBLAS f16c / f16o solution table and dispatcher.
//
// On AMD Instinct MI50 / MI60 (gfx906), rocBLAS's default Tensile heuristic frequently picks a suboptimal kernel
// for dense FP16 GEMMs (especially narrow shapes such as N=4, 32, 128, 256, 512 where rocBLAS holds 1.4x-2.7x
// faster kernels for the same problem). This header provides:
//   1. Pure C++20 `SolutionTable`: parses, validates (exact arch + rocBLAS build version), and queries per-shape
//      solution indices for both `f16c` (FP16 compute, 26.8 TFLOPS peak on MI50) and `f16o` (FP32 compute).
//      Accepts both `GFX906_ROCBLAS_TUNING_V1` and `STRATA_ROCBLAS_TUNING_V1` headers for full spoke compatibility.
//   2. Optional `F16OutDispatcher` (enabled when `GFX906_KIT_WITH_ROCBLAS` is defined before including this header):
//      caches nearest-bucket picks per (T, N, K, ldy, compute), warms up both f32 and f16 Tensile libraries on init,
//      executes `rocblas_gemm_ex(..., rocblas_gemm_algo_solution_index, sol, 0)`, and auto-falls-back after 3 refusals.
#pragma once

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(GFX906_KIT_WITH_ROCBLAS)
#ifndef ROCBLAS_BETA_FEATURES_API
#define ROCBLAS_BETA_FEATURES_API
#endif
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <cstdio>
#include <map>
#include <tuple>
#endif

namespace gfx906::rocblas {

enum class ComputeMode : uint8_t {
    F32 = 0,   // "f16o": FP16 in, FP16 out, FP32 accumulate
    F16 = 1,   // "f16c": FP16 in, FP16 out, FP16 accumulate (2x peak throughput on gfx906)
};

struct SolutionRow {
    int n = 0;
    int k = 0;
    int ldy = 0;   // output row stride in FP32 elements (rocBLAS FP16 ldc = 2 * ldy)
    int t_bucket = 0;
    ComputeMode compute = ComputeMode::F32;
    bool tuned = false;   // false: explicit `default` boundary row
    int solution = 0;     // rocBLAS solution indices can be negative
};

class SolutionTable {
public:
    bool load_stream(std::istream& input, const std::string& expected_arch, const std::string& expected_version,
                     std::string& err) {
        rows_.clear();
        arch_.clear();
        version_.clear();
        bool saw_header = false;
        std::string line;
        std::size_t line_number = 0;
        while (std::getline(input, line)) {
            ++line_number;
            if (const auto hash = line.find('#'); hash != std::string::npos) line.resize(hash);
            const auto first = line.find_first_not_of(" \t\r\n");
            if (first == std::string::npos) continue;
            std::istringstream row(line.substr(first));
            if (!saw_header) {
                std::string magic, arch, version, extra;
                if (!(row >> magic >> arch >> version) || (row >> extra) ||
                    (magic != "GFX906_ROCBLAS_TUNING_V1" && magic != "STRATA_ROCBLAS_TUNING_V1")) {
                    err = "invalid rocBLAS tuning header at line " + std::to_string(line_number);
                    return false;
                }
                if (arch != expected_arch) {
                    err = "rocBLAS tuning architecture mismatch: file=" + arch + " runtime=" + expected_arch;
                    return false;
                }
                if (version != expected_version) {
                    err = "rocBLAS version mismatch: file=" + version + " runtime=" + expected_version;
                    return false;
                }
                arch_ = std::move(arch);
                version_ = std::move(version);
                saw_header = true;
                continue;
            }
            std::string type, solution, extra;
            SolutionRow parsed;
            if (!(row >> type >> parsed.n >> parsed.k >> parsed.ldy >> parsed.t_bucket >> solution) || (row >> extra) ||
                (type != "f16o" && type != "f16c") || parsed.n <= 0 || parsed.k <= 0 || parsed.ldy < parsed.n ||
                parsed.t_bucket <= 0) {
                err = "invalid rocBLAS tuning row at line " + std::to_string(line_number);
                return false;
            }
            parsed.compute = (type == "f16c") ? ComputeMode::F16 : ComputeMode::F32;
            if (solution != "default") {
                char* end = nullptr;
                const long value = std::strtol(solution.c_str(), &end, 10);
                if (!end || *end || value < INT_MIN || value > INT_MAX) {
                    err = "invalid rocBLAS solution index at line " + std::to_string(line_number);
                    return false;
                }
                parsed.tuned = true;
                parsed.solution = static_cast<int>(value);
            }
            for (const auto& existing : rows_) {
                if (existing.compute == parsed.compute && existing.n == parsed.n && existing.k == parsed.k &&
                    existing.ldy == parsed.ldy && existing.t_bucket == parsed.t_bucket) {
                    err = "duplicate rocBLAS tuning key at line " + std::to_string(line_number);
                    return false;
                }
            }
            rows_.push_back(parsed);
        }
        if (!saw_header) {
            err = "rocBLAS tuning file has no header";
            return false;
        }
        return true;
    }

    bool load(const std::string& path, const std::string& expected_arch, const std::string& expected_version,
              std::string& err) {
        std::ifstream input(path);
        if (!input) {
            err = "cannot open rocBLAS tuning file";
            return false;
        }
        return load_stream(input, expected_arch, expected_version, err);
    }

    // Nearest token-bucket row for (n, k, ldy, compute); ties pick the smaller bucket.
    const SolutionRow* closest(int n, int k, int ldy, int t, ComputeMode compute = ComputeMode::F32) const {
        const SolutionRow* best = nullptr;
        int64_t best_distance = std::numeric_limits<int64_t>::max();
        for (const auto& row : rows_) {
            if (row.compute != compute || row.n != n || row.k != k || row.ldy != ldy) continue;
            const int64_t dist = row.t_bucket >= t ? static_cast<int64_t>(row.t_bucket) - t
                                                   : static_cast<int64_t>(t) - row.t_bucket;
            if (dist < best_distance || (dist == best_distance && row.t_bucket < best->t_bucket)) {
                best = &row;
                best_distance = dist;
            }
        }
        return best;
    }

    std::size_t tuned_count() const noexcept {
        std::size_t c = 0;
        for (const auto& r : rows_) c += r.tuned ? 1u : 0u;
        return c;
    }

    const std::vector<SolutionRow>& rows() const noexcept { return rows_; }
    const std::string& arch() const noexcept { return arch_; }
    const std::string& version() const noexcept { return version_; }

private:
    std::string arch_;
    std::string version_;
    std::vector<SolutionRow> rows_;
};

#if defined(GFX906_KIT_WITH_ROCBLAS)
// Ready-to-use TN FP16-in / FP16-out (ldc = 2 * ldy halves) rocBLAS dispatcher backed by a SolutionTable.
class F16OutDispatcher {
public:
    F16OutDispatcher() = default;
    ~F16OutDispatcher() { reset(); }
    F16OutDispatcher(const F16OutDispatcher&) = delete;
    F16OutDispatcher& operator=(const F16OutDispatcher&) = delete;

    void reset() {
        cache_.clear();
        if (handle_ != nullptr) {
            rocblas_destroy_handle(handle_);
            handle_ = nullptr;
        }
        ready_ = false;
    }

    bool init(const std::string& table_path, hipStream_t stream, std::string& err) {
        reset();
        if (rocblas_create_handle(&handle_) != rocblas_status_success) {
            err = "rocblas_create_handle failed";
            return false;
        }
        rocblas_set_stream(handle_, stream);
        char version[128] = {0};
        if (rocblas_get_version_string(version, sizeof version) != rocblas_status_success) {
            err = "rocblas_get_version_string failed";
            reset();
            return false;
        }
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) {
            err = "HIP device query failed";
            reset();
            return false;
        }
        std::string arch(prop.gcnArchName);
        if (const auto colon = arch.find(':'); colon != std::string::npos) arch.resize(colon);
        if (!table_.load(table_path, arch, version, err)) {
            reset();
            return false;
        }
        warmup_libraries(stream);
        ready_ = true;
        return true;
    }

    // Computes C[N x T] = W^T[N x K] * X[K x T] into `Y` as packed FP16 with ldc = 2 * ldy halves.
    // Returns false when no tuned solution exists or the solution was refused (caller runs default GEMM).
    bool try_gemm_tn(const uint16_t* X, const uint16_t* W, void* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                     ComputeMode compute) {
        if (!ready_ || T <= 0 || N <= 0 || K <= 0 || T > INT_MAX || N > INT_MAX || K > INT_MAX || ldy > INT_MAX / 2)
            return false;
        const auto key = std::make_tuple(static_cast<int>(T), static_cast<int>(N), static_cast<int>(K),
                                         static_cast<int>(ldy), static_cast<int>(compute));
        auto it = cache_.find(key);
        if (it == cache_.end()) {
            Pick pick;
            if (const auto* row = table_.closest(static_cast<int>(N), static_cast<int>(K), static_cast<int>(ldy),
                                                 static_cast<int>(T), compute);
                row && row->tuned) {
                pick.tuned = true;
                pick.solution = row->solution;
            }
            it = cache_.emplace(key, pick).first;
        }
        if (!it->second.tuned) return false;

        rocblas_status st = rocblas_status_internal_error;
        const int ldc = static_cast<int>(2 * ldy);
        if (compute == ComputeMode::F16) {
            const uint16_t h1 = 0x3C00u, h0 = 0x0000u;   // IEEE-754 FP16 1.0 and 0.0 (portable across GCC/Clang/hipcc)
            st = rocblas_gemm_ex(handle_, rocblas_operation_transpose, rocblas_operation_none, static_cast<int>(N),
                                 static_cast<int>(T), static_cast<int>(K), &h1, W, rocblas_datatype_f16_r,
                                 static_cast<int>(K), X, rocblas_datatype_f16_r, static_cast<int>(K), &h0, Y,
                                 rocblas_datatype_f16_r, ldc, Y, rocblas_datatype_f16_r, ldc, rocblas_datatype_f16_r,
                                 rocblas_gemm_algo_solution_index, it->second.solution, 0);
        } else {
            const float f1 = 1.0f, f0 = 0.0f;
            st = rocblas_gemm_ex(handle_, rocblas_operation_transpose, rocblas_operation_none, static_cast<int>(N),
                                 static_cast<int>(T), static_cast<int>(K), &f1, W, rocblas_datatype_f16_r,
                                 static_cast<int>(K), X, rocblas_datatype_f16_r, static_cast<int>(K), &f0, Y,
                                 rocblas_datatype_f16_r, ldc, Y, rocblas_datatype_f16_r, ldc, rocblas_datatype_f32_r,
                                 rocblas_gemm_algo_solution_index, it->second.solution, 0);
        }
        if (st == rocblas_status_success) {
            ++tuned_launches_;
            return true;
        }
        ++fallbacks_;
        if (++it->second.refusals >= 3) it->second.tuned = false;
        return false;
    }

    bool ready() const noexcept { return ready_; }
    const SolutionTable& table() const noexcept { return table_; }
    uint64_t tuned_launches() const noexcept { return tuned_launches_; }
    uint64_t fallbacks() const noexcept { return fallbacks_; }

private:
    void warmup_libraries(hipStream_t stream) {
        uint16_t* tiny = nullptr;
        if (hipMalloc(&tiny, 4u * 64u * 64u * 2u) != hipSuccess) return;
        const float f1 = 1.0f, f0 = 0.0f;
        (void) rocblas_gemm_ex(handle_, rocblas_operation_transpose, rocblas_operation_none, 64, 64, 64, &f1, tiny,
                               rocblas_datatype_f16_r, 64, tiny + 64 * 64, rocblas_datatype_f16_r, 64, &f0,
                               tiny + 2 * 64 * 64, rocblas_datatype_f16_r, 128, tiny + 2 * 64 * 64,
                               rocblas_datatype_f16_r, 128, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
        const uint16_t h1 = 0x3C00u, h0 = 0x0000u;
        (void) rocblas_gemm_ex(handle_, rocblas_operation_transpose, rocblas_operation_none, 64, 64, 64, &h1, tiny,
                               rocblas_datatype_f16_r, 64, tiny + 64 * 64, rocblas_datatype_f16_r, 64, &h0,
                               tiny + 2 * 64 * 64, rocblas_datatype_f16_r, 128, tiny + 2 * 64 * 64,
                               rocblas_datatype_f16_r, 128, rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0);
        (void) hipStreamSynchronize(stream);
        (void) hipFree(tiny);
    }

    struct Pick {
        bool tuned = false;
        int solution = 0;
        int refusals = 0;
    };

    rocblas_handle handle_ = nullptr;
    SolutionTable table_;
    std::map<std::tuple<int, int, int, int, int>, Pick> cache_;
    uint64_t tuned_launches_ = 0;
    uint64_t fallbacks_ = 0;
    bool ready_ = false;
};
#endif

}  // namespace gfx906::rocblas
