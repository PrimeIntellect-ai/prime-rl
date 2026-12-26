// K-grouped FP8 wgrad GEMM with BF16 output on Hopper: D[g][M,N] = (A[M,K_g] * sfa) . (B[N,K_g] * sfb)^T.
// A and B: 1x128 scales along K (sfa [K/128, M], sfb [K/128, N], FP32).
// Mainloop is DeepGEMM's sm90 1d1d (one FFMA promotion per accumulator per 128-K block, BM=256 waves);
// BF16 epilogue per 128-row wave: registers -> 128B-swizzled shared tile (conflict-free) -> async TMA store,
// overlapping the next tile's mainloop.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/mma/sm90.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/ptx/wgmma.cuh>

namespace wgrad {

using namespace deep_gemm;

constexpr uint32_t BLOCK_N = 128, BLOCK_K = 128;
constexpr uint32_t kNumTMAThreads = 128;

__device__ __forceinline__ void st_shared_u32(void* p, uint32_t v) {
    asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(p))), "r"(v));
}

template <uint32_t BLOCK_M, uint32_t kNumStages>
struct Smem {
    static constexpr uint32_t D = 128 * BLOCK_N * 4;  // one 128-row wave (2 warpgroups x 64 rows), 4 bytes per value
    static constexpr uint32_t A = BLOCK_M * BLOCK_K;
    static constexpr uint32_t B = BLOCK_N * BLOCK_K;
    static constexpr uint32_t SFA = math::constexpr_align(BLOCK_M * 4u, 128u);
    static constexpr uint32_t SF_OFFSET = D + kNumStages * (A + B);
    static constexpr uint32_t SFB = BLOCK_N * 4u;
    static constexpr uint32_t SFB_OFFSET = SF_OFFSET + kNumStages * SFA;
    static constexpr uint32_t TILE_OFFSET = SFB_OFFSET + math::constexpr_align(kNumStages * SFB, 8u);  // grouped tile ids
    static constexpr uint32_t BARRIER_OFFSET = TILE_OFFSET + math::constexpr_align(kNumStages * 4u, 8u);
    static constexpr uint32_t TOTAL = BARRIER_OFFSET + kNumStages * 2 * 8;
};

// Group g owns the K (token) range [k_offsets[g], k_offsets[g + 1]) (multiples of 128, read on device: no host sync)
// and writes D[g]; tiles are (g, m block, n block), one CTA per tile. The producer claims tiles from a global counter
// (tile_counter, zero at launch), so skewed groups balance across CTAs, and hands each tile id to the consumers through
// the first pipeline stage it fills.
template <uint32_t BLOCK_M, uint32_t kNumStages, uint32_t kNumMathThreads>
__global__ void __launch_bounds__(kNumTMAThreads + kNumMathThreads, 1)
wgrad_kernel(const int* k_offsets, uint32_t* tile_counter, uint32_t num_groups, uint32_t shape_m,
             uint32_t shape_n, uint32_t shape_k,
             const __grid_constant__ cute::TmaDescriptor tensor_map_a,
             const __grid_constant__ cute::TmaDescriptor tensor_map_b,
             const __grid_constant__ cute::TmaDescriptor tensor_map_sfa,
             const __grid_constant__ cute::TmaDescriptor tensor_map_sfb,
             const __grid_constant__ cute::TmaDescriptor tensor_map_d) {
    using WGMMA = typename mma::sm90::FP8MMASelector<BLOCK_N>::type;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using S = Smem<BLOCK_M, kNumStages>;
    constexpr bool kScalesBInRegisters = BLOCK_M <= 128;
    constexpr uint32_t WAVE_BLOCK_M = BLOCK_M <= WGMMA::M ? BLOCK_M : WGMMA::M * 2;
    static_assert(BLOCK_M % WAVE_BLOCK_M == 0 && kNumMathThreads == 256, "two math warpgroups, 128-row waves");

    const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
    const uint32_t lane_idx = ptx::get_lane_idx();

    if (warp_idx == kNumMathThreads / 32 and cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(&tensor_map_a);
        cute::prefetch_tma_descriptor(&tensor_map_b);
        cute::prefetch_tma_descriptor(&tensor_map_sfa);
        cute::prefetch_tma_descriptor(&tensor_map_sfb);
        cute::prefetch_tma_descriptor(&tensor_map_d);
    }
    __syncwarp();

    extern __shared__ __align__(1024) uint8_t smem_buffer[];
    auto smem_d = reinterpret_cast<float*>(smem_buffer);
    auto smem_a = [&](uint32_t i) { return reinterpret_cast<__nv_fp8_e4m3*>(smem_buffer + S::D + i * S::A); };
    auto smem_b = [&](uint32_t i) {
        return reinterpret_cast<__nv_fp8_e4m3*>(smem_buffer + S::D + kNumStages * S::A + i * S::B);
    };
    auto smem_sfa = [&](uint32_t i) { return reinterpret_cast<float*>(smem_buffer + S::SF_OFFSET + i * S::SFA); };
    auto smem_sfb = reinterpret_cast<float*>(smem_buffer + S::SFB_OFFSET);
    auto smem_tile = reinterpret_cast<uint32_t*>(smem_buffer + S::TILE_OFFSET);
    auto barrier_start = reinterpret_cast<Barrier*>(smem_buffer + S::BARRIER_OFFSET);
    auto full_barriers = [&](uint32_t i) { return barrier_start + i; };
    auto empty_barriers = [&](uint32_t i) { return barrier_start + kNumStages + i; };

    if (warp_idx == kNumMathThreads / 32 + 1 and cute::elect_one_sync()) {
        #pragma unroll
        for (uint32_t i = 0; i < kNumStages; ++i) {
            full_barriers(i)->init(1);
            empty_barriers(i)->init(kNumMathThreads / 32);
        }
        cutlass::arch::fence_barrier_init();
    }
    __syncthreads();

    // Tiles (group, m block, n block) are claimed by the producer and read by the consumers from the pipeline
    const uint32_t m_blocks = math::ceil_div(shape_m, BLOCK_M), n_blocks = shape_n / BLOCK_N;
    const uint32_t total_tiles = num_groups * m_blocks * n_blocks;
    constexpr uint32_t kNoTile = 0xffffffffu;
    uint32_t group_idx = 0, m_block_idx = 0, n_block_idx = 0, k_block_begin = 0, num_k_blocks = 0;
    auto decode_tile = [&](uint32_t tile) {
        group_idx = tile / (m_blocks * n_blocks);
        const uint32_t r = tile % (m_blocks * n_blocks);
        m_block_idx = r / n_blocks, n_block_idx = r % n_blocks;
        k_block_begin = __ldg(k_offsets + group_idx) / BLOCK_K;
        num_k_blocks = __ldg(k_offsets + group_idx + 1) / BLOCK_K - k_block_begin;
    };

    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++k_block_idx;
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    if (warp_idx >= kNumMathThreads / 32) {
        cutlass::arch::warpgroup_reg_dealloc<40>();
        if (warp_idx == kNumMathThreads / 32 + 2 and cute::elect_one_sync()) {
            while (true) {
                const uint32_t tile = atomicAdd(tile_counter, 1u);
                const bool valid = tile < total_tiles;
                num_k_blocks = 0;
                if (valid)
                    decode_tile(tile);
                const uint32_t tile_tag = valid ? tile : kNoTile;
                const uint32_t num_stages_used = num_k_blocks == 0 ? 1 : num_k_blocks;
                for (uint32_t k_block_idx = 0; k_block_idx < num_stages_used; advance_pipeline(k_block_idx)) {
                    empty_barriers(stage_idx)->wait(phase ^ 1);
                    auto& full_barrier = *full_barriers(stage_idx);
                    ptx::st_shared(smem_tile + stage_idx, tile_tag);
                    if (num_k_blocks == 0) {
                        full_barrier.arrive();
                        continue;
                    }
                    const uint32_t k_block = k_block_begin + k_block_idx;
                    tma::copy<BLOCK_K, BLOCK_M, 128, __nv_fp8_e4m3>(&tensor_map_a, &full_barrier, smem_a(stage_idx),
                                                                   k_block * BLOCK_K, m_block_idx * BLOCK_M, 1);
                    tma::copy<BLOCK_M, BLOCK_K, 0>(&tensor_map_sfa, &full_barrier, smem_sfa(stage_idx), m_block_idx * BLOCK_M,
                                                   k_block, 1);
                    tma::copy<BLOCK_K, BLOCK_N, 128, __nv_fp8_e4m3>(&tensor_map_b, &full_barrier, smem_b(stage_idx),
                                                                   k_block * BLOCK_K, n_block_idx * BLOCK_N, 1);
                    tma::copy<BLOCK_N, BLOCK_K, 0>(&tensor_map_sfb, &full_barrier, smem_sfb + stage_idx * BLOCK_N,
                                                   n_block_idx * BLOCK_N, k_block, 1);
                    full_barrier.arrive_and_expect_tx(S::A + S::B + BLOCK_M * 4 + BLOCK_N * 4);
                }
                if (!valid)
                    break;
            }
        }
    } else {
        cutlass::arch::warpgroup_reg_alloc<232>();
        const auto math_wg_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
        const auto r_0 = warp_idx * 16 + lane_idx / 4, r_1 = r_0 + 8;
        const uint32_t c_0 = (lane_idx % 4) * 2;

        auto a_desc = mma::sm90::make_smem_desc(smem_a(0) + math_wg_idx * WGMMA::M * BLOCK_K, 1);
        auto b_desc = mma::sm90::make_smem_desc(smem_b(0), 1);
        const uint32_t a_desc_lo = __shfl_sync(0xffffffff, a_desc.reg32_[0], 0);
        const uint32_t b_desc_lo = __shfl_sync(0xffffffff, b_desc.reg32_[0], 0);

        auto next_tile = [&]() -> bool {
            full_barriers(stage_idx)->wait(phase);
            const uint32_t tile = ptx::ld_shared(smem_tile + stage_idx);
            if (tile == kNoTile)
                return false;
            decode_tile(tile);
            if (num_k_blocks == 0) {
                if (lane_idx == 0)
                    empty_barriers(stage_idx)->arrive();
                uint32_t empty_stage = 0;
                advance_pipeline(empty_stage);
            }
            return true;
        };

        while (next_tile()) {
            float accum[WGMMA::kNumAccum], final_accum[WGMMA::kNumAccum * (BLOCK_M / WAVE_BLOCK_M)] = {0};
            auto empty_barrier_arrive = [&]() { lane_idx == 0 ? empty_barriers(stage_idx)->arrive() : void(); };

            #pragma unroll 8
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                const auto a_desc_base_lo = a_desc_lo + stage_idx * (S::A / 16);
                const auto b_desc_base_lo = b_desc_lo + stage_idx * (S::B / 16);
                full_barriers(stage_idx)->wait(phase);
                const float* stage_sfb = smem_sfb + stage_idx * BLOCK_N;
                auto load_scale_b = [&](uint32_t i) {
                    return ptx::ld_shared(reinterpret_cast<const float2*>(stage_sfb + i * 8 + c_0));
                };
                float2 scales_b[kScalesBInRegisters ? WGMMA::kNumAccum / 4 : 1];
                if constexpr (kScalesBInRegisters) {
                    #pragma unroll
                    for (uint32_t i = 0; i < WGMMA::kNumAccum / 4; ++i)
                        scales_b[i] = load_scale_b(i);
                }

                #pragma unroll
                for (uint32_t local_idx = 0; local_idx < BLOCK_M / WAVE_BLOCK_M; ++local_idx) {
                    const auto m_offset = local_idx * WAVE_BLOCK_M;
                    const float scale_0 = ptx::ld_shared(smem_sfa(stage_idx) + r_0 + m_offset);
                    const float scale_1 = ptx::ld_shared(smem_sfa(stage_idx) + r_1 + m_offset);

                    #pragma unroll
                    for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i)
                        ptx::warpgroup_fence_operand(accum[i]);
                    ptx::warpgroup_arrive();
                    #pragma unroll
                    for (uint32_t k = 0; k < BLOCK_K / WGMMA::K; ++k) {
                        a_desc.reg32_[0] = a_desc_base_lo + (m_offset * BLOCK_K + k * WGMMA::K) / 16;
                        b_desc.reg32_[0] = b_desc_base_lo + k * WGMMA::K / 16;
                        WGMMA::wgmma(a_desc, b_desc, accum, k);
                    }
                    ptx::warpgroup_commit_batch();
                    #pragma unroll
                    for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i)
                        ptx::warpgroup_fence_operand(accum[i]);
                    ptx::warpgroup_wait<0>();

                    const bool last_wave = local_idx == BLOCK_M / WAVE_BLOCK_M - 1;
                    if (last_wave and kScalesBInRegisters)
                        empty_barrier_arrive();

                    auto shifted_accum = final_accum + WGMMA::kNumAccum * local_idx;
                    #pragma unroll
                    for (uint32_t i = 0; i < WGMMA::kNumAccum / 4; ++i) {
                        float2 scale_b_i;
                        if constexpr (kScalesBInRegisters)
                            scale_b_i = scales_b[i];
                        else
                            scale_b_i = load_scale_b(i);
                        shifted_accum[i * 4 + 0] += scale_0 * scale_b_i.x * accum[i * 4 + 0];
                        shifted_accum[i * 4 + 1] += scale_0 * scale_b_i.y * accum[i * 4 + 1];
                        shifted_accum[i * 4 + 2] += scale_1 * scale_b_i.x * accum[i * 4 + 2];
                        shifted_accum[i * 4 + 3] += scale_1 * scale_b_i.y * accum[i * 4 + 3];
                    }
                    if (last_wave and not kScalesBInRegisters)
                        empty_barrier_arrive();
                }
            }

            // Epilogue, per wave and warpgroup: 64 rows x 128 cols as 2 128B-swizzled TMA boxes of 64 x 64; the 3D D map
            // [G, M, N] clips each group's ragged last M block
            const uint32_t wg_row = (warp_idx % 4) * 16 + lane_idx / 4;
            uint8_t* smem_d_wg = reinterpret_cast<uint8_t*>(smem_d) + math_wg_idx * (64 * BLOCK_N * 4);
            const bool leader = warp_idx % 4 == 0 and cute::elect_one_sync();
            #pragma unroll
            for (uint32_t local_idx = 0; local_idx < BLOCK_M / WAVE_BLOCK_M; ++local_idx) {
                if (leader)
                    cute::tma_store_wait<0>();  // previous TMA has finished reading this warpgroup's tile
                cutlass::arch::NamedBarrier::sync(128, 2 + math_wg_idx);
                auto shifted_accum = final_accum + WGMMA::kNumAccum * local_idx;
                constexpr uint32_t kColsPerBox = 64, kElemBytes = 2;
                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum / 4; ++i) {
                    const uint32_t col = i * 8 + c_0, byte = (col % kColsPerBox) * kElemBytes;  // within a 128-byte row
                    const uint32_t chunk_0 = (byte / 16) ^ (wg_row % 8), chunk_1 = (byte / 16) ^ ((wg_row + 8) % 8);
                    uint8_t* box = smem_d_wg + (col / kColsPerBox) * (64 * 128);
                    uint8_t* p_0 = box + wg_row * 128 + chunk_0 * 16 + byte % 16;
                    uint8_t* p_1 = box + (wg_row + 8) * 128 + chunk_1 * 16 + byte % 16;
                    const __nv_bfloat162 v_0 = __floats2bfloat162_rn(shifted_accum[i * 4 + 0], shifted_accum[i * 4 + 1]);
                    const __nv_bfloat162 v_1 = __floats2bfloat162_rn(shifted_accum[i * 4 + 2], shifted_accum[i * 4 + 3]);
                    st_shared_u32(p_0, *reinterpret_cast<const uint32_t*>(&v_0));
                    st_shared_u32(p_1, *reinterpret_cast<const uint32_t*>(&v_1));
                }
                cute::tma_store_fence();
                cutlass::arch::NamedBarrier::sync(128, 2 + math_wg_idx);
                if (leader) {
                    const uint32_t m_idx = m_block_idx * BLOCK_M + local_idx * WAVE_BLOCK_M + math_wg_idx * 64;
                    #pragma unroll
                    for (uint32_t j = 0; j < BLOCK_N / kColsPerBox; ++j) {
                        auto box = smem_d_wg + j * (64 * 128);
                        const uint32_t n_idx = n_block_idx * BLOCK_N + j * kColsPerBox;
                        cute::SM90_TMA_STORE_3D::copy(&tensor_map_d, box, n_idx, m_idx, group_idx);
                    }
                    cute::tma_store_arrive();
                }
                __syncwarp();
            }
        }
        if (warp_idx % 4 == 0 and cute::elect_one_sync())
            cute::tma_store_wait<0>();
    }
}

CUtensorMap make_2d(const void* ptr, CUtensorMapDataType dtype, uint32_t elem_bytes, uint64_t inner, uint64_t outer,
                    uint32_t box_inner, uint32_t box_outer, CUtensorMapSwizzle swizzle) {
    CUtensorMap map;
    const uint64_t dims[2] = {inner, outer};
    const uint64_t strides[1] = {inner * elem_bytes};
    const uint32_t box[2] = {box_inner, box_outer};
    const uint32_t elem_strides[2] = {1, 1};
    CUresult res = cuTensorMapEncodeTiled(&map, dtype, 2, const_cast<void*>(ptr), dims, strides, box, elem_strides,
                                          CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(res));
    return map;
}

CUtensorMap make_d(const at::Tensor& d, uint32_t G, uint32_t M, uint32_t N) {
    CUtensorMap map;
    const uint64_t dims[3] = {N, M, G};
    const uint64_t strides[2] = {uint64_t(N) * 2, uint64_t(M) * N * 2};
    const uint32_t box[3] = {64, 64, 1};
    const uint32_t elem_strides[3] = {1, 1, 1};
    CUresult res = cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, d.data_ptr(), dims, strides, box,
                                          elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                          CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(res));
    return map;
}

template <uint32_t BLOCK_M, uint32_t kNumStages>
void launch(const at::Tensor& a, const at::Tensor& sfa, const at::Tensor& b, const at::Tensor& sfb, at::Tensor& d,
            const at::Tensor& k_offsets, at::Tensor& tile_counter) {
    const int64_t M = a.size(0), N = b.size(0), K = a.size(1), G = k_offsets.size(0) - 1;
    constexpr uint32_t kNumSMs = 132, kNumMathThreads = 256;
    using S = Smem<BLOCK_M, kNumStages>;
    const auto u8 = CU_TENSOR_MAP_DATA_TYPE_UINT8;
    const auto f32 = CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
    auto tm_a = make_2d(a.data_ptr(), u8, 1, K, M, BLOCK_K, BLOCK_M, CU_TENSOR_MAP_SWIZZLE_128B);
    auto tm_b = make_2d(b.data_ptr(), u8, 1, K, N, BLOCK_K, BLOCK_N, CU_TENSOR_MAP_SWIZZLE_128B);
    auto tm_sfa = make_2d(sfa.data_ptr(), f32, 4, M, K / BLOCK_K, BLOCK_M, 1, CU_TENSOR_MAP_SWIZZLE_NONE);
    auto tm_sfb = make_2d(sfb.data_ptr(), f32, 4, N, K / BLOCK_K, BLOCK_N, 1, CU_TENSOR_MAP_SWIZZLE_NONE);
    auto tm_d = make_d(d, G, M, N);
    auto kernel = wgrad_kernel<BLOCK_M, kNumStages, kNumMathThreads>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, S::TOTAL));
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(kNumSMs, 1, 1);
    config.blockDim = dim3(kNumTMAThreads + kNumMathThreads, 1, 1);
    config.dynamicSmemBytes = S::TOTAL;
    config.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr;
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {1, 1, 1};
    config.attrs = &attr;
    config.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, k_offsets.data_ptr<int>(),
                                      reinterpret_cast<uint32_t*>(tile_counter.data_ptr<int>()),
                                      static_cast<uint32_t>(G), static_cast<uint32_t>(M), static_cast<uint32_t>(N),
                                      static_cast<uint32_t>(K), tm_a, tm_b, tm_sfa, tm_sfb, tm_d));
}

void check_operands(const at::Tensor& a, const at::Tensor& sfa, const at::Tensor& b, const at::Tensor& sfb,
                    const at::Tensor& d, const at::Tensor& k_offsets, const at::Tensor& tile_counter) {
    const int64_t M = a.size(0), N = b.size(0), K = a.size(1);
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && sfa.is_cuda() && sfb.is_cuda() && d.is_cuda());
    TORCH_CHECK(a.scalar_type() == at::kFloat8_e4m3fn && b.scalar_type() == at::kFloat8_e4m3fn, "A, B must be e4m3");
    TORCH_CHECK(sfa.scalar_type() == at::kFloat && sfb.scalar_type() == at::kFloat, "scales must be fp32");
    TORCH_CHECK(d.scalar_type() == at::kBFloat16, "d must be bf16");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && sfa.is_contiguous() && sfb.is_contiguous() && d.is_contiguous());
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && b.size(1) == K && K % 128 == 0 && N % 128 == 0 && M % 4 == 0,
                "A [M, K], B [N, K]: K, N % 128, M % 4");
    TORCH_CHECK(sfa.dim() == 2 && sfa.size(0) == K / 128 && sfa.size(1) == M, "sfa must be [K/128, M]");
    TORCH_CHECK(sfb.dim() == 2 && sfb.size(0) == K / 128 && sfb.size(1) == N, "sfb must be [K/128, N]");
    TORCH_CHECK(k_offsets.is_cuda() && k_offsets.scalar_type() == at::kInt && k_offsets.dim() == 1 &&
                k_offsets.is_contiguous(), "k_offsets must be a contiguous int32 CUDA vector");
    const int64_t G = k_offsets.size(0) - 1;
    TORCH_CHECK(G >= 1 && d.dim() == 3 && d.size(0) == G && d.size(1) == M && d.size(2) == N,
                "d must be [G, M, N] with G = len(k_offsets) - 1");
    TORCH_CHECK(tile_counter.is_cuda() && tile_counter.scalar_type() == at::kInt && tile_counter.numel() == 1,
                "tile_counter must be one int32 on the device, zero at launch");
}

// K-grouped (MoE expert wgrad): d[g] = a[:, k_g] . b[:, k_g]^T over the token range k_g = [k_offsets[g],
// k_offsets[g + 1]); a [M, K] e4m3, sfa [K/128, M] fp32; b [N, K] e4m3, sfb [K/128, N] fp32; k_offsets [G + 1]
// int32 on device, multiples of 128, non-decreasing, k_offsets[G] <= K; d [G, M, N] bf16.
void grouped_gemm_1d1d(const at::Tensor& a, const at::Tensor& sfa, const at::Tensor& b, const at::Tensor& sfb,
                       at::Tensor& d, const at::Tensor& k_offsets, at::Tensor& tile_counter, int64_t block_m) {
    check_operands(a, sfa, b, sfb, d, k_offsets, tile_counter);
    TORCH_CHECK(block_m == 128 || block_m == 256, "block_m must be 128 or 256");
    if (block_m == 128)
        launch<128, 4>(a, sfa, b, sfb, d, k_offsets, tile_counter);
    else
        launch<256, 3>(a, sfa, b, sfb, d, k_offsets, tile_counter);
}

}  // namespace wgrad

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("grouped_gemm_1d1d", &wgrad::grouped_gemm_1d1d);
}
