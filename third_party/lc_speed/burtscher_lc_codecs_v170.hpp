#pragma once
// Official Upstream BSD-3 LC GPU Codecs (FPcompress / PFPL) by Martin Burtscher et al.
//   1. FPcompress (ASPLOS '25, Azami et al.):
//      - SPratio: DIFFMS_4 -> BIT_4 -> RZEa_1 (lossless single-precision ratio pipeline)
//      - SPspeed: DIFFMS_4 -> HCLOGa_4        (lossless single-precision speed pipeline)
//   2. PFPL (IPDPS '25, Fallin et al.):
//      - f32_abs: QABS_4 -> DIFFNB_4 -> BIT_4 -> RZE_1 (guaranteed pointwise L_inf <= abs_eb)

#include <cstddef>
#include <cstdint>
#include <vector>

namespace burtscher_lc {

// Host-orchestrated GPU compression (used during offline archive staging)
std::vector<std::uint8_t> fpcompress_spratio_encode_gpu(const float* h_in, std::size_t n_floats);
std::vector<std::uint8_t> fpcompress_spspeed_encode_gpu(const float* h_in, std::size_t n_floats);
std::vector<std::uint8_t> pfpl_f32_abs_encode_gpu(const float* h_in, std::size_t n_floats, float abs_eb);

// Direct in-GPU decompression (used during timed cold-storage queries: compressed bytes -> device float32 slab)
int fpcompress_spratio_decode_on_device(const std::uint8_t* d_encoded,
                                        float* d_decoded_f32,
                                        int expected_bytes,
                                        int* d_outsize_scratch,
                                        int grid_blocks);

int fpcompress_spspeed_decode_on_device(const std::uint8_t* d_encoded,
                                        float* d_decoded_f32,
                                        int expected_bytes,
                                        int* d_outsize_scratch,
                                        int grid_blocks);

int pfpl_f32_abs_decode_on_device(const std::uint8_t* d_encoded,
                                  float* d_decoded_f32,
                                  int expected_bytes,
                                  int* d_outsize_scratch,
                                  int grid_blocks);

int query_lc_optimal_blocks_512();

}  // namespace burtscher_lc
