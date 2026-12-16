// Copyright 2023 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
//
// Author: Tim Fischer <fischeti@iis.ee.ethz.ch>
//         Luca Colagrande <colluca@iis.ee.ethz.ch>
//         Viviane Potocnik <vivianep@iis.ee.ethz.ch>

#include <math.h>   
#include <stdint.h>

#include "svd.h"
#include "icp.h"
#include "snrt.h"
#include "4x24000_data_iter0.h" // big dataset, 15 tiles
//#include "4x8000_data_iter0.h"  //medium dataset, 8 tiles
//#include "data_iter19.h"      // small dataset, 2 or 8 tiles
//#include "512_points.h"   // 2 tiles
#include "icp_multicore.h"
#include "icp_multicore_db.h"
#include "icp_multicore_db_corenumber_testing.h"
#include "icp_multicore_db_optimized.h"
#include "icp_multicore_db_optimized_algorithmically.h"



int main() {
    int N = n_points;
    int tiles = 15;
    float *remote_ref = ref_pc;
    float *remote_src = src_pc;

    int TCDM_size = 0x20000;    // 128kB
    
    // TODO can make it fill the entire thing but deal with rest calculation
    // calculate number of tiles based on the data size and the TCDM size
    /*
    int size = N;
    for (int i = 0; i < 20; i++) {
        if (size * 4 * sizeof(float) < TCDM_size / 4) { break; }    // TCDM_size / 4 because 2 buffers for src and ref each, size * 4 because 4 points
        size /= 2;
    }    

    tiles = N / size;
    printf("tiles: %i\n", tiles);
    */

    //icp_single_core(ref_pc, src_pc, N, tiles, remote_ref, remote_src);
    //icp_multi_core(ref_pc, src_pc, N, tiles, remote_ref, remote_src);
    //icp_multi_core_db(ref_pc, src_pc, N, tiles, remote_ref, remote_src);

    
    //icp_multi_core_db(ref_pc, src_pc, N, tiles, result, result);
    //snrt_mcycle();
    //icp_multi_core_db(ref_pc, src_pc, N, tiles, remote_ref, remote_src);
    //snrt_mcycle();

    icp_multi_core_db_optimized_algorithmically(ref_pc, src_pc, N, tiles, result, result);
    snrt_mcycle();
    icp_multi_core_db_optimized_algorithmically(ref_pc, src_pc, N, tiles, remote_ref, remote_src);
    snrt_mcycle();

    
    //icp_multi_core_db_optimized(ref_pc, src_pc, N, tiles, result, result);
    //snrt_mcycle();
    //icp_multi_core_db_optimized(ref_pc, src_pc, N, tiles, remote_ref, remote_src);
    //snrt_mcycle();
    
    

    //icp_corenumber_test(ref_pc, src_pc, N, tiles, remote_ref, remote_src, 8);

    snrt_cluster_hw_barrier();

    // check if calculations are correct
    /*
    uint32_t errors = 4 * N;
    if (snrt_cluster_core_idx() == 0) {
        for (int i = 0; i < 4 * N; i++) {
            if (fabs(result[i] - src_pc[i]) < fabs(result[i] * 0.0001)) {
                errors--;
            }
        }
        printf("%d/%d Errors\n", errors, 4 * N);
    }
    //return errors;

    snrt_cluster_hw_barrier();
    
    // calculate MSE
    float mse = 0.0f;
    if (snrt_cluster_core_idx() == 0) {
        float error_sum = 0;
        for (int i = 0; i < 4 * N; i++) {
            float temp = result[i] - src_pc[i];
            error_sum += temp * temp;
        }
        mse = error_sum / (4 * N);
        
        printf("%f mse\n", mse);
    }
    return mse;
    */

    return 0;
}















/* 
int main() {
    int retcode = gemm(&args);

    snrt_cluster_hw_barrier();

// TODO: currently only works for single cluster otherwise need to
//       synchronize all cores here
#ifdef BIST
    void *local_a, *local_b, *local_c;
    void *remote_a, *remote_b, *remote_c;

    // Aliases
    uint32_t M = args.M;
    uint32_t N = args.N;
    uint32_t K = args.K;
    uint32_t dtype_size = args.prec;

    // Calculate size and pointers for each cluster
    uint32_t frac_m = M / snrt_cluster_num();
    uint32_t frac_a = frac_m * K;
    uint32_t frac_c = frac_m * N;
    uint32_t size_frac_a = frac_a * dtype_size;
    uint32_t size_b = K * N * dtype_size;
    uint32_t size_frac_c = frac_c * dtype_size;
    uint32_t offset_a = frac_a * snrt_cluster_idx();
    uint32_t offset_c = frac_c * snrt_cluster_idx();
    remote_a = a + offset_a;
    remote_b = b;
    remote_c = c + offset_c;

    // Allocate space in TCDM
    local_a = (void *)snrt_l1_next();
    local_b = local_a + size_frac_a;
    local_c = local_b + size_b;

    uint32_t errors = M * N;

    if (snrt_cluster_core_idx() == 0) {
        for (uint32_t m = 0; m < M; m++) {
            for (uint32_t n = 0; n < N; n++) {
                uint32_t idx = m * N + n;
                switch (dtype_size) {
                    case FP64:
                        if (fabs(result[idx] - ((double *)local_c)[idx]) <
                            fabs(result[idx] * 0.00001))
                            errors--;
                        break;
                    case FP32:
                        if (fabs(result[idx] - ((float *)local_c)[idx]) <
                            fabs(result[idx] * 0.0001))
                            errors--;
                        break;
                    case FP16:
                        if (fabs(result[idx] - ((__fp16 *)local_c)[idx]) <
                            fabs(result[idx] * 0.005))
                            errors--;
                    case FP8:
                        printf("No golden model yet for fp8!\n");
                        return -1;
                        break;
                }
            }
        }
        printf("%d/%d Errors\n", errors, M * N);
    }

    return errors;
#endif

    return retcode;
}
 */