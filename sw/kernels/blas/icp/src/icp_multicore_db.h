#include "snrt.h"

// TODO: maybe rename "tiles" to "num_tiles" to be consistent with gemm
// TODO: fix function signature arguments (ref_pc, src_pc are unused currently I think)
void icp_multi_core_db(float *ref_pc, float *src_pc, uint32_t N, uint32_t tiles, float *remote_ref, float *remote_src)
{
    // ref_pc: reference point cloud
    // src_pc: source point cloud
    // N: amount of points in the clouds
    // tiles: number of tiles

    // TEMP
    // TODO
    // NOTES

    
    // calculate tile_size and allocate space on the TCDM for a src_pc and ref_pc tile as both are needed simultaneously later on
    const uint32_t tile_size = N / tiles;          // points per tile

    // two copies of each buffer for double-buffering
    float *ref_tile[2];
    float *src_tile[2];

    ref_tile[0] = (float*)snrt_l1_next();
    // TODO: do this with the snrt_align_up()?
    //src_tile[0] = snrt_align_up(ref_tile[0] + 4 * tile_size, sizeof(float));
    //ref_tile[1] = snrt_align_up(src_tile[0] + 4 * tile_size, sizeof(float));
    //src_tile[1] = snrt_align_up(ref_tile[1] + 4 * tile_size, sizeof(float));
    src_tile[0] = ref_tile[0] + 4 * tile_size;
    ref_tile[1] = src_tile[0] + 4 * tile_size;
    src_tile[1] = ref_tile[1] + 4 * tile_size;

    //float *src_tile = ref_tile + (4 * tile_size);

    // multicore QOL
    float *shared_base = src_tile[1] + (4 * tile_size);
    float *partial_centroids = shared_base;
    float *shared_centroid = shared_base;
    float *partial_H = shared_base;
    float *shared_H = shared_base;

    // transformation step full TCDM stuff
    uint32_t trans_tiles = tiles/2;
    uint32_t trans_tile_size = tile_size * 2;
    float *trans_src[2];
    trans_src[0] = ref_tile[0];
    trans_src[1] = ref_tile[0] + 4 * trans_tile_size;


    // TODO: maybe make that this is passed in the function
    uint32_t maxiter = 0;

    for (uint32_t iterations = 0; iterations < 5; iterations++)
    {
        // PERF
        snrt_mcycle();

        // calculate centroids
        float centroid_ref_pc[3] = {0.0f, 0.0f, 0.0f};
        float centroid_src_pc[3] = {0.0f, 0.0f, 0.0f};

        float shared_ref_pc[3] = {0.0f, 0.0f, 0.0f};
        float shared_src_pc[3] = {0.0f, 0.0f, 0.0f};

        const uint32_t core_num = snrt_cluster_compute_core_num();

        // calculate the sum of all points for each tile
        for (uint32_t t = 0; t < tiles+1; t++) {
            uint32_t dma_in_i = t;
            uint32_t comp_i = t - 1;

            // stream tile dma_in_i into buffer dma_in_i % 2
            if (snrt_is_dm_core() && dma_in_i < tiles) {
                snrt_dma_start_2d(ref_tile[dma_in_i % 2], remote_ref + (dma_in_i * tile_size), tile_size * sizeof(float), tile_size * sizeof(float), N * sizeof(float), 4);
                snrt_dma_start_2d(src_tile[dma_in_i % 2], remote_src + (dma_in_i * tile_size), tile_size * sizeof(float), tile_size * sizeof(float), N * sizeof(float), 4);
                snrt_dma_wait_all();
            }

            // NOTES: strided access ot the vectors of the tile to the cores
            if (snrt_is_compute_core() && comp_i >= 0 && comp_i < tiles) {
                const uint32_t core_idx = snrt_cluster_core_idx();

                // TODO: maybe remove these
                uint32_t two_tile = 2 * tile_size;
                uint32_t buffer_select = comp_i % 2;

                // need to drop homogeneous coordinates for the following computations
                // sum all points locally per core
                for (uint32_t i = core_idx; i < tile_size; i += core_num) {
                    centroid_ref_pc[0] += ref_tile[buffer_select][i];
                    centroid_ref_pc[1] += ref_tile[buffer_select][tile_size + i];
                    centroid_ref_pc[2] += ref_tile[buffer_select][two_tile + i];

                    centroid_src_pc[0] += src_tile[buffer_select][i];
                    centroid_src_pc[1] += src_tile[buffer_select][tile_size + i];
                    centroid_src_pc[2] += src_tile[buffer_select][two_tile + i];
                }

                //printf("centroid_calc: core %i\n", core_idx);
                //printf("centroid_ref_pc: core %i; [0]: %f, [1]: %f, [2]: %f\n", core_idx, centroid_ref_pc[0], centroid_ref_pc[1], centroid_ref_pc[2]);
            }
            snrt_fpu_fence();
            snrt_cluster_hw_barrier();
        }

        // TEMP
        //snrt_mcycle();


        // put local result into shared memory, where the partial centroids are saved as follows: c0_ref, c0_src, c1_ref, c1_src, ...
        if (snrt_is_compute_core()) {
            for (uint32_t i = 0; i <  3; i++) {
                const uint32_t core_idx = snrt_cluster_core_idx();

                partial_centroids[core_idx * 6 + i] = centroid_ref_pc[i];
                partial_centroids[core_idx * 6 + 3 + i] = centroid_src_pc[i];
            }
        }

        snrt_fpu_fence();
        snrt_cluster_hw_barrier();

        // sum up all partial centroids and divide them by N to get the center of the point clouds
        if (snrt_cluster_core_idx() == 0) {
            for (uint32_t i = 0; i < 6; i++) {
                float sum = 0.0f;
                for (uint32_t c = 0; c < core_num; c++) {
                    sum += partial_centroids[c * 6 + i];
                }
                shared_centroid[i] = sum / N;
                
                //printf("shared_centroid[%i]: %f\n", i, shared_centroid[i]);
            }
        }

        snrt_fpu_fence();
        snrt_cluster_hw_barrier();


        // stream result to other cores
        if (snrt_is_compute_core()) {
            for (uint32_t i = 0; i < 3; i++) {
                centroid_ref_pc[i] = shared_centroid[i];
                centroid_src_pc[i] = shared_centroid[3 + i];
            }
        }

        snrt_cluster_hw_barrier();


        // PERF
        snrt_mcycle();


        // for every tile, center points in tile and calculate partial H
        float H[9] = {0.0f};
        for (uint32_t t = 0; t < tiles + 1; t++) {
            uint32_t dma_in_i = t;
            uint32_t comp_i = t - 1;

            // stream tile dma_in_i into buffer dma_in_i % 2
            if (snrt_is_dm_core() && dma_in_i < tiles) {
                snrt_dma_start_2d(ref_tile[dma_in_i % 2], remote_ref + (dma_in_i * tile_size), tile_size * sizeof(float), tile_size * sizeof(float), N * sizeof(float), 4);
                snrt_dma_start_2d(src_tile[dma_in_i % 2], remote_src + (dma_in_i * tile_size), tile_size * sizeof(float), tile_size * sizeof(float), N * sizeof(float), 4);
                snrt_dma_wait_all();
            }

            // calculations
            if (snrt_is_compute_core() && comp_i >= 0 && comp_i < tiles) {
                const uint32_t core_idx = snrt_cluster_core_idx();
                
                uint32_t buffer_select = comp_i % 2;

                // center points in tiles
                for (uint32_t p = core_idx; p < tile_size; p += core_num) {
                    // center point p from ref_tile
                    float ref_point[3];
                    ref_point[0] = ref_tile[buffer_select][0 * tile_size + p] - centroid_ref_pc[0];
                    ref_point[1] = ref_tile[buffer_select][1 * tile_size + p] - centroid_ref_pc[1];
                    ref_point[2] = ref_tile[buffer_select][2 * tile_size + p] - centroid_ref_pc[2];

                    // center point p from src_tile
                    float src_point[3];
                    src_point[0] = src_tile[buffer_select][0 * tile_size + p] - centroid_src_pc[0];
                    src_point[1] = src_tile[buffer_select][1 * tile_size + p] - centroid_src_pc[1];
                    src_point[2] = src_tile[buffer_select][2 * tile_size + p] - centroid_src_pc[2];

                    // calculate partial H = sum(src*ref^T) from the centered points
                    for (uint32_t i = 0; i < 3; i++) {
                        H[3 * i + 0] += ref_point[0] * src_point[i];
                        H[3 * i + 1] += ref_point[1] * src_point[i];
                        H[3 * i + 2] += ref_point[2] * src_point[i];
                    }
                }
            }
            snrt_fpu_fence();
            snrt_cluster_hw_barrier();
        }

        // TEMP
        //snrt_mcycle();


        // put local H into shared memory 
        if (snrt_is_compute_core()) {
            for (uint32_t i = 0; i < 9; i++) {
                const uint32_t core_idx = snrt_cluster_core_idx();

                partial_H[core_idx * 9 + i] = H[i];
            }
        }

        snrt_fpu_fence();
        snrt_cluster_hw_barrier();

        // add up all the partial H to form the final H matrix
        if (snrt_cluster_core_idx() == 0) {
            for (uint32_t i = 0; i < 9; i++) {
                float sum = 0.0f;
                for (uint32_t c = 0; c < core_num; c++) {
                    sum += partial_H[c * 9 + i];
                }
                shared_H[i] = sum;
                //printf("final H: %f, %f, %f, %f, %f, %f, %f, %f, %f\n", shared_H[0], shared_H[1], shared_H[2], shared_H[3], shared_H[4], shared_H[5], shared_H[6], shared_H[7], shared_H[8]);
            }
        }

        snrt_fpu_fence();
        snrt_cluster_hw_barrier();

        // stream resulting H to other cores
        if (snrt_is_compute_core()) {
            for (uint32_t i = 0; i < 9; i++) {
                H[i] = shared_H[i];
            }
        }

        snrt_cluster_hw_barrier();


        // PERF
        snrt_mcycle();


        // TODO: clean up these variables (check if they are still needed here)
        // already initialize here so it is in scope for the next if block of the compute core
        float rotation_matrix[9] = {0.0f};
        float translation_vector[3] = {0.0f};
        float transformation_matrix[16] = {0.0f};
        if (snrt_cluster_core_idx() == 0) {
            // temp
            // [0, 3, 6]        [0, 1, 2]       [0*0 + 3*3 + 6*6, 0*1 + 3*4 + 6*7, 0*2 + 3*5 + 6*8]         [45, 54, 63]             H =     [0, 1, 2]
            // [1, 4, 7]    x   [3, 4, 5]   =   [1*0 + 4*3 + 7*6, 1*1 + 4*4 + 7*7, 1*2 + 4*5 + 7*8]     =   [54, 66, 78]                     [3, 4, 5]
            // [2, 5, 8]        [6, 7, 8]       [2*0 + 5*3 + 8*6, 2*1 + 5*4 + 8*7, 2*2 + 5*5 + 8*8]         [63, 78, 93]                     [6, 7, 8]

            
            // calculate S = HTH    -   works
            float S[9];
            for (uint32_t i = 0; i < 3; i++)
            {
                for (uint32_t j = 0; j < 3; j++)
                {
                    S[j * 3 + i] = (H[0 + i] * H[0 + j] + H[3 + i] * H[3 + j] + H[6 + i] * H[6 + j]);
                }
            }

            // initialize V to the identity matrix
            float V[9] = {1, 0, 0,
                          0, 1, 0,
                          0, 0, 1};

            // perform SVD to get V, since V of H are the eigenvectors of HTH
            jacobi_SVD_3x3(S, V);

            // order the eigenvalues by size in descending order:
            // first find the right order
            uint32_t a = 0;
            uint32_t b = 1;
            uint32_t c = 2;
            uint32_t t = 0;

            // ensures a > b
            if (S[3 * a + a] < S[3 * b + b]) {
                t = a;
                a = b;
                b = t;
            }
            // ensures a > b > c
            if (S[3 * a + a] < S[3 * c + c]) {
                t = c;
                c = b;
                b = a;
                a = t;
            }
            // ensures b > c
            else if (S[3 * b + b] < S[3 * c + c]) {
                t = c;
                c = b;
                b = t;
            }



            // order S and V by the previously found order
            // 2 0 0    a = 1, b = 0, c = 2     =>  change columns 0 and 1 of V
            // 0 3 0
            // 0 0 1

            uint32_t order[3] = {a, b, c};
            float V_ordered[9];
            for (uint32_t i = 0; i < 3; i++) {
                for (uint32_t j = 0; j < 3; j++) {
                    V_ordered[3 * j + i] = V[j * 3 + order[i]];
                }
            }

            // initialize U to the identity matrix
            float U[9] = {1, 0, 0,
                          0, 1, 0,
                          0, 0, 1};
            
            // calculate U by using Ui = 1/Si * HVi
            for (uint32_t j = 0; j < 3; j++) {
                float sigma = sqrtf(S[order[j] * 3 + order[j]]);
                for (uint32_t i = 0; i < 3; i++) {
                    // TODO: divide by 0 issues if sigma is small, problem for later
                    U[3 * i + j] = (1 / sigma) * (H[3 * i + 0] * V_ordered[3 * 0 + j] + H[3 * i + 1] * V_ordered[3 * 1 + j] + H[3 * i + 2] * V_ordered[3 * 2 + j]);
                }
            }


            // calculate X=VU^T
            float X[9];
            for (uint32_t i = 0; i < 3; i++)
            {
                for (uint32_t j = 0; j < 3; j++)
                {
                    X[3 * i + j] = V_ordered[3 * i + 0] * U[3 * j + 0] + V_ordered[3 * i + 1] * U[3 * j + 1] + V_ordered[3 * i + 2] * U[3 * j + 2];
                }
            }

            // check if det(X) = 1
            float X_determinant = X[0] * (X[4] * X[8] - X[5] * X[7]) -
                                  X[1] * (X[3] * X[8] - X[5] * X[6]) +
                                  X[2] * (X[3] * X[7] - X[4] * X[6]);

            if (X_determinant < 0.0f) {
                V_ordered[2] = V_ordered[2] * -1;
                V_ordered[5] = V_ordered[5] * -1;
                V_ordered[8] = V_ordered[8] * -1;

                for (uint32_t i = 0; i < 3; i++) {
                    for (uint32_t j = 0; j < 3; j++)
                    {
                        X[3 * i + j] = V_ordered[3 * i + 0] * U[3 * j + 0] + V_ordered[3 * i + 1] * U[3 * j + 1] + V_ordered[3 * i + 2] * U[3 * j + 2];
                    }
                }
            }

            // calculate rotation matrix
            for (uint32_t i = 0; i < 9; i++) {
                rotation_matrix[i] = X[i];
            }

            // calculate translation vector
            // first apply the rotation matrix to the centroid of the source pointcloud
            float rotated_src_centroid[3];
            for (uint32_t i = 0; i < 3; i++)
            {
                rotated_src_centroid[i] = rotation_matrix[3 * i + 0] * centroid_src_pc[0] +
                                          rotation_matrix[3 * i + 1] * centroid_src_pc[1] +
                                          rotation_matrix[3 * i + 2] * centroid_src_pc[2];
            }

            // then subtract rotated_src_pc from centroid_ref_pc
            translation_vector[0] = centroid_ref_pc[0] - rotated_src_centroid[0];
            translation_vector[1] = centroid_ref_pc[1] - rotated_src_centroid[1];
            translation_vector[2] = centroid_ref_pc[2] - rotated_src_centroid[2];

            // construct transformation matrix
            // R = rotation matrix, T = translation vector
            //
            // R R R T
            // R R R T
            // R R R T
            // 0 0 0 1
            float transformation_matrix[16] = {
                rotation_matrix[0], rotation_matrix[1], rotation_matrix[2], translation_vector[0],
                rotation_matrix[3], rotation_matrix[4], rotation_matrix[5], translation_vector[1],
                rotation_matrix[6], rotation_matrix[7], rotation_matrix[8], translation_vector[2],
                0.0f,               0.0f,               0.0f,               1.0f
            };

            // put the transformation matrix into shared memory
            for (uint32_t i = 0; i < 16; i++) {
                shared_base[i] = transformation_matrix[i];
            }
        }


        snrt_fpu_fence();
        snrt_cluster_hw_barrier();

        // stream transformation matrix to all cores
        if (snrt_is_compute_core()) {
            for (uint32_t i = 0; i < 16; i++) {
                transformation_matrix[i] = shared_base[i];
            }
        }

        snrt_cluster_hw_barrier();
        

        // temp
        //  trans_matrix        qi
        //  m0  m1  m2  m3      v0          m0v0 + m1v1 + m2v2 + m3v3
        //  m4  m5  m6  m7      v1          m4v0 + m5v1 + m6v2 + m7v3
        //  m8  m9  m10 m11     v2          ...
        //  m12 m13 m14 m15     v3          ...

        // notes: stream tile to TCDM -> inplace transformation application -> stream result out of TCDM -> repeat
        // TODO: use full TCDM here!

        for (uint32_t t = 0; t < trans_tiles + 2; t++) {
            uint32_t dma_in_i = t;
            uint32_t comp_i = t - 1;
            uint32_t dma_out_i = t - 2;

            // writeback transformed tile to memory
            if (snrt_is_dm_core() && dma_out_i >= 0 && dma_out_i < trans_tiles) {
                snrt_dma_start_2d(remote_src + (dma_out_i * trans_tile_size), trans_src[dma_out_i % 2], trans_tile_size * sizeof(float), N * sizeof(float), trans_tile_size * sizeof(float), 4);
                snrt_dma_wait_all();
            }


            if (snrt_is_compute_core() && comp_i >= 0 && comp_i < trans_tiles) {
                const uint32_t core_idx = snrt_cluster_core_idx();
                uint32_t buffer_select = comp_i % 2;

                for (uint32_t i = core_idx; i < trans_tile_size; i += core_num) {
                    float src_0ni = trans_src[buffer_select][i];    // 0 * tile_size + i = i
                    float src_1ni = trans_src[buffer_select][trans_tile_size + i];
                    float src_2ni = trans_src[buffer_select][2 * trans_tile_size + i];
                    float src_3ni = trans_src[buffer_select][3 * trans_tile_size + i];

                    trans_src[comp_i % 2][0 * trans_tile_size + i] = transformation_matrix[0] * src_0ni +
                                                                    transformation_matrix[1] * src_1ni +
                                                                    transformation_matrix[2] * src_2ni +
                                                                    transformation_matrix[3] * src_3ni;
                    trans_src[comp_i % 2][1 * trans_tile_size + i] = transformation_matrix[4] * src_0ni +
                                                                    transformation_matrix[5] * src_1ni +
                                                                    transformation_matrix[6] * src_2ni +
                                                                    transformation_matrix[7] * src_3ni;
                    trans_src[comp_i % 2][2 * trans_tile_size + i] = transformation_matrix[8] * src_0ni +
                                                                    transformation_matrix[9] * src_1ni +
                                                                    transformation_matrix[10] * src_2ni +
                                                                    transformation_matrix[11] * src_3ni;
                    
                    trans_src[comp_i % 2][3 * trans_tile_size + i] = transformation_matrix[12] * src_0ni +
                                                                    transformation_matrix[13] * src_1ni +
                                                                    transformation_matrix[14] * src_2ni +
                                                                    transformation_matrix[15] * src_3ni;
                }
            }

            //snrt_fpu_fence();
            //snrt_cluster_hw_barrier();

            // TEMP
            //snrt_mcycle();

            if (snrt_is_dm_core() && dma_in_i < trans_tiles) {
                snrt_dma_start_2d(trans_src[dma_in_i % 2], remote_src + (dma_in_i * trans_tile_size), trans_tile_size * sizeof(float), trans_tile_size * sizeof(float), N * sizeof(float), 4);
                snrt_dma_wait_all();
            }

            snrt_fpu_fence();
            snrt_cluster_hw_barrier();
        }    


        // PERF
        snrt_mcycle();


        // convergence check
        // TODO: implement convergence check
        if (iterations >= maxiter) {
            break;
        }
    }
}