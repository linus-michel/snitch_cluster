#include "snrt.h"

// TODO: maybe rename "tiles" to "num_tiles" to be consistent with gemm
// TODO: fix function signature arguments (ref_pc, src_pc are unused currently I think)
void icp_multi_core_db_assembly(float *ref_pc, float *src_pc, int N, int tiles, float *remote_ref, float *remote_src)
{
    // ref_pc: reference point cloud
    // src_pc: source point cloud
    // N: amount of points in the clouds
    // tiles: number of tiles

    // TEMP
    // TODO
    // NOTES

    
    // calculate tile_size and allocate space on the TCDM for a src_pc and ref_pc tile as both are needed simultaneously later on
    int tile_size = N / tiles;          // points per tile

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
    int trans_tiles = tiles/2;
    int trans_tile_size = tile_size * 2;
    float *trans_src[2];
    trans_src[0] = ref_tile[0];
    trans_src[1] = ref_tile[0] + 4 * trans_tile_size;


    // TODO: maybe make that this is passed in the function
    int maxiter = 0;

    for (int iterations = 0; iterations < 5; iterations++)
    {
        // calculate centroids
        float centroid_ref_pc[3] = {0.0f, 0.0f, 0.0f};
        float centroid_src_pc[3] = {0.0f, 0.0f, 0.0f};

        float shared_ref_pc[3] = {0.0f, 0.0f, 0.0f};
        float shared_src_pc[3] = {0.0f, 0.0f, 0.0f};

        double ref_acc[3] = {0.0, 0.0, 0.0};
        double src_acc[3] = {0.0, 0.0, 0.0};

        const uint32_t core_num = snrt_cluster_compute_core_num();

        // configure the ssr
        int n_pairs = tile_size / 2 / core_num;
        if (snrt_is_compute_core()) {
            snrt_ssr_loop_2d(SNRT_SSR_DM0, 3, n_pairs, tile_size * sizeof(float), core_num * 2 * sizeof(float));
            snrt_ssr_loop_2d(SNRT_SSR_DM1, 3, n_pairs, tile_size * sizeof(float), core_num * 2 * sizeof(float));
        }

        // calculate the sum of all points for each tile
        for (int t = 0; t < tiles+1; t++) {
            int dma_in_i = t;
            int comp_i = t - 1;

            // stream tile dma_in_i into buffer dma_in_i % 2
            if (snrt_is_dm_core() && dma_in_i < tiles) {
                snrt_dma_start_2d(ref_tile[dma_in_i % 2], remote_ref + (dma_in_i * tile_size), tile_size * sizeof(float), tile_size * sizeof(float), N * sizeof(float), 4);
                snrt_dma_start_2d(src_tile[dma_in_i % 2], remote_src + (dma_in_i * tile_size), tile_size * sizeof(float), tile_size * sizeof(float), N * sizeof(float), 4);
                snrt_dma_wait_all();
            }

            // NOTES: strided access ot the vectors of the tile to the cores
            if (snrt_is_compute_core() && comp_i >= 0 && comp_i < tiles) {
                const uint32_t core_idx = snrt_cluster_core_idx();
                int buffer_select = comp_i % 2;

                // use ssr; SSR_index, SSR_dimensions, pointer to the data
                snrt_ssr_read(SNRT_SSR_DM0, SNRT_SSR_2D, ref_tile[buffer_select] + 2 * core_idx);   // ref_tile ssr
                snrt_ssr_read(SNRT_SSR_DM1, SNRT_SSR_2D, src_tile[buffer_select] + 2 * core_idx);   // src_tile ssr
                snrt_ssr_enable();

                asm volatile(
                    "frep.o %[n_frep], 6, 0, 0 \n"
                    "vfadd.s %[ref0], %[ref0], ft0 \n"
                    "vfadd.s %[ref1], %[ref1], ft0 \n"
                    "vfadd.s %[ref2], %[ref2], ft0 \n"
                    "vfadd.s %[src0], %[src0], ft1 \n"
                    "vfadd.s %[src1], %[src1], ft1 \n"
                    "vfadd.s %[src2], %[src2], ft1 \n"
                    : [ ref0 ] "+f"(ref_acc[0]),
                      [ ref1 ] "+f"(ref_acc[1]),
                      [ ref2 ] "+f"(ref_acc[2]),
                      [ src0 ] "+f"(src_acc[0]),
                      [ src1 ] "+f"(src_acc[1]),
                      [ src2 ] "+f"(src_acc[2])
                    : [ n_frep ] "r"(n_pairs - 1)
                    : "ft0", "ft1", "ft2", "memory"
                );

                snrt_fpu_fence();
                snrt_ssr_disable();

                // need to drop homogeneous coordinates for the following computations
                // sum all points locally per core
                /*
                for (int i = core_idx; i < tile_size; i += core_num) {
                    centroid_ref_pc[0] += ref_tile[buffer_select][i];
                    centroid_ref_pc[1] += ref_tile[buffer_select][tile_size + i];
                    centroid_ref_pc[2] += ref_tile[buffer_select][two_tile + i];

                    centroid_src_pc[0] += src_tile[buffer_select][i];
                    centroid_src_pc[1] += src_tile[buffer_select][tile_size + i];
                    centroid_src_pc[2] += src_tile[buffer_select][two_tile + i];
                }
                */

                //printf("centroid_calc: core %i\n", core_idx);
                //printf("centroid_ref_pc: core %i; [0]: %f, [1]: %f, [2]: %f\n", core_idx, centroid_ref_pc[0], centroid_ref_pc[1], centroid_ref_pc[2]);
            }
            snrt_fpu_fence();
            snrt_cluster_hw_barrier();
        }

        // TEMP
        //snrt_mcycle();

        if (snrt_is_compute_core()) {
            snrt_fpu_fence();
            for (int i = 0; i < 3; i++) {
                centroid_ref_pc[i] = ((float *)&ref_acc[i])[0] + ((float *)&ref_acc[i])[1];
                centroid_src_pc[i] = ((float *)&src_acc[i])[0] + ((float *)&src_acc[i])[1];
            }
        }


        // put local result into shared memory, where the partial centroids are saved as follows: c0_ref, c0_src, c1_ref, c1_src, ...
        if (snrt_is_compute_core()) {
            for (int i = 0; i <  3; i++) {
                const uint32_t core_idx = snrt_cluster_core_idx();

                partial_centroids[core_idx * 6 + i] = centroid_ref_pc[i];
                partial_centroids[core_idx * 6 + 3 + i] = centroid_src_pc[i];
            }
        }

        snrt_fpu_fence();
        snrt_cluster_hw_barrier();

        // sum up all partial centroids and divide them by N to get the center of the point clouds
        if (snrt_cluster_core_idx() == 0) {
            for (int i = 0; i < 6; i++) {
                float sum = 0.0f;
                for (int c = 0; c < core_num; c++) {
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
            for (int i = 0; i < 3; i++) {
                centroid_ref_pc[i] = shared_centroid[i];
                centroid_src_pc[i] = shared_centroid[3 + i];
            }
        }

        snrt_cluster_hw_barrier();


        // for ssr/assembly (what "float ref_point[3];" used to do)
        double ref0, ref1, ref2, src0, src1, src2;
        double H[9] = {0.0f};
        double double_ref_pc[3] = {0.0};
        double double_src_pc[3] = {0.0};
 
        // for every tile, center points in tile and calculate partial H
        //float H[9] = {0.0f};
        for (int t = 0; t < tiles + 1; t++) {
            int dma_in_i = t;
            int comp_i = t - 1;

            // stream tile dma_in_i into buffer dma_in_i % 2
            if (snrt_is_dm_core() && dma_in_i < tiles) {
                snrt_dma_start_2d(ref_tile[dma_in_i % 2], remote_ref + (dma_in_i * tile_size), tile_size * sizeof(float), tile_size * sizeof(float), N * sizeof(float), 4);
                snrt_dma_start_2d(src_tile[dma_in_i % 2], remote_src + (dma_in_i * tile_size), tile_size * sizeof(float), tile_size * sizeof(float), N * sizeof(float), 4);
                snrt_dma_wait_all();
            }

            // calculations
            if (snrt_is_compute_core() && comp_i >= 0 && comp_i < tiles) {
                const uint32_t core_idx = snrt_cluster_core_idx();
                int buffer_select = comp_i % 2;

                // use ssr; SSR_index, SSR_dimensions, pointer to the data
                snrt_ssr_read(SNRT_SSR_DM0, SNRT_SSR_2D, ref_tile[buffer_select] + 2 * core_idx);   // ref_tile ssr
                snrt_ssr_read(SNRT_SSR_DM1, SNRT_SSR_2D, src_tile[buffer_select] + 2 * core_idx);   // src_tile ssr
                snrt_ssr_enable();

                asm volatile(
                    "frep.o %[n_frep], 15, 0, 0 \n"
                    // center the points
                    "vfsub.s %[ref0], ft0, %[sc0] \n"
                    "vfsub.s %[ref1], ft0, %[sc1] \n"
                    "vfsub.s %[ref2], ft0, %[sc2] \n"
                    "vfsub.s %[src0], ft1, %[rc0] \n"
                    "vfsub.s %[src1], ft1, %[rc1] \n"
                    "vfsub.s %[src2], ft1, %[rc2] \n"
                    // calculate partial H
                    "vfmac.s %[H0], %[ref0], %[src0] \n"
                    "vfmac.s %[H1], %[ref1], %[src0] \n"
                    "vfmac.s %[H2], %[ref2], %[src0] \n"
                    "vfmac.s %[H3], %[ref0], %[src1] \n"
                    "vfmac.s %[H4], %[ref1], %[src1] \n"
                    "vfmac.s %[H5], %[ref2], %[src1] \n"
                    "vfmac.s %[H6], %[ref0], %[src2] \n"
                    "vfmac.s %[H7], %[ref1], %[src2] \n"
                    "vfmac.s %[H8], %[ref2], %[src2] \n"
                    : [ H0 ] "+f"(H[0]), [ H1 ] "+f"(H[1]), [ H2 ] "+f"(H[2]),
                      [ H3 ] "+f"(H[3]), [ H4 ] "+f"(H[4]), [ H5 ] "+f"(H[5]),
                      [ H6 ] "+f"(H[6]), [ H7 ] "+f"(H[7]), [ H8 ] "+f"(H[8]),
                      [ ref0 ] "+f"(ref0), [ ref1 ] "+f"(ref1), [ ref2 ] "+f"(ref2),
                      [ src0 ] "+f"(src0), [ src1 ] "+f"(src1), [ src2 ] "+f"(src2)
                    : [ n_frep ] "r"(n_pairs - 1),
                      [ sc0 ] "f"(double_src_pc[0]), [ sc1 ] "f"(double_src_pc[1]), [ sc2 ] "f"(double_src_pc[2]),
                      [ rc0 ] "f"(double_ref_pc[0]), [ rc1 ] "f"(double_ref_pc[1]), [ rc2 ] "f"(double_ref_pc[2])
                    : "ft0", "ft1", "ft2", "memory"
                );

                snrt_fpu_fence();
                snrt_ssr_disable();

                /*
                // center points in tiles
                for (int p = core_idx; p < tile_size; p += core_num) {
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
                    for (int i = 0; i < 3; i++) {
                        H[3 * i + 0] += ref_point[0] * src_point[i];
                        H[3 * i + 1] += ref_point[1] * src_point[i];
                        H[3 * i + 2] += ref_point[2] * src_point[i];
                    }
                }
                */
            }
            snrt_fpu_fence();
            snrt_cluster_hw_barrier();
            
        }

        // TEMP
        //snrt_mcycle();


        // put local H into shared memory 
        if (snrt_is_compute_core()) {
            for (int i = 0; i < 9; i++) {
                const uint32_t core_idx = snrt_cluster_core_idx();

                partial_H[core_idx * 9 + i] = H[i];
            }
        }

        snrt_fpu_fence();
        snrt_cluster_hw_barrier();

        // add up all the partial H to form the final H matrix
        if (snrt_cluster_core_idx() == 0) {
            for (int i = 0; i < 9; i++) {
                float sum = 0.0f;
                for (int c = 0; c < core_num; c++) {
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
            for (int i = 0; i < 9; i++) {
                H[i] = shared_H[i];
            }
        }

        snrt_cluster_hw_barrier();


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
            for (int i = 0; i < 3; i++)
            {
                for (int j = 0; j < 3; j++)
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
            int a = 0;
            int b = 1;
            int c = 2;
            int t = 0;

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

            int order[3] = {a, b, c};
            float V_ordered[9];
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    V_ordered[3 * j + i] = V[j * 3 + order[i]];
                }
            }

            // initialize U to the identity matrix
            float U[9] = {1, 0, 0,
                          0, 1, 0,
                          0, 0, 1};
            
            // calculate U by using Ui = 1/Si * HVi
            for (int j = 0; j < 3; j++) {
                float sigma = sqrtf(S[order[j] * 3 + order[j]]);
                for (int i = 0; i < 3; i++) {
                    // TODO: divide by 0 issues if sigma is small, problem for later
                    U[3 * i + j] = (1 / sigma) * (H[3 * i + 0] * V_ordered[3 * 0 + j] + H[3 * i + 1] * V_ordered[3 * 1 + j] + H[3 * i + 2] * V_ordered[3 * 2 + j]);
                }
            }


            // calculate X=VU^T
            float X[9];
            for (int i = 0; i < 3; i++)
            {
                for (int j = 0; j < 3; j++)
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

                for (int i = 0; i < 3; i++) {
                    for (int j = 0; j < 3; j++)
                    {
                        X[3 * i + j] = V_ordered[3 * i + 0] * U[3 * j + 0] + V_ordered[3 * i + 1] * U[3 * j + 1] + V_ordered[3 * i + 2] * U[3 * j + 2];
                    }
                }
            }

            // calculate rotation matrix
            for (int i = 0; i < 9; i++) {
                rotation_matrix[i] = X[i];
            }

            // calculate translation vector
            // first apply the rotation matrix to the centroid of the source pointcloud
            float rotated_src_centroid[3];
            for (int i = 0; i < 3; i++)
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
            for (int i = 0; i < 16; i++) {
                shared_base[i] = transformation_matrix[i];
            }
        }


        snrt_fpu_fence();
        snrt_cluster_hw_barrier();

        // stream transformation matrix to all cores
        if (snrt_is_compute_core()) {
            for (int i = 0; i < 16; i++) {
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

        for (int t = 0; t < trans_tiles + 2; t++) {
            int dma_in_i = t;
            int comp_i = t - 1;
            int dma_out_i = t - 2;

            // writeback transformed tile to memory
            if (snrt_is_dm_core() && dma_out_i >= 0 && dma_out_i < trans_tiles) {
                snrt_dma_start_2d(remote_src + (dma_out_i * trans_tile_size), trans_src[dma_out_i % 2], trans_tile_size * sizeof(float), N * sizeof(float), trans_tile_size * sizeof(float), 4);
                snrt_dma_wait_all();
            }


            if (snrt_is_compute_core() && comp_i >= 0 && comp_i < trans_tiles) {
                const uint32_t core_idx = snrt_cluster_core_idx();
                int buffer_select = comp_i % 2;

                for (int i = core_idx; i < trans_tile_size; i += core_num) {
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

        // convergence check
        // TODO: implement convergence check
        if (iterations >= maxiter) {
            break;
        }
    }
}