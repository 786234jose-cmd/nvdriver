#pragma once
// Row list + liveness mask of the sparse attention in one launch instead of ~25 small ones (see qsa_rows in qwen4exp.cpp).
// rows = live ? cell : -1 (i32), mask = live ? 0 : -inf (f16); live = the pick scored above -inf and the cell is in [0, n_kv).
static __global__ void k_qsa_list(const int32_t * __restrict__ top_k, const float * __restrict__ score, const int32_t * __restrict__ pool_idxs, const int32_t * __restrict__ tail,
        int32_t * __restrict__ rows, uint16_t * __restrict__ mask, const int n_top, const int n_pool, const int kpool, const int n_tail, const int n_rows, const int n_kv, const int64_t n) {
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x)*blockDim.x) {
        const int t = int(i/n_rows), e = int(i - int64_t(t)*n_rows);
        int cell = -1;
        if (e < n_top*kpool) {
            const int p = top_k[int64_t(t)*n_top + e/kpool];
            if (score[int64_t(t)*n_pool + p] > -1e30f) { cell = pool_idxs[int64_t(p)*kpool + e%kpool]; }
        } else if (e < n_top*kpool + n_tail) {
            cell = tail[int64_t(t)*n_tail + e - n_top*kpool];
        }
        const bool live = cell >= 0 && cell < n_kv;
        rows[i] = live ? cell : -1;
        mask[i] = live ? 0 : 0xFC00;
    }
}

// [TAG_PF250_QSA_LIST_2D] 2D launch (grid.y = token) eliminates the 64-bit i / n_rows division and keeps score/tail rows in L1.
static __global__ void k_qsa_list_2d(const int32_t * __restrict__ top_k, const float * __restrict__ score, const int32_t * __restrict__ pool_idxs, const int32_t * __restrict__ tail,
        int32_t * __restrict__ rows, uint16_t * __restrict__ mask, const int n_top, const int n_pool, const int kpool, const int n_tail, const int n_rows, const int n_kv) {
    const int t = blockIdx.y;
    const int e = blockIdx.x*blockDim.x + threadIdx.x;
    if (e >= n_rows) { return; }
    int cell = -1;
    if (e < n_top*kpool) {
        const int p = top_k[int64_t(t)*n_top + e/kpool];
        if (score[int64_t(t)*n_pool + p] > -1e30f) { cell = pool_idxs[int64_t(p)*kpool + e%kpool]; }
    } else if (e < n_top*kpool + n_tail) {
        cell = tail[int64_t(t)*n_tail + e - n_top*kpool];
    }
    const int64_t i = int64_t(t)*n_rows + e;
    const bool live = cell >= 0 && cell < n_kv;
    rows[i] = live ? cell : -1;
    mask[i] = live ? 0 : 0xFC00;
}

// returns the number of nodes to skip after node i, 0 if the pattern does not match exactly
static int ggml_cuda_try_qsa_list(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, const int i) {
    static const bool on = !getenv("GGML_CUDA_QSA_LIST") || atoi(getenv("GGML_CUDA_QSA_LIST")) != 0;
    const ggml_tensor * first = cg->nodes[i];
    if (!on || first->op != GGML_OP_GET_ROWS || first->src[1]->op != GGML_OP_TOP_K) { return 0; }
    static const bool log = getenv("GGML_CUDA_QSA_LIST_LOG") != nullptr;
    auto no = [&](const int line) { static int told = 0; if (log && told++ < 12) { fprintf(stderr, "QSALIST no match, line %d, node %d %s\n", line, i, first->name); } return 0; };
    int end = -1;
    for (int j = i + 1; j < std::min(cg->n_nodes, i + 64); ++j) {
        if (cg->nodes[j]->type == GGML_TYPE_I32 && cg->nodes[j]->op == GGML_OP_CPY && strncmp(cg->nodes[j]->name, "indexer_rows", 12) == 0) { end = j; break; }
    }
    if (end < 0) { return 0; } // e.g. the top-k of the sampler
    const ggml_tensor * rows = cg->nodes[end], * mask = nullptr, * tscore = nullptr, * ridx = nullptr, * tail = nullptr;
    int n_get = 0, n_concat = 0, n_clamp = 0, n_scale = 0, n_step = 0, n_rep = 0, n_fill = 0, n_cpy = 0, n_mul = 0;
    float n_kv = -1.0f;
    for (int j = i; j <= end; ++j) {
        const ggml_tensor * n = cg->nodes[j];
        if (n->flags & GGML_TENSOR_FLAG_OUTPUT) { return no(__LINE__); }
        if (ggml_cuda_is_view_or_noop(n)) { continue; }
        switch (n->op) {
            case GGML_OP_GET_ROWS: ++n_get; (n->type == GGML_TYPE_I32 ? ridx : tscore) = n; break;
            case GGML_OP_CONCAT:   ++n_concat; if (n->type == GGML_TYPE_I32) { tail = n->src[1]; } break;
            case GGML_OP_CLAMP:    ++n_clamp; break;
            case GGML_OP_SCALE:    ++n_scale; if (ggml_get_op_params_f32(n, 0) == -1.0f) { n_kv = ggml_get_op_params_f32(n, 1); } break;
            case GGML_OP_UNARY:    if (ggml_get_unary_op(n) != GGML_UNARY_OP_STEP) { return no(__LINE__); } ++n_step; break;
            case GGML_OP_REPEAT:   ++n_rep; break;
            case GGML_OP_FILL:     ++n_fill; break;
            case GGML_OP_MUL:      ++n_mul; break;
            case GGML_OP_CPY:      ++n_cpy; if (n->type == GGML_TYPE_F16) { mask = n; } break;
            default: if (log) { fprintf(stderr, "QSALIST unexpected op %s %s\n", ggml_op_name(n->op), n->name); } return no(__LINE__);
        }
    }
    const bool pad = n_concat == 4;
    { static int told = 0; if (log && told++ < 3) { fprintf(stderr, "QSALIST counts get %d concat %d clamp %d scale %d step %d rep %d fill %d mul %d cpy %d | mask %d tscore %d ridx %d tail %d n_kv %.0f\n", n_get, n_concat, n_clamp, n_scale, n_step, n_rep, n_fill, n_mul, n_cpy, mask != nullptr, tscore != nullptr, ridx != nullptr, tail != nullptr, n_kv); } }
    if (n_get != 2 || (n_concat != 2 && !pad) || n_clamp != 3 || n_scale != 6 || n_step != 1 || n_rep != 1 || n_fill != (pad ? 3 : 1) || n_mul != 3 || n_cpy != 3 ||
            !mask || !tscore || !ridx || !tail || n_kv < 1.0f) { return no(__LINE__); }
    // nothing but the two results may be used later (views of the mask included)
    for (int j = i; j < end; ++j) {
        const ggml_tensor * n = cg->nodes[j];
        if (n == mask || n->view_src == mask) { continue; }
        int uses = 0;
        for (int k = j; k <= end; ++k) { // a cast lists itself as a source
            for (int s = 0; s < GGML_MAX_SRC; ++s) { uses += cg->nodes[k]->src[s] == n; }
        }
        if (uses != ggml_node_get_use_count(cg, j)) { return no(__LINE__); }
    }
    const ggml_tensor * top_k = first->src[1], * score = tscore->src[0], * pool = ridx->src[0];
    const int64_t n_top = top_k->ne[0], n_tok = top_k->ne[1], kpool = pool->ne[0], n_rows = rows->ne[0], n_tail = tail->ne[0], n_pool = score->ne[1];
    const void * ridx_ids = ridx->src[1]->data;
    if (tscore != first || ridx_ids != top_k->data || score->type != GGML_TYPE_F32 || score->ne[0] != 1 || score->ne[2] != n_tok || pool->type != GGML_TYPE_I32 || pool->ne[1] != n_pool ||
            tail->type != GGML_TYPE_I32 || ggml_nelements(tail) != n_tail*n_tok || rows->ne[1] != n_tok || ggml_nelements(rows) != n_rows*n_tok || ggml_nelements(mask) != n_rows*n_tok || n_rows < n_top*kpool + n_tail ||
            !ggml_is_contiguous(top_k) || !ggml_is_contiguous(score) || !ggml_is_contiguous(pool) || !ggml_is_contiguous(tail) || !ggml_is_contiguous(rows) || !ggml_is_contiguous(mask)) { return no(__LINE__); }
    // an output may reuse the memory of an input that dies inside the span
    auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * x = (const char *) a->data, * y = (const char *) b->data;
        return x < y + ggml_nbytes(b) && y < x + ggml_nbytes(a);
    };
    bool clash = false;
    for (const ggml_tensor * in : {top_k, score, pool, tail}) { clash = clash || overlap(rows, in) || overlap(mask, in); }
    const int64_t n = n_rows*n_tok;
    cudaStream_t stream = ctx->stream();
    ggml_cuda_pool_alloc<int32_t>  rows_t(ctx->pool(), clash ? n : 1);
    ggml_cuda_pool_alloc<uint16_t> mask_t(ctx->pool(), clash ? n : 1);
    static const bool list_2d = getenv("GGML_CUDA_QSA_LIST_2D") && atoi(getenv("GGML_CUDA_QSA_LIST_2D")) != 0;
    if (list_2d && n_tok <= 65535 && n_rows > 0) {
        dim3 grid((unsigned) ((n_rows + 255)/256), (unsigned) n_tok, 1);
        k_qsa_list_2d<<<grid, 256, 0, stream>>>((const int32_t *) top_k->data, (const float *) score->data, (const int32_t *) pool->data, (const int32_t *) tail->data,
            clash ? rows_t.ptr : (int32_t *) rows->data, clash ? mask_t.ptr : (uint16_t *) mask->data, (int) n_top, (int) n_pool, (int) kpool, (int) n_tail, (int) n_rows, (int) n_kv);
    } else {
        k_qsa_list<<<std::min<int64_t>(256, (n + 255)/256), 256, 0, stream>>>((const int32_t *) top_k->data, (const float *) score->data, (const int32_t *) pool->data, (const int32_t *) tail->data,
            clash ? rows_t.ptr : (int32_t *) rows->data, clash ? mask_t.ptr : (uint16_t *) mask->data, (int) n_top, (int) n_pool, (int) kpool, (int) n_tail, (int) n_rows, (int) n_kv, n);
    }
    if (clash) {
        CUDA_CHECK(cudaMemcpyAsync(rows->data, rows_t.ptr, n*sizeof(int32_t),  cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(mask->data, mask_t.ptr, n*sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaGetLastError());
    static int told = 0;
    if (getenv("GGML_CUDA_QSA_LIST_LOG") && told < 4) { ++told; fprintf(stderr, "QSALIST fused %d nodes, tokens %d, rows %d, clash %d\n", end - i + 1, (int) n_tok, (int) n_rows, (int) clash); }
    return end - i;
}
