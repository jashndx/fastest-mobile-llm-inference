#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#endif

namespace lfm_tinydraft {

struct Int8Linear {
    int rows = 0;
    int cols = 0;
    std::vector<int8_t> w;
    std::vector<float> scales;

    bool read_from(std::ifstream & f, int r, int c) {
        rows = r;
        cols = c;
        w.resize(static_cast<size_t>(r) * c);
        scales.resize(static_cast<size_t>(r));
        f.read(reinterpret_cast<char *>(w.data()), static_cast<std::streamsize>(w.size()));
        f.read(reinterpret_cast<char *>(scales.data()), static_cast<std::streamsize>(scales.size() * sizeof(float)));
        return static_cast<bool>(f);
    }
};

inline void quantize_vec_i8(const float * x, int n, int8_t * x_q, float & x_scale) {
    float max_abs = 1e-8f;
    for (int i = 0; i < n; ++i) {
        const float a = std::fabs(x[i]);
        if (a > max_abs) max_abs = a;
    }
    x_scale = max_abs / 127.0f;
    const float inv = 127.0f / max_abs;
    for (int i = 0; i < n; ++i) {
        int q = static_cast<int>(std::lrintf(x[i] * inv));
        if (q > 127) q = 127;
        else if (q < -127) q = -127;
        x_q[i] = static_cast<int8_t>(q);
    }
}

inline void matvec_i8_range(
    const Int8Linear & mat,
    const int8_t * x_q,
    float x_scale,
    int r_beg,
    int r_end,
    float * out
) {
    const int K = mat.cols;
    const int8_t * W = mat.w.data();
    const float * sc = mat.scales.data();

#if defined(__ARM_FEATURE_DOTPROD)
    int r = r_beg;
    for (; r + 4 <= r_end; r += 4) {
        const int8_t * w0 = W + static_cast<size_t>(r) * K;
        const int8_t * w1 = w0 + K;
        const int8_t * w2 = w1 + K;
        const int8_t * w3 = w2 + K;
        int32x4_t a0 = vdupq_n_s32(0);
        int32x4_t a1 = vdupq_n_s32(0);
        int32x4_t a2 = vdupq_n_s32(0);
        int32x4_t a3 = vdupq_n_s32(0);
        int k = 0;
        for (; k + 32 <= K; k += 32) {
            const int8x16_t xv0 = vld1q_s8(x_q + k);
            const int8x16_t xv1 = vld1q_s8(x_q + k + 16);
            a0 = vdotq_s32(a0, vld1q_s8(w0 + k), xv0);
            a1 = vdotq_s32(a1, vld1q_s8(w1 + k), xv0);
            a2 = vdotq_s32(a2, vld1q_s8(w2 + k), xv0);
            a3 = vdotq_s32(a3, vld1q_s8(w3 + k), xv0);
            a0 = vdotq_s32(a0, vld1q_s8(w0 + k + 16), xv1);
            a1 = vdotq_s32(a1, vld1q_s8(w1 + k + 16), xv1);
            a2 = vdotq_s32(a2, vld1q_s8(w2 + k + 16), xv1);
            a3 = vdotq_s32(a3, vld1q_s8(w3 + k + 16), xv1);
        }
        for (; k + 16 <= K; k += 16) {
            const int8x16_t xv = vld1q_s8(x_q + k);
            a0 = vdotq_s32(a0, vld1q_s8(w0 + k), xv);
            a1 = vdotq_s32(a1, vld1q_s8(w1 + k), xv);
            a2 = vdotq_s32(a2, vld1q_s8(w2 + k), xv);
            a3 = vdotq_s32(a3, vld1q_s8(w3 + k), xv);
        }
        out[r + 0] = static_cast<float>(vaddvq_s32(a0)) * sc[r + 0] * x_scale;
        out[r + 1] = static_cast<float>(vaddvq_s32(a1)) * sc[r + 1] * x_scale;
        out[r + 2] = static_cast<float>(vaddvq_s32(a2)) * sc[r + 2] * x_scale;
        out[r + 3] = static_cast<float>(vaddvq_s32(a3)) * sc[r + 3] * x_scale;
    }
    for (; r < r_end; ++r) {
        const int8_t * wr = W + static_cast<size_t>(r) * K;
        int32x4_t acc = vdupq_n_s32(0);
        int k = 0;
        for (; k + 16 <= K; k += 16) {
            acc = vdotq_s32(acc, vld1q_s8(wr + k), vld1q_s8(x_q + k));
        }
        int32_t s = vaddvq_s32(acc);
        for (; k < K; ++k) s += static_cast<int32_t>(wr[k]) * x_q[k];
        out[r] = static_cast<float>(s) * sc[r] * x_scale;
    }
#else
    for (int r = r_beg; r < r_end; ++r) {
        const int8_t * wr = W + static_cast<size_t>(r) * K;
        int32_t s = 0;
        for (int k = 0; k < K; ++k) s += static_cast<int32_t>(wr[k]) * x_q[k];
        out[r] = static_cast<float>(s) * sc[r] * x_scale;
    }
#endif
}

class DraftWorkerPool {
public:
    explicit DraftWorkerPool(int n_threads) : n_threads_(std::max(1, n_threads)) {
        for (int t = 1; t < n_threads_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    ~DraftWorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            active_ = true;
        }
        cv_.notify_all();
        for (auto & th : workers_) th.join();
    }

    void begin_burst() {
        if (n_threads_ <= 1) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            active_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
    }

    void end_burst() {
        if (n_threads_ <= 1) return;
        std::lock_guard<std::mutex> lk(mu_);
        active_.store(false, std::memory_order_release);
    }

    void matvec(const Int8Linear & mat, const int8_t * x_q, float x_scale, float * out) {
        if (n_threads_ <= 1 || mat.rows < 512) {
            matvec_i8_range(mat, x_q, x_scale, 0, mat.rows, out);
            return;
        }
        cur_mat_ = &mat;
        cur_xq_ = x_q;
        cur_xs_ = x_scale;
        cur_out_ = out;
        done_count_.store(0, std::memory_order_relaxed);
        job_gen_.fetch_add(1, std::memory_order_release);
        const int r1 = mat.rows / n_threads_;
        matvec_i8_range(mat, x_q, x_scale, 0, r1, out);
        while (done_count_.load(std::memory_order_acquire) < n_threads_ - 1) {}
    }

private:
    void worker_loop(int tid) {
        int seen_gen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return active_.load(std::memory_order_acquire) || stop_.load(std::memory_order_acquire); });
                if (stop_.load(std::memory_order_acquire)) return;
            }
            while (active_.load(std::memory_order_acquire) && !stop_.load(std::memory_order_acquire)) {
                const int g = job_gen_.load(std::memory_order_acquire);
                if (g != seen_gen) {
                    seen_gen = g;
                    const int rows = cur_mat_->rows;
                    const int r0 = (rows * tid) / n_threads_;
                    const int r1 = (rows * (tid + 1)) / n_threads_;
                    matvec_i8_range(*cur_mat_, cur_xq_, cur_xs_, r0, r1, cur_out_);
                    done_count_.fetch_add(1, std::memory_order_release);
                }
            }
        }
    }

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> active_{false};
    std::atomic<bool> stop_{false};
    std::atomic<int> job_gen_{0};
    std::atomic<int> done_count_{0};
    const Int8Linear * cur_mat_ = nullptr;
    const int8_t * cur_xq_ = nullptr;
    float cur_xs_ = 1.0f;
    float * cur_out_ = nullptr;
};

class TinyDraft1LModel {
public:
    bool load(const std::string & path, int max_ctx = 2048, int n_threads = 2) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "TinyDraft1L: cannot open %s\n", path.c_str());
            return false;
        }
        uint32_t hdr[10] = {};
        f.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
        if (!f || hdr[0] != 0x4454464Cu || (hdr[1] != 1 && hdr[1] != 2)) {
            std::fprintf(stderr, "TinyDraft: invalid header magic/version\n");
            return false;
        }
        const uint32_t ver = hdr[1];
        v_full_ = static_cast<int>(hdr[2]);
        v_hot_ = static_cast<int>(hdr[3]);
        d_target_ = static_cast<int>(hdr[4]);
        d_draft_ = static_cast<int>(hdr[5]);
        d_tok_ = static_cast<int>(hdr[6]);
        n_heads_ = static_cast<int>(hdr[7]);
        n_kv_ = static_cast<int>(hdr[8]);
        d_ffn_ = static_cast<int>(hdr[9]);
        n_layers_ = 1;
        if (ver == 2) {
            uint32_t nl = 1;
            f.read(reinterpret_cast<char *>(&nl), sizeof(nl));
            n_layers_ = static_cast<int>(nl);
        }
        head_dim_ = d_draft_ / n_heads_;
        max_ctx_ = max_ctx;

        hot_to_full_.resize(static_cast<size_t>(v_hot_));
        f.read(reinterpret_cast<char *>(hot_to_full_.data()), static_cast<std::streamsize>(v_hot_ * sizeof(int32_t)));

        tok_emb_q_.resize(static_cast<size_t>(v_full_) * d_tok_);
        tok_emb_sc_.resize(static_cast<size_t>(v_full_));
        f.read(reinterpret_cast<char *>(tok_emb_q_.data()), static_cast<std::streamsize>(tok_emb_q_.size()));
        f.read(reinterpret_cast<char *>(tok_emb_sc_.data()), static_cast<std::streamsize>(tok_emb_sc_.size() * sizeof(float)));

        const int q_dim = n_heads_ * head_dim_;
        const int kv_dim = n_kv_ * head_dim_;
        if (!tok_up_.read_from(f, d_draft_, d_tok_) ||
            !proj_h_.read_from(f, d_draft_, d_target_) ||
            !fuse_.read_from(f, d_draft_, 2 * d_draft_)) {
            std::fprintf(stderr, "TinyDraft: truncated shared weights\n");
            return false;
        }

        layers_.resize(n_layers_);
        head_norm_.resize(d_draft_);
        if (ver == 1) {
            auto & L = layers_[0];
            if (!L.wq.read_from(f, q_dim, d_draft_) ||
                !L.wk.read_from(f, kv_dim, d_draft_) ||
                !L.wv.read_from(f, kv_dim, d_draft_) ||
                !L.wo.read_from(f, d_draft_, q_dim) ||
                !L.w_gate.read_from(f, d_ffn_, d_draft_) ||
                !L.w_up.read_from(f, d_ffn_, d_draft_) ||
                !L.w_down.read_from(f, d_draft_, d_ffn_) ||
                !lm_head_.read_from(f, v_hot_, d_draft_)) {
                std::fprintf(stderr, "TinyDraft: truncated v1 weights\n");
                return false;
            }
            L.attn_norm.resize(d_draft_);
            L.ffn_norm.resize(d_draft_);
            f.read(reinterpret_cast<char *>(L.attn_norm.data()), d_draft_ * sizeof(float));
            f.read(reinterpret_cast<char *>(L.ffn_norm.data()), d_draft_ * sizeof(float));
            f.read(reinterpret_cast<char *>(head_norm_.data()), d_draft_ * sizeof(float));
        } else {
            for (int l = 0; l < n_layers_; ++l) {
                auto & L = layers_[l];
                L.attn_norm.resize(d_draft_);
                L.ffn_norm.resize(d_draft_);
                f.read(reinterpret_cast<char *>(L.attn_norm.data()), d_draft_ * sizeof(float));
                if (!L.wq.read_from(f, q_dim, d_draft_) ||
                    !L.wk.read_from(f, kv_dim, d_draft_) ||
                    !L.wv.read_from(f, kv_dim, d_draft_) ||
                    !L.wo.read_from(f, d_draft_, q_dim)) {
                    std::fprintf(stderr, "TinyDraft: truncated v2 attn layer %d\n", l);
                    return false;
                }
                f.read(reinterpret_cast<char *>(L.ffn_norm.data()), d_draft_ * sizeof(float));
                if (!L.w_gate.read_from(f, d_ffn_, d_draft_) ||
                    !L.w_up.read_from(f, d_ffn_, d_draft_) ||
                    !L.w_down.read_from(f, d_draft_, d_ffn_)) {
                    std::fprintf(stderr, "TinyDraft: truncated v2 ffn layer %d\n", l);
                    return false;
                }
            }
            f.read(reinterpret_cast<char *>(head_norm_.data()), d_draft_ * sizeof(float));
            if (!lm_head_.read_from(f, v_hot_, d_draft_)) {
                std::fprintf(stderr, "TinyDraft: truncated v2 lm_head\n");
                return false;
            }
        }
        if (!f) {
            std::fprintf(stderr, "TinyDraft: failed reading norms/weights\n");
            return false;
        }

        // Precompute RoPE table
        const int half = head_dim_ / 2;
        rope_cos_.resize(static_cast<size_t>(max_ctx_) * half);
        rope_sin_.resize(static_cast<size_t>(max_ctx_) * half);
        for (int j = 0; j < half; ++j) {
            const double freq = 1.0 / std::pow(1000000.0, 2.0 * j / static_cast<double>(head_dim_));
            for (int p = 0; p < max_ctx_; ++p) {
                const double ang = p * freq;
                rope_cos_[static_cast<size_t>(p) * half + j] = static_cast<float>(std::cos(ang));
                rope_sin_[static_cast<size_t>(p) * half + j] = static_cast<float>(std::sin(ang));
            }
        }

        for (auto & L : layers_) {
            L.k_cache.assign(static_cast<size_t>(max_ctx_) * kv_dim, 0.0f);
            L.v_cache.assign(static_cast<size_t>(max_ctx_) * kv_dim, 0.0f);
        }

        xq_buf_.resize(std::max({d_target_, 2 * d_draft_, d_ffn_}));
        f_buf_.resize(std::max({d_target_, 2 * d_draft_, d_ffn_}));
        q_buf_.resize(q_dim);
        k_buf_.resize(kv_dim);
        v_buf_.resize(kv_dim);
        attn_out_.resize(q_dim);
        scores_buf_.resize(max_ctx_);
        u_buf_.resize(d_draft_);
        gate_buf_.resize(d_ffn_);
        up_buf_.resize(d_ffn_);
        logits_buf_.resize(v_hot_);
        h_proj_buf_.resize(d_draft_);
        z_cur_.resize(d_draft_);
        z_tmp_.resize(d_draft_);
        pool_ = std::make_unique<DraftWorkerPool>(n_threads);
        loaded_ = true;
        return true;
    }

    bool is_loaded() const { return loaded_; }

    void reset_kv() { kv_len_ = 0; }
    int kv_len() const { return kv_len_; }
    void truncate_kv(int pos) { kv_len_ = std::max(0, std::min(pos, kv_len_)); }

    void begin_burst() { if (pool_) pool_->begin_burst(); }
    void end_burst() { if (pool_) pool_->end_burst(); }

    void project_target_h15(const float * h15, float * out_proj) {
        rms_norm_unit_copy(h15, d_target_, f_buf_.data());
        float xs = 1.0f;
        quantize_vec_i8(f_buf_.data(), d_target_, xq_buf_.data(), xs);
        pool_->matvec(proj_h_, xq_buf_.data(), xs, out_proj);
    }

    // Advance one KV position `pos` with explicit `h_or_z` [d_draft] and `tok_id`, returning `z_out` [d_draft]
    void forward_step(const float * h_or_z, int32_t tok_id, int pos, float * z_out) {
        if (pos >= max_ctx_) {
            pos = max_ctx_ - 1;
        }
        // 1. Token embedding lookup + up-project (`tok_emb_q` [v_full, d_tok] -> `e_tok` [d_draft])
        const int32_t safe_tok = (tok_id >= 0 && tok_id < v_full_) ? tok_id : 0;
        const int8_t * erow = tok_emb_q_.data() + static_cast<size_t>(safe_tok) * d_tok_;
        const float esc = tok_emb_sc_[static_cast<size_t>(safe_tok)];
        pool_->matvec(tok_up_, erow, esc, f_buf_.data() + d_draft_);

        // 2. RMSNorm_unit(h_or_z) into first half of f_buf_, concatenate e_tok in second half
        rms_norm_unit_copy(h_or_z, d_draft_, f_buf_.data());
        float xs = 1.0f;
        quantize_vec_i8(f_buf_.data(), 2 * d_draft_, xq_buf_.data(), xs);
        pool_->matvec(fuse_, xq_buf_.data(), xs, u_buf_.data());

        const int kv_dim = n_kv_ * head_dim_;
        const int len_k = pos + 1;
        const int gqa_rep = n_heads_ / n_kv_;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim_));
        if (pos + 1 > kv_len_) kv_len_ = pos + 1;

        for (int l = 0; l < n_layers_; ++l) {
            auto & L = layers_[l];
            // 3. Attn RMSNorm -> Q, K, V
            rms_norm_weighted(u_buf_.data(), L.attn_norm.data(), d_draft_, f_buf_.data());
            quantize_vec_i8(f_buf_.data(), d_draft_, xq_buf_.data(), xs);
            pool_->matvec(L.wq, xq_buf_.data(), xs, q_buf_.data());
            pool_->matvec(L.wk, xq_buf_.data(), xs, k_buf_.data());
            pool_->matvec(L.wv, xq_buf_.data(), xs, v_buf_.data());

            apply_rope_vec(q_buf_.data(), n_heads_, pos);
            apply_rope_vec(k_buf_.data(), n_kv_, pos);

            std::memcpy(L.k_cache.data() + static_cast<size_t>(pos) * kv_dim, k_buf_.data(), kv_dim * sizeof(float));
            std::memcpy(L.v_cache.data() + static_cast<size_t>(pos) * kv_dim, v_buf_.data(), kv_dim * sizeof(float));

            // 4. Causal GQA over [0 .. pos]
            for (int h = 0; h < n_heads_; ++h) {
                const int kvh = h / gqa_rep;
                const float * qh = q_buf_.data() + h * head_dim_;
                float max_s = -1e30f;
                for (int t = 0; t < len_k; ++t) {
                    const float * kh = L.k_cache.data() + static_cast<size_t>(t) * kv_dim + kvh * head_dim_;
                    float dot = 0.0f;
                    for (int j = 0; j < head_dim_; ++j) dot += qh[j] * kh[j];
                    const float sc = dot * inv_sqrt_d;
                    scores_buf_[t] = sc;
                    if (sc > max_s) max_s = sc;
                }
                float sum_e = 0.0f;
                for (int t = 0; t < len_k; ++t) {
                    const float e = std::exp(scores_buf_[t] - max_s);
                    scores_buf_[t] = e;
                    sum_e += e;
                }
                const float inv_sum = 1.0f / sum_e;
                float * ah = attn_out_.data() + h * head_dim_;
                std::memset(ah, 0, head_dim_ * sizeof(float));
                for (int t = 0; t < len_k; ++t) {
                    const float p = scores_buf_[t] * inv_sum;
                    const float * vh = L.v_cache.data() + static_cast<size_t>(t) * kv_dim + kvh * head_dim_;
                    for (int j = 0; j < head_dim_; ++j) ah[j] += p * vh[j];
                }
            }

            // 5. Out proj + residual
            quantize_vec_i8(attn_out_.data(), d_draft_, xq_buf_.data(), xs);
            pool_->matvec(L.wo, xq_buf_.data(), xs, f_buf_.data());
            for (int i = 0; i < d_draft_; ++i) u_buf_[i] += f_buf_[i];

            // 6. SwiGLU FFN + residual
            rms_norm_weighted(u_buf_.data(), L.ffn_norm.data(), d_draft_, f_buf_.data());
            quantize_vec_i8(f_buf_.data(), d_draft_, xq_buf_.data(), xs);
            pool_->matvec(L.w_gate, xq_buf_.data(), xs, gate_buf_.data());
            pool_->matvec(L.w_up, xq_buf_.data(), xs, up_buf_.data());
            for (int i = 0; i < d_ffn_; ++i) {
                const float g = gate_buf_[i];
                const float sig = 1.0f / (1.0f + std::exp(-g));
                f_buf_[i] = (g * sig) * up_buf_[i];
            }
            quantize_vec_i8(f_buf_.data(), d_ffn_, xq_buf_.data(), xs);
            float * out_ptr = (l + 1 == n_layers_) ? z_out : f_buf_.data();
            pool_->matvec(L.w_down, xq_buf_.data(), xs, out_ptr);
            if (l + 1 == n_layers_) {
                for (int i = 0; i < d_draft_; ++i) z_out[i] += u_buf_[i];
            } else {
                for (int i = 0; i < d_draft_; ++i) u_buf_[i] += f_buf_[i];
            }
        }
    }

    // Predict next full token ID and optional softmax max-probability from z [d_draft]
    int32_t sample_head(const float * z, float & out_prob, bool compute_prob) {
        rms_norm_weighted(z, head_norm_.data(), d_draft_, f_buf_.data());
        float xs = 1.0f;
        quantize_vec_i8(f_buf_.data(), d_draft_, xq_buf_.data(), xs);
        pool_->matvec(lm_head_, xq_buf_.data(), xs, logits_buf_.data());

        int best = 0;
        float max_l = logits_buf_[0];
        for (int i = 1; i < v_hot_; ++i) {
            if (logits_buf_[i] > max_l) {
                max_l = logits_buf_[i];
                best = i;
            }
        }
        if (compute_prob) {
            double sum_e = 1.0; // max_l term itself = exp(0) = 1.0
            for (int i = 0; i < v_hot_; ++i) {
                if (i == best) continue;
                const float diff = logits_buf_[i] - max_l;
                if (diff > -7.5f) {
                    sum_e += std::exp(static_cast<double>(diff));
                }
            }
            out_prob = static_cast<float>(1.0 / sum_e);
        } else {
            out_prob = 1.0f;
        }
        return hot_to_full_[best];
    }

    int d_target() const { return d_target_; }
    int d_draft() const { return d_draft_; }

private:
    static void rms_norm_unit_copy(const float * x, int n, float * out) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / n + 1e-5));
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv;
    }

    static void rms_norm_weighted(const float * x, const float * w, int n, float * out) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / n + 1e-5));
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
    }

    void apply_rope_vec(float * vec, int nh, int pos) const {
        const int half = head_dim_ / 2;
        const float * c = rope_cos_.data() + static_cast<size_t>(pos) * half;
        const float * s = rope_sin_.data() + static_cast<size_t>(pos) * half;
        for (int h = 0; h < nh; ++h) {
            float * vh = vec + h * head_dim_;
            for (int j = 0; j < half; ++j) {
                const float x0 = vh[j];
                const float x1 = vh[j + half];
                vh[j] = x0 * c[j] - x1 * s[j];
                vh[j + half] = x1 * c[j] + x0 * s[j];
            }
        }
    }

    struct DraftLayer {
        Int8Linear wq, wk, wv, wo, w_gate, w_up, w_down;
        std::vector<float> attn_norm, ffn_norm;
        std::vector<float> k_cache, v_cache;
    };

    bool loaded_ = false;
    int v_full_ = 0, v_hot_ = 0, d_target_ = 0, d_draft_ = 0, d_tok_ = 0;
    int n_heads_ = 0, n_kv_ = 0, head_dim_ = 0, d_ffn_ = 0, n_layers_ = 1, max_ctx_ = 0;
    int kv_len_ = 0;

    std::vector<int32_t> hot_to_full_;
    std::vector<int8_t> tok_emb_q_;
    std::vector<float> tok_emb_sc_;
    Int8Linear tok_up_, proj_h_, fuse_, lm_head_;
    std::vector<DraftLayer> layers_;
    std::vector<float> head_norm_;
    std::vector<float> rope_cos_, rope_sin_;

    std::vector<int8_t> xq_buf_;
    std::vector<float> f_buf_, u_buf_, q_buf_, k_buf_, v_buf_, attn_out_, scores_buf_, gate_buf_, up_buf_, logits_buf_, h_proj_buf_, z_cur_, z_tmp_;
    std::unique_ptr<DraftWorkerPool> pool_;
};

} // namespace lfm_tinydraft
