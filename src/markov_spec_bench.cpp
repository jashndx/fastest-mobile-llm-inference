// Path I-A: Zero-checkpoint O(1) Markov-2 speculative decoding benchmark for LFM2.5-1.2B
// Links directly against prebuilt libllama.so (b12728+) and sets cparams.n_rs_seq = K_max,
// fixing upstream llama-cli/server's n_rs_seq=0 clamp on n-gram/lookup drafters.

#include "ggml-backend.h"
#include "llama.h"
#include "tinydraft_1l.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count();
}

long read_peak_rss_kb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    long hwm = 0;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            hwm = std::atol(line.c_str() + 6);
            break;
        }
    }
    return hwm;
}

llama_token argmax_logits(const float * logits, int32_t n_vocab) {
    int32_t best_id = 0;
    float best_val = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_id = i;
        }
    }
    return static_cast<llama_token>(best_id);
}

// Clean pluggable drafter interface (shared between Path I-A and Path I-B neural drafters).
class IDrafter {
public:
    virtual ~IDrafter() = default;
    virtual const char * name() const = 0;
    virtual bool needs_target_h15() const { return false; }
    virtual void observe_sequence(const std::vector<llama_token> & tokens) = 0;
    virtual void observe_transition(const std::vector<llama_token> & history, size_t pos) = 0;
    virtual void on_prompt_end(const float * /* h15_all */, const std::vector<llama_token> & /* prompt_toks */, llama_token /* pending */) {}
    virtual void on_verify_commit(const float * /* h15_verify */, int /* accepted */, const std::vector<llama_token> & /* drafts */, llama_token /* next_pending */) {}
    virtual int draft(const std::vector<llama_token> & history, int max_draft, std::vector<llama_token> & out_draft) = 0;
};

inline int match_recent_suffix(
    const std::vector<llama_token> & history,
    int min_ngram,
    int max_ngram,
    int max_draft,
    std::vector<llama_token> & out_draft
) {
    out_draft.clear();
    const int n_hist = static_cast<int>(history.size());
    if (max_draft <= 0 || n_hist < min_ngram) {
        return 0;
    }
    const int max_k = std::min(max_ngram, n_hist - 1);
    for (int k = max_k; k >= min_ngram; --k) {
        for (int pos = n_hist - k - 1; pos >= 0; --pos) {
            bool match = true;
            for (int j = 0; j < k; ++j) {
                if (history[pos + j] != history[n_hist - k + j]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                const int copy_n = std::min(max_draft, n_hist - (pos + k));
                if (copy_n > 0) {
                    for (int c = 0; c < copy_n; ++c) {
                        out_draft.push_back(history[pos + k + c]);
                    }
                    return static_cast<int>(out_draft.size());
                }
            }
        }
    }
    return 0;
}

// Training-free drafter: Longest Recent Suffix Match + L3-resident Session N-gram Cache (512 KB).
class MarkovSuffixSessionDrafter final : public IDrafter {
public:
    MarkovSuffixSessionDrafter(int min_ngram, int max_ngram, bool use_session_cache, bool tile_pad = false)
        : min_ngram_(min_ngram),
          max_ngram_(max_ngram),
          use_session_cache_(use_session_cache),
          tile_pad_(tile_pad),
          table_(kTableSize) {}

    const char * name() const override {
        return use_session_cache_ ? "suffix_plus_session_ngram" : "suffix_only";
    }

    void observe_sequence(const std::vector<llama_token> & tokens) override {
        if (!use_session_cache_) {
            return;
        }
        for (size_t i = 1; i < tokens.size(); ++i) {
            observe_transition(tokens, i);
        }
    }

    void observe_transition(const std::vector<llama_token> & history, size_t pos) override {
        if (!use_session_cache_ || pos == 0 || pos >= history.size()) {
            return;
        }
        const llama_token next_tok = history[pos];
        if (pos >= 3) {
            insert_entry(hash3(history[pos - 3], history[pos - 2], history[pos - 1]), next_tok);
        }
        if (pos >= 2) {
            insert_entry(hash2(history[pos - 2], history[pos - 1]), next_tok);
        }
    }

    int draft(const std::vector<llama_token> & history, int max_draft, std::vector<llama_token> & out_draft) override {
        out_draft.clear();
        if (max_draft <= 0 || static_cast<int>(history.size()) < min_ngram_) {
            return 0;
        }

        // Tier 1: Longest recent suffix match in current prompt + output history
        const int suffix_n = match_recent_suffix(history, min_ngram_, max_ngram_, max_draft, out_draft);
        if (suffix_n > 0) {
            if (tile_pad_ && max_draft >= 3) {
                while (static_cast<int>(out_draft.size()) < 3) out_draft.push_back(0);
            }
            return static_cast<int>(out_draft.size());
        }

        // Tier 2: Rolling L3-resident Session N-gram Cache (3-gram then 2-gram fallback)
        if (!use_session_cache_) {
            return 0;
        }
        std::vector<llama_token> ctx = history;
        for (int step = 0; step < max_draft; ++step) {
            llama_token pred = LLAMA_TOKEN_NULL;
            const size_t n = ctx.size();
            if (n >= 3) {
                pred = lookup_entry(hash3(ctx[n - 3], ctx[n - 2], ctx[n - 1]));
            }
            if (pred == LLAMA_TOKEN_NULL && n >= 2) {
                pred = lookup_entry(hash2(ctx[n - 2], ctx[n - 1]));
            }
            if (pred == LLAMA_TOKEN_NULL) {
                break;
            }
            out_draft.push_back(pred);
            ctx.push_back(pred);
        }
        if (tile_pad_ && !out_draft.empty() && max_draft >= 3) {
            while (static_cast<int>(out_draft.size()) < 3) out_draft.push_back(0);
        }
        return static_cast<int>(out_draft.size());
    }

private:
    struct Entry {
        uint64_t key = 0;
        llama_token val = LLAMA_TOKEN_NULL;
        uint32_t stamp = 0;
    };

    static constexpr size_t kTableSize = 32768; // 32768 * 16B = 512 KB (fits inside 1 MB L3)
    int min_ngram_;
    int max_ngram_;
    bool use_session_cache_;
    bool tile_pad_ = false;
    std::vector<Entry> table_;
    uint32_t tick_ = 1;

    static uint64_t mix64(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return x | 1ULL;
    }

    static uint64_t hash2(llama_token a, llama_token b) {
        return mix64((static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) ^ static_cast<uint32_t>(b) ^ 0x9e3779b97f4a7c15ULL);
    }

    static uint64_t hash3(llama_token a, llama_token b, llama_token c) {
        uint64_t h = hash2(a, b);
        h ^= mix64(static_cast<uint32_t>(c) + 0xbf58476d1ce4e5b9ULL);
        return h | 1ULL;
    }

    void insert_entry(uint64_t key, llama_token val) {
        const size_t idx = static_cast<size_t>(key) & (kTableSize - 1);
        table_[idx] = Entry{key, val, tick_++};
    }

    llama_token lookup_entry(uint64_t key) const {
        const size_t idx = static_cast<size_t>(key) & (kTableSize - 1);
        if (table_[idx].key == key && table_[idx].val != LLAMA_TOKEN_NULL) {
            return table_[idx].val;
        }
        return LLAMA_TOKEN_NULL;
    }
};

// Path I-B drafter: High-precision Verbatim Suffix Match + 1-Layer Bottleneck EAGLE (TinyDraft1L)
class TinyDraftHybridDrafter final : public IDrafter {
public:
    TinyDraftHybridDrafter(const llama_vocab * vocab, int suffix_min_match, float p_thresh, bool tile_pad = false)
        : vocab_(vocab), suffix_min_match_(suffix_min_match), p_thresh_(p_thresh), tile_pad_(tile_pad) {}

    bool load(const std::string & path, int max_ctx, int n_threads) {
        if (!model_.load(path, max_ctx, n_threads)) {
            return false;
        }
        h_proj_tmp_.resize(model_.d_draft());
        z_anchor_.resize(model_.d_draft());
        z_tmp_.resize(model_.d_draft());
        return true;
    }

    const char * name() const override {
        return suffix_min_match_ > 0 ? "tinydraft_1l_hybrid" : "tinydraft_1l_pure";
    }

    bool needs_target_h15() const override { return true; }
    void observe_sequence(const std::vector<llama_token> & history) override {
        for (size_t pos = 3; pos < history.size(); ++pos) {
            observe_transition(history, pos);
        }
    }
    void observe_transition(const std::vector<llama_token> & history, size_t pos) override {
        if (pos >= 3) {
            const uint64_t k3 = hash3(history[pos - 3], history[pos - 2], history[pos - 1]);
            const size_t idx = static_cast<size_t>(k3) & (kSessSize - 1);
            sess_table_[idx] = SessEntry{k3, history[pos]};
        }
    }

    void on_prompt_end(const float * h15_all, const std::vector<llama_token> & prompt_toks, llama_token pending) override {
        model_.reset_kv();
        queue_.clear();
        synced_kv_pos_ = 0;
        const int n_p = static_cast<int>(prompt_toks.size());
        const int dt = model_.d_target();
        const int start_t = std::max(0, n_p - 17);

        model_.begin_burst();
        for (int t = start_t; t + 1 < n_p; ++t) {
            model_.project_target_h15(h15_all + static_cast<size_t>(t) * dt, h_proj_tmp_.data());
            model_.forward_step(h_proj_tmp_.data(), prompt_toks[t + 1], synced_kv_pos_, z_tmp_.data());
            synced_kv_pos_ += 1;
        }
        model_.end_burst();

        if (n_p > 0) {
            queue_pair(h15_all + static_cast<size_t>(n_p - 1) * dt, pending);
        }
    }

    void on_verify_commit(const float * h15_verify, int accepted, const std::vector<llama_token> & drafts, llama_token next_pending) override {
        const int dt = model_.d_target();
        for (int j = 0; j < accepted; ++j) {
            queue_pair(h15_verify + static_cast<size_t>(j) * dt, drafts[j]);
        }
        queue_pair(h15_verify + static_cast<size_t>(accepted) * dt, next_pending);
    }

    int draft(const std::vector<llama_token> & history, int max_draft, std::vector<llama_token> & out_draft) override {
        out_draft.clear();
        if (max_draft <= 0) {
            return 0;
        }

        // High-confidence verbatim suffix copy (handles arbitrary OOV identifiers at 0 neural cost)
        if (suffix_min_match_ > 0) {
            const int s_n = match_recent_suffix(history, suffix_min_match_, 16, max_draft, out_draft);
            if (s_n > 0) {
                if (tile_pad_ && max_draft >= 3) {
                    while (static_cast<int>(out_draft.size()) < 3) out_draft.push_back(0);
                }
                return static_cast<int>(out_draft.size());
            }
            // Tier 2: Cross-turn session 3-gram cache (helps Turn-2 JSON/code without neural cost)
            if (history.size() >= 3) {
                std::vector<llama_token> ctx = history;
                for (int s = 0; s < max_draft; ++s) {
                    const size_t n = ctx.size();
                    const uint64_t k3 = hash3(ctx[n - 3], ctx[n - 2], ctx[n - 1]);
                    const size_t idx = static_cast<size_t>(k3) & (kSessSize - 1);
                    if (sess_table_[idx].key != k3 || sess_table_[idx].val == LLAMA_TOKEN_NULL) break;
                    const llama_token pred = sess_table_[idx].val;
                    out_draft.push_back(pred);
                    ctx.push_back(pred);
                    if (llama_vocab_is_eog(vocab_, pred)) break;
                }
                if (static_cast<int>(out_draft.size()) >= 2) {
                    if (tile_pad_ && max_draft >= 3) {
                        while (static_cast<int>(out_draft.size()) < 3) out_draft.push_back(0);
                    }
                    return static_cast<int>(out_draft.size());
                }
                out_draft.clear();
            }
        }

        model_.begin_burst();
        flush_queue();
        int pos = synced_kv_pos_;
        const bool check_prob = (p_thresh_ > 0.0f);
        if (tile_pad_ && check_prob && max_draft >= 3) {
            // Hardware-aligned 4-token verify tile (k=3 -> p=4, avoiding p=2/p=3/p=5 NEON step penalties)
            std::vector<llama_token> cand;
            std::vector<float> probs;
            cand.reserve(3);
            probs.reserve(3);
            llama_token prev_tok = LLAMA_TOKEN_NULL;
            for (int s = 0; s < 3; ++s) {
                if (s > 0) {
                    model_.forward_step(z_anchor_.data(), prev_tok, pos++, z_tmp_.data());
                    z_anchor_.swap(z_tmp_);
                }
                float prob = 1.0f;
                const llama_token pred = static_cast<llama_token>(model_.sample_head(z_anchor_.data(), prob, true));
                cand.push_back(pred);
                probs.push_back(prob);
                prev_tok = pred;
                if (s == 0 && 3.0f * probs[0] < p_thresh_) break;
                if (s == 1 && probs[0] * (1.0f + 2.0f * probs[1]) < p_thresh_) break;
                if (llama_vocab_is_eog(vocab_, pred)) break;
            }
            float e_acc = 0.0f;
            float p_prefix = 1.0f;
            for (float pr : probs) {
                p_prefix *= pr;
                e_acc += p_prefix;
            }
            if (e_acc >= p_thresh_ && !cand.empty()) {
                out_draft = std::move(cand);
                while (static_cast<int>(out_draft.size()) < 3) out_draft.push_back(0);
            }
        } else {
            float cum_prob = 1.0f;
            llama_token prev_tok = LLAMA_TOKEN_NULL;
            for (int s = 0; s < max_draft; ++s) {
                if (s > 0) {
                    model_.forward_step(z_anchor_.data(), prev_tok, pos++, z_tmp_.data());
                    z_anchor_.swap(z_tmp_);
                }
                float prob = 1.0f;
                const llama_token pred = static_cast<llama_token>(model_.sample_head(z_anchor_.data(), prob, check_prob));
                cum_prob *= prob;
                if (check_prob && ((s == 0 && prob < p_thresh_) || cum_prob < p_thresh_ * 0.70f)) {
                    break;
                }
                out_draft.push_back(pred);
                prev_tok = pred;
                if (llama_vocab_is_eog(vocab_, pred)) {
                    break;
                }
            }
        }
        model_.end_burst();
        model_.truncate_kv(synced_kv_pos_);
        return static_cast<int>(out_draft.size());
    }

private:
    struct PendingPair {
        std::vector<float> h15;
        llama_token tok = LLAMA_TOKEN_NULL;
    };
    struct SessEntry {
        uint64_t key = 0;
        llama_token val = LLAMA_TOKEN_NULL;
    };
    static constexpr size_t kSessSize = 32768; // 512 KB rolling cross-turn 3-gram cache
    std::vector<SessEntry> sess_table_ = std::vector<SessEntry>(kSessSize);

    static uint64_t hash3(llama_token a, llama_token b, llama_token c) {
        uint64_t x = (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) ^ static_cast<uint32_t>(b) ^ 0x9e3779b97f4a7c15ULL;
        x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
        x ^= static_cast<uint32_t>(c) + 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
        return x | 1ULL;
    }

    void queue_pair(const float * h15_row, llama_token tok) {
        PendingPair pp;
        pp.h15.assign(h15_row, h15_row + model_.d_target());
        pp.tok = tok;
        queue_.push_back(std::move(pp));
    }

    void flush_queue() {
        for (const auto & item : queue_) {
            model_.project_target_h15(item.h15.data(), h_proj_tmp_.data());
            model_.forward_step(h_proj_tmp_.data(), item.tok, synced_kv_pos_++, z_anchor_.data());
        }
        queue_.clear();
    }

    const llama_vocab * vocab_ = nullptr;
    lfm_tinydraft::TinyDraft1LModel model_;
    int suffix_min_match_ = 3;
    float p_thresh_ = 0.0f;
    bool tile_pad_ = false;
    int synced_kv_pos_ = 0;
    std::vector<PendingPair> queue_;
    std::vector<float> h_proj_tmp_, z_anchor_, z_tmp_;
};

struct RunConfig {
    std::string model_path;
    std::string lib_dir = "/data/local/tmp/llm_bench";
    std::string drafter_model_path;
    std::vector<std::string> prompts;
    int threads = 8;
    int draft_threads = 2;
    int suffix_min = 3;
    float draft_thresh = 0.0f;
    int n_ctx = 2048;
    int n_predict = 96;
    int k_max = 4;
    bool use_session_cache = true;
    llama_load_mode load_mode = LLAMA_LOAD_MODE_MMAP;
    bool raw_prompt = false;
    bool tile_pad = false;
};

struct PromptStats {
    int prompt_tokens = 0;
    int gen_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double draft_ms = 0.0;
    int verify_calls = 0;
    int draft_proposed = 0;
    int draft_accepted = 0;
    int rollbacks = 0;
    int rollback_failures = 0;
    std::vector<llama_token> generated_ids;
    std::string text;
};

std::string format_lfm2_chat(const std::string & user_msg) {
    return "<|im_start|>user\n" + user_msg + "<|im_end|>\n<|im_start|>assistant\n";
}

void set_batch_token(llama_batch & batch, int32_t idx, llama_token tok, llama_pos pos, bool need_logits) {
    batch.token[idx] = tok;
    batch.pos[idx] = pos;
    batch.n_seq_id[idx] = 1;
    batch.seq_id[idx][0] = 0;
    batch.logits[idx] = need_logits ? 1 : 0;
}

PromptStats run_prompt(
    llama_context * ctx,
    const llama_vocab * vocab,
    IDrafter & drafter,
    const std::string & user_prompt,
    const RunConfig & cfg
) {
    PromptStats st;
    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_seq_rm(mem, 0, 0, -1);

    const std::string formatted = cfg.raw_prompt ? user_prompt : format_lfm2_chat(user_prompt);
    std::vector<llama_token> prompt_toks(formatted.size() + 16);
    const int n_p = llama_tokenize(
        vocab,
        formatted.c_str(),
        static_cast<int32_t>(formatted.size()),
        prompt_toks.data(),
        static_cast<int32_t>(prompt_toks.size()),
        true,   // add_special (<|startoftext|>)
        true    // parse_special (<|im_start|>, <|im_end|>)
    );
    if (n_p <= 0) {
        std::fprintf(stderr, "llama_tokenize failed: %d\n", n_p);
        return st;
    }
    prompt_toks.resize(n_p);
    st.prompt_tokens = n_p;

    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    // 1. Prefill prompt (compute logits ONLY for the final prompt token)
    const int64_t t_prefill_0 = now_us();
    {
        llama_batch pbatch = llama_batch_init(n_p, 0, 1);
        pbatch.n_tokens = n_p;
        for (int i = 0; i < n_p; ++i) {
            set_batch_token(pbatch, i, prompt_toks[i], i, i == n_p - 1);
        }
        const int rc = llama_decode(ctx, pbatch);
        llama_batch_free(pbatch);
        if (rc != 0) {
            std::fprintf(stderr, "prefill llama_decode failed: %d\n", rc);
            return st;
        }
    }
    const int64_t t_prefill_1 = now_us();
    st.prefill_ms = (t_prefill_1 - t_prefill_0) / 1000.0;

    std::vector<llama_token> history = prompt_toks;
    drafter.observe_sequence(history);

    llama_token pending = argmax_logits(llama_get_logits_ith(ctx, n_p - 1), n_vocab);
    if (llama_vocab_is_eog(vocab, pending) || cfg.n_predict <= 0) {
        return st;
    }

    st.generated_ids.push_back(pending);
    history.push_back(pending);
    drafter.observe_transition(history, history.size() - 1);

    llama_pos cur_pos = n_p; // pending sits at cur_pos, not yet decoded
    llama_batch vbatch = llama_batch_init(1 + std::max(cfg.k_max, 0), 0, 1);
    std::vector<llama_token> drafts;
    drafts.reserve(std::max(cfg.k_max, 0));

    const int64_t t_dec_0 = now_us();
    if (drafter.needs_target_h15()) {
        const float * h15_pre = llama_get_embeddings_layer_inp(ctx, 15);
        const int64_t td0 = now_us();
        drafter.on_prompt_end(h15_pre, prompt_toks, pending);
        st.draft_ms += (now_us() - td0) / 1000.0;
    }
    while (static_cast<int>(st.generated_ids.size()) < cfg.n_predict) {
        int k = 0;
        if (cfg.k_max > 0) {
            const int rem = cfg.n_predict - static_cast<int>(st.generated_ids.size());
            const int cap = std::min(cfg.k_max, rem);
            const int64_t td0 = now_us();
            k = drafter.draft(history, cap, drafts);
            st.draft_ms += (now_us() - td0) / 1000.0;
        }

        vbatch.n_tokens = 1 + k;
        set_batch_token(vbatch, 0, pending, cur_pos, true);
        for (int i = 0; i < k; ++i) {
            set_batch_token(vbatch, 1 + i, drafts[i], cur_pos + 1 + i, true);
        }

        const int rc = llama_decode(ctx, vbatch);
        if (rc != 0) {
            std::fprintf(stderr, "verify llama_decode failed: %d (cur_pos=%d, k=%d)\n", rc, cur_pos, k);
            break;
        }
        st.verify_calls += 1;
        st.draft_proposed += k;

        int accepted = 0;
        bool hit_eog = false;
        llama_token next_pending = LLAMA_TOKEN_NULL;

        for (int i = 0; i <= k; ++i) {
            const llama_token target_tok = argmax_logits(llama_get_logits_ith(ctx, i), n_vocab);
            if (i < k && target_tok == drafts[i]) {
                if (llama_vocab_is_eog(vocab, target_tok)) {
                    hit_eog = true;
                    // Rollback any trailing unused drafts beyond accepted positions
                    if (accepted < k) {
                        const bool ok = llama_memory_seq_rm(mem, 0, cur_pos + 1 + accepted, -1);
                        st.rollbacks += 1;
                        if (!ok) st.rollback_failures += 1;
                    }
                    break;
                }
                accepted += 1;
                st.draft_accepted += 1;
                st.generated_ids.push_back(target_tok);
                history.push_back(target_tok);
                drafter.observe_transition(history, history.size() - 1);
                if (static_cast<int>(st.generated_ids.size()) >= cfg.n_predict) {
                    hit_eog = true;
                    // Rollback any trailing unused drafts beyond position cur_pos + 1 + accepted
                    if (accepted < k) {
                        const bool ok = llama_memory_seq_rm(mem, 0, cur_pos + 1 + accepted, -1);
                        st.rollbacks += 1;
                        if (!ok) st.rollback_failures += 1;
                    }
                    break;
                }
            } else {
                // Mismatch at draft index i (or bonus token after all k drafts matched)
                if (i < k) {
                    // O(1) Markov-2 + KV partial suffix rollback: keep [0 .. cur_pos + accepted]
                    const bool ok = llama_memory_seq_rm(mem, 0, cur_pos + 1 + accepted, -1);
                    st.rollbacks += 1;
                    if (!ok) {
                        st.rollback_failures += 1;
                    }
                }
                next_pending = target_tok;
                break;
            }
        }

        if (hit_eog) {
            break;
        }

        cur_pos += 1 + accepted;
        pending = next_pending;

        if (llama_vocab_is_eog(vocab, pending)) {
            break;
        }
        if (drafter.needs_target_h15()) {
            const float * h15_ver = llama_get_embeddings_layer_inp(ctx, 15);
            const int64_t td0 = now_us();
            drafter.on_verify_commit(h15_ver, accepted, drafts, pending);
            st.draft_ms += (now_us() - td0) / 1000.0;
        }
        st.generated_ids.push_back(pending);
        history.push_back(pending);
        drafter.observe_transition(history, history.size() - 1);
    }
    st.decode_ms = (now_us() - t_dec_0) / 1000.0;
    st.gen_tokens = static_cast<int>(st.generated_ids.size());

    llama_batch_free(vbatch);

    // Detokenize generated output
    for (llama_token tid : st.generated_ids) {
        if (llama_vocab_is_eog(vocab, tid)) break;
        char buf[256];
        const int n = llama_token_to_piece(vocab, tid, buf, sizeof(buf), 0, false);
        if (n > 0) {
            st.text.append(buf, static_cast<size_t>(n));
        }
    }
    return st;
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
        } else {
            out += static_cast<char>(c);
        }
    }
    return out;
}

} // namespace

int main(int argc, char ** argv) {
    RunConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const char * flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "-m" || arg == "--model") cfg.model_path = need("-m");
        else if (arg == "--lib-dir") cfg.lib_dir = need("--lib-dir");
        else if (arg == "-p" || arg == "--prompt") cfg.prompts.push_back(need("-p"));
        else if (arg == "--prompt-file") {
            std::ifstream pf(need("--prompt-file"));
            std::ostringstream ss;
            ss << pf.rdbuf();
            cfg.prompts.push_back(ss.str());
        } else if (arg == "-t" || arg == "--threads") cfg.threads = std::atoi(need("-t").c_str());
        else if (arg == "-c" || arg == "--ctx") cfg.n_ctx = std::atoi(need("-c").c_str());
        else if (arg == "-n" || arg == "--n-predict") cfg.n_predict = std::atoi(need("-n").c_str());
        else if (arg == "-k" || arg == "--k-max") cfg.k_max = std::atoi(need("-k").c_str());
        else if (arg == "--drafter-model") cfg.drafter_model_path = need("--drafter-model");
        else if (arg == "--draft-threads") cfg.draft_threads = std::atoi(need("--draft-threads").c_str());
        else if (arg == "--draft-thresh") cfg.draft_thresh = static_cast<float>(std::atof(need("--draft-thresh").c_str()));
        else if (arg == "--suffix-min") cfg.suffix_min = std::atoi(need("--suffix-min").c_str());
        else if (arg == "--no-session-cache") cfg.use_session_cache = false;
        else if (arg == "--raw-prompt") cfg.raw_prompt = true;
        else if (arg == "--tile-pad") cfg.tile_pad = true;
        else if (arg == "--lm-none") cfg.load_mode = LLAMA_LOAD_MODE_NONE;
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", arg.c_str());
            return 2;
        }
    }

    if (cfg.model_path.empty() || cfg.prompts.empty()) {
        std::fprintf(stderr, "Usage: markov_spec_bench -m model.gguf [-p prompt ...] [-k 0|4|6] [-t 8] [-n 96]\n");
        return 2;
    }

    // Silence verbose ggml/llama logs so stdout stays pure JSON
    llama_log_set([](enum ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) {
            std::fprintf(stderr, "%s", text);
        }
    }, nullptr);

    ggml_backend_load_all_from_path(cfg.lib_dir.c_str());
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.load_mode = cfg.load_mode;
    mparams.use_extra_bufts = true;

    const int64_t t_load_0 = now_us();
    llama_model * model = llama_model_load_from_file(cfg.model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "Failed to load model: %s\n", cfg.model_path.c_str());
        return 1;
    }
    const double load_ms = (now_us() - t_load_0) / 1000.0;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(cfg.n_ctx);
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    cparams.n_seq_max = 1;
    cparams.n_rs_seq = static_cast<uint32_t>(std::max(0, cfg.k_max));
    cparams.n_threads = cfg.threads;
    cparams.n_threads_batch = cfg.threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.no_perf = true;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "Failed to create llama_context (n_rs_seq=%u)\n", cparams.n_rs_seq);
        llama_model_free(model);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::unique_ptr<IDrafter> drafter;
    if (!cfg.drafter_model_path.empty()) {
        llama_set_embeddings_layer_inp(ctx, 15, true);
        auto td = std::make_unique<TinyDraftHybridDrafter>(vocab, cfg.suffix_min, cfg.draft_thresh, cfg.tile_pad);
        if (!td->load(cfg.drafter_model_path, cfg.n_ctx, cfg.draft_threads)) {
            std::fprintf(stderr, "Failed to load drafter model: %s\n", cfg.drafter_model_path.c_str());
            llama_free(ctx);
            llama_model_free(model);
            return 1;
        }
        drafter = std::move(td);
    } else {
        drafter = std::make_unique<MarkovSuffixSessionDrafter>(2, 16, cfg.use_session_cache, cfg.tile_pad);
    }

    std::vector<PromptStats> all_stats;
    for (const auto & p : cfg.prompts) {
        all_stats.push_back(run_prompt(ctx, vocab, *drafter, p, cfg));
    }

    const long peak_rss_kb = read_peak_rss_kb();
    const uint32_t actual_rs_seq = llama_n_rs_seq(ctx);

    std::printf("{\n");
    std::printf("  \"model\": \"%s\",\n", json_escape(cfg.model_path).c_str());
    std::printf("  \"drafter\": \"%s\",\n", drafter->name());
    std::printf("  \"k_max\": %d,\n", cfg.k_max);
    std::printf("  \"threads\": %d,\n", cfg.threads);
    std::printf("  \"actual_n_rs_seq\": %u,\n", actual_rs_seq);
    std::printf("  \"load_ms\": %.2f,\n", load_ms);
    std::printf("  \"peak_rss_kb\": %ld,\n", peak_rss_kb);
    std::printf("  \"prompts\": [\n");
    for (size_t idx = 0; idx < all_stats.size(); ++idx) {
        const auto & s = all_stats[idx];
        const double pre_ts = s.prefill_ms > 0.0 ? (1000.0 * s.prompt_tokens / s.prefill_ms) : 0.0;
        const double dec_ts = s.decode_ms > 0.0 ? (1000.0 * s.gen_tokens / s.decode_ms) : 0.0;
        const double tau = s.verify_calls > 0 ? (static_cast<double>(s.gen_tokens) / s.verify_calls) : 0.0;
        std::printf("    {\n");
        std::printf("      \"index\": %zu,\n", idx);
        std::printf("      \"prompt_tokens\": %d,\n", s.prompt_tokens);
        std::printf("      \"gen_tokens\": %d,\n", s.gen_tokens);
        std::printf("      \"prefill_ms\": %.2f,\n", s.prefill_ms);
        std::printf("      \"prefill_ts\": %.2f,\n", pre_ts);
        std::printf("      \"decode_ms\": %.2f,\n", s.decode_ms);
        std::printf("      \"decode_ts\": %.2f,\n", dec_ts);
        std::printf("      \"draft_ms\": %.3f,\n", s.draft_ms);
        std::printf("      \"verify_calls\": %d,\n", s.verify_calls);
        std::printf("      \"draft_proposed\": %d,\n", s.draft_proposed);
        std::printf("      \"draft_accepted\": %d,\n", s.draft_accepted);
        std::printf("      \"mean_tau\": %.3f,\n", tau);
        std::printf("      \"rollbacks\": %d,\n", s.rollbacks);
        std::printf("      \"rollback_failures\": %d,\n", s.rollback_failures);
        std::printf("      \"token_ids\": [");
        for (size_t j = 0; j < s.generated_ids.size(); ++j) {
            std::printf("%s%d", j ? "," : "", s.generated_ids[j]);
        }
        std::printf("],\n");
        std::printf("      \"text\": \"%s\"\n", json_escape(s.text).c_str());
        std::printf("    }%s\n", (idx + 1 < all_stats.size()) ? "," : "");
    }
    std::printf("  ]\n");
    std::printf("}\n");

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
