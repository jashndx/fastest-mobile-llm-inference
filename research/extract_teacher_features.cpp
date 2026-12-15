#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

uint16_t f32_to_f16(float val) {
    uint32_t x = 0;
    std::memcpy(&x, &val, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    uint32_t half = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    if ((mant & 0x1FFFu) > 0x1000u || ((mant & 0x1FFFu) == 0x1000u && (half & 1u))) {
        half += 1u;
    }
    return static_cast<uint16_t>(half);
}

struct SeqItem {
    uint32_t prompt_len = 0;
    std::vector<int32_t> tokens;
};

bool load_seq_bin(const std::string & path, std::vector<SeqItem> & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "Failed to open %s\n", path.c_str());
        return false;
    }
    uint32_t n = 0;
    f.read(reinterpret_cast<char *>(&n), sizeof(n));
    out.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t len = 0;
        uint32_t plen = 0;
        f.read(reinterpret_cast<char *>(&len), sizeof(len));
        f.read(reinterpret_cast<char *>(&plen), sizeof(plen));
        out[i].prompt_len = plen;
        out[i].tokens.resize(len);
        f.read(reinterpret_cast<char *>(out[i].tokens.data()), static_cast<std::streamsize>(len * sizeof(int32_t)));
    }
    return static_cast<bool>(f);
}

void set_batch_row(llama_batch & b, int32_t idx, llama_token tok, llama_pos pos, bool need_logits) {
    b.token[idx] = tok;
    b.pos[idx] = pos;
    b.n_seq_id[idx] = 1;
    b.seq_id[idx][0] = 0;
    b.logits[idx] = need_logits ? 1 : 0;
}

void generate_onpolicy_rollouts(
    llama_context * ctx,
    const llama_vocab * vocab,
    const std::vector<SeqItem> & prompts,
    int max_new_tokens,
    std::vector<SeqItem> & out_seqs
) {
    llama_memory_t mem = llama_get_memory(ctx);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    llama_batch pbatch = llama_batch_init(512, 0, 1);
    llama_batch dbatch = llama_batch_init(1, 0, 1);

    const auto t0 = std::chrono::steady_clock::now();
    size_t gen_total = 0;

    for (size_t idx = 0; idx < prompts.size(); ++idx) {
        llama_memory_seq_rm(mem, 0, 0, -1);
        const auto & pr = prompts[idx].tokens;
        const int32_t n_p = static_cast<int32_t>(pr.size());
        pbatch.n_tokens = n_p;
        for (int32_t i = 0; i < n_p; ++i) {
            set_batch_row(pbatch, i, pr[i], i, i == n_p - 1);
        }
        if (llama_decode(ctx, pbatch) != 0) {
            std::fprintf(stderr, "onpolicy prefill failed at %zu\n", idx);
            continue;
        }
        SeqItem item;
        item.prompt_len = static_cast<uint32_t>(n_p);
        item.tokens = pr;

        const float * lg = llama_get_logits_ith(ctx, n_p - 1);
        int32_t next_tok = static_cast<int32_t>(std::max_element(lg, lg + n_vocab) - lg);
        int32_t cur_pos = n_p;
        for (int s = 0; s < max_new_tokens; ++s) {
            if (llama_vocab_is_eog(vocab, next_tok)) {
                item.tokens.push_back(next_tok);
                gen_total++;
                break;
            }
            item.tokens.push_back(next_tok);
            gen_total++;
            if (static_cast<int>(item.tokens.size()) >= 256) {
                break;
            }
            dbatch.n_tokens = 1;
            set_batch_row(dbatch, 0, next_tok, cur_pos++, true);
            if (llama_decode(ctx, dbatch) != 0) {
                break;
            }
            const float * dlg = llama_get_logits_ith(ctx, 0);
            next_tok = static_cast<int32_t>(std::max_element(dlg, dlg + n_vocab) - dlg);
        }
        if (static_cast<int>(item.tokens.size()) - n_p >= 8) {
            out_seqs.push_back(std::move(item));
        }
        if ((idx + 1) % 20 == 0 || idx + 1 == prompts.size()) {
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[onpolicy] %zu/%zu prompts, %zu gen toks (%.1f tok/s)\n",
                         idx + 1, prompts.size(), gen_total, sec > 0 ? gen_total / sec : 0.0);
        }
    }
    llama_batch_free(pbatch);
    llama_batch_free(dbatch);
}

bool extract_features(
    llama_context * ctx,
    const llama_vocab * vocab,
    const std::vector<SeqItem> & seqs,
    const std::string & out_path
) {
    llama_memory_t mem = llama_get_memory(ctx);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t n_embd = 2048;
    constexpr int K_TOP = 8;

    std::ofstream out(out_path, std::ios::binary);
    if (!out) {
        std::fprintf(stderr, "Cannot open output %s\n", out_path.c_str());
        return false;
    }
    const uint32_t n_seqs = static_cast<uint32_t>(seqs.size());
    out.write(reinterpret_cast<const char *>(&n_seqs), sizeof(n_seqs));

    llama_batch batch = llama_batch_init(512, 0, 1);
    std::vector<uint16_t> h15_f16;
    std::vector<int32_t> argmax_ids;
    std::vector<int32_t> topk_ids;
    std::vector<uint16_t> topk_probs_f16;

    const auto t0 = std::chrono::steady_clock::now();
    size_t tot_tokens = 0;

    for (size_t sidx = 0; sidx < seqs.size(); ++sidx) {
        const auto & s = seqs[sidx];
        const int32_t len = static_cast<int32_t>(s.tokens.size());
        const int32_t p_len = static_cast<int32_t>(s.prompt_len);
        const int32_t start_pred = std::max<int32_t>(0, p_len - 1);

        llama_memory_seq_rm(mem, 0, 0, -1);
        batch.n_tokens = len;
        for (int32_t i = 0; i < len; ++i) {
            set_batch_row(batch, i, s.tokens[i], i, i >= start_pred);
        }
        if (llama_decode(ctx, batch) != 0) {
            std::fprintf(stderr, "extract llama_decode failed at seq %zu\n", sidx);
            return false;
        }

        const float * h15 = llama_get_embeddings_layer_inp(ctx, 15);
        if (!h15) {
            std::fprintf(stderr, "h15 null at seq %zu\n", sidx);
            return false;
        }

        h15_f16.resize(static_cast<size_t>(len) * n_embd);
        for (size_t j = 0; j < h15_f16.size(); ++j) {
            h15_f16[j] = f32_to_f16(h15[j]);
        }

        argmax_ids.assign(len, -1);
        topk_ids.assign(static_cast<size_t>(len) * K_TOP, -1);
        topk_probs_f16.assign(static_cast<size_t>(len) * K_TOP, 0);

        for (int32_t i = start_pred; i < len; ++i) {
            const float * lg = llama_get_logits_ith(ctx, i);
            float max_l = lg[0];
            int32_t best = 0;
            for (int32_t v = 1; v < n_vocab; ++v) {
                if (lg[v] > max_l) {
                    max_l = lg[v];
                    best = v;
                }
            }
            argmax_ids[i] = best;

            // Compute exact full-vocab log-sum-exp partition function
            double sum_exp = 0.0;
            // Maintain tiny sorted top-8 candidate array
            int32_t top_v[K_TOP];
            float top_l[K_TOP];
            for (int k = 0; k < K_TOP; ++k) {
                top_v[k] = -1;
                top_l[k] = -1e30f;
            }
            for (int32_t v = 0; v < n_vocab; ++v) {
                const float val = lg[v];
                sum_exp += std::exp(static_cast<double>(val - max_l));
                if (val > top_l[K_TOP - 1]) {
                    int pos = K_TOP - 1;
                    while (pos > 0 && val > top_l[pos - 1]) {
                        top_l[pos] = top_l[pos - 1];
                        top_v[pos] = top_v[pos - 1];
                        --pos;
                    }
                    top_l[pos] = val;
                    top_v[pos] = v;
                }
            }
            const double inv_z = 1.0 / sum_exp;
            for (int k = 0; k < K_TOP; ++k) {
                topk_ids[static_cast<size_t>(i) * K_TOP + k] = top_v[k];
                const float p = static_cast<float>(std::exp(static_cast<double>(top_l[k] - max_l)) * inv_z);
                topk_probs_f16[static_cast<size_t>(i) * K_TOP + k] = f32_to_f16(p);
            }
        }

        const uint32_t u_len = static_cast<uint32_t>(len);
        const uint32_t u_plen = static_cast<uint32_t>(p_len);
        out.write(reinterpret_cast<const char *>(&u_len), sizeof(u_len));
        out.write(reinterpret_cast<const char *>(&u_plen), sizeof(u_plen));
        out.write(reinterpret_cast<const char *>(s.tokens.data()), static_cast<std::streamsize>(len * sizeof(int32_t)));
        out.write(reinterpret_cast<const char *>(h15_f16.data()), static_cast<std::streamsize>(h15_f16.size() * sizeof(uint16_t)));
        out.write(reinterpret_cast<const char *>(argmax_ids.data()), static_cast<std::streamsize>(len * sizeof(int32_t)));
        out.write(reinterpret_cast<const char *>(topk_ids.data()), static_cast<std::streamsize>(topk_ids.size() * sizeof(int32_t)));
        out.write(reinterpret_cast<const char *>(topk_probs_f16.data()), static_cast<std::streamsize>(topk_probs_f16.size() * sizeof(uint16_t)));

        tot_tokens += static_cast<size_t>(len);
        if ((sidx + 1) % 40 == 0 || sidx + 1 == seqs.size()) {
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[extract] %zu/%zu seqs, %zu toks (%.1f tok/s)\n",
                         sidx + 1, seqs.size(), tot_tokens, sec > 0 ? tot_tokens / sec : 0.0);
        }
    }
    llama_batch_free(batch);
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 7) {
        std::fprintf(stderr, "Usage: extract_teacher_features <model.gguf> <dll_dir> <train.bin> <val.bin> <onpolicy_prompts.bin> <out_dir> [n_onpolicy=60]\n");
        return 2;
    }
    const std::string model_path = argv[1];
    const std::string dll_dir = argv[2];
    const std::string train_path = argv[3];
    const std::string val_path = argv[4];
    const std::string onp_path = argv[5];
    const std::string out_dir = argv[6];
    const int n_onpolicy = (argc >= 8) ? std::atoi(argv[7]) : 60;

    llama_log_set([](enum ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) {
            std::fprintf(stderr, "%s", text);
        }
    }, nullptr);

    ggml_backend_load_all_from_path(dll_dir.c_str());
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.load_mode = LLAMA_LOAD_MODE_NONE;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "Failed loading model\n");
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 512;
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    cparams.n_seq_max = 1;
    cparams.n_threads = 8;
    cparams.n_threads_batch = 8;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.no_perf = true;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "Failed init ctx\n");
        return 1;
    }
    llama_set_embeddings_layer_inp(ctx, 15, true);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<SeqItem> train_seqs, val_seqs, onp_prompts;
    if (!load_seq_bin(train_path, train_seqs) || !load_seq_bin(val_path, val_seqs) || !load_seq_bin(onp_path, onp_prompts)) {
        return 1;
    }
    if (n_onpolicy > 0 && static_cast<int>(onp_prompts.size()) > n_onpolicy) {
        onp_prompts.resize(static_cast<size_t>(n_onpolicy));
    }
    if (n_onpolicy > 0) {
        generate_onpolicy_rollouts(ctx, vocab, onp_prompts, 64, train_seqs);
    }

    const bool ok1 = extract_features(ctx, vocab, train_seqs, out_dir + "\\feats_train.bin");
    const bool ok2 = extract_features(ctx, vocab, val_seqs, out_dir + "\\feats_val.bin");

    llama_free(ctx);
    llama_model_free(model);
    return (ok1 && ok2) ? 0 : 1;
}
