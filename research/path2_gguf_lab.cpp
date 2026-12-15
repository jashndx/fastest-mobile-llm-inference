// Fast C++ GGUF FFN activation extractor & tile-sparsity evaluator via llama.dll cb_eval.
// Avoids 2.3 GB FP16 PyTorch host overhead by running QAD-Q4_0_emb4.gguf directly (<900 MB RAM).

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr int kNLayers = 16;
constexpr int kDIn = 2048;
constexpr int kDFFN = 8192;
constexpr int kTileSize = 64;
constexpr int kNTiles = kDFFN / kTileSize; // 128
constexpr uint32_t kSpecMagic = 0x50325350u; // "P2SP"
constexpr uint32_t kRefMagic = 0x50325246u;  // "P2RF"

inline uint16_t f32_to_f16(float val) {
    uint32_t x = 0;
    std::memcpy(&x, &val, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    uint32_t half = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    if ((mant & 0x1FFFu) > 0x1000u || ((mant & 0x1FFFu) == 0x1000u && (half & 1u))) {
        half += 1u;
    }
    return static_cast<uint16_t>(half);
}

int parse_suffix_layer(const char * name, const char * prefix) {
    const size_t plen = std::strlen(prefix);
    if (std::strncmp(name, prefix, plen) != 0) return -1;
    const char * p = name + plen;
    if (*p < '0' || *p > '9') return -1;
    char * endp = nullptr;
    long v = std::strtol(p, &endp, 10);
    if (endp == p || *endp != '\0') return -1;
    return (v >= 0 && v < kNLayers) ? static_cast<int>(v) : -1;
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
        uint32_t len = 0, plen = 0;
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

// ---------- Mode 1: Inspect graph node names around FFN ----------
struct InspectState {
    bool done = false;
    int seen = 0;
};

bool cb_inspect(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<InspectState *>(user_data);
    if (st->done) return true;
    const bool interesting =
        std::strstr(t->name, "ffn") != nullptr ||
        std::strstr(t->name, "l_out") != nullptr ||
        std::strstr(t->name, "-0") != nullptr ||
        std::strstr(t->name, ".0.") != nullptr;
    if (ask) return interesting;
    const char * s0 = t->src[0] ? t->src[0]->name : "-";
    const char * s1 = t->src[1] ? t->src[1]->name : "-";
    std::printf(
        "[%03d] name='%-28s' op=%-12s type=%-4s ne=[%lld,%lld,%lld] src0='%s' src1='%s'\n",
        st->seen++, t->name, ggml_op_name(t->op), ggml_type_name(t->type),
        (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], s0, s1);
    return true;
}

// ---------- Mode 2: Extract FFN input (ffn_up->src[1] / ffn_norm) & ffn_swiglu ----------
struct ExtractState {
    std::vector<std::ofstream> in_files;
    std::vector<std::ofstream> act_files;
    std::vector<float> tmp_buf;
    std::vector<uint16_t> f16_buf;
    std::vector<int32_t> keep_indices; // token offsets within current sequence to save
    int32_t cur_seq_len = 0;
    uint64_t saved_per_layer[kNLayers] = {};
    bool have_layer_in[kNLayers] = {};
};

void write_selected_rows(
    std::ofstream & out,
    const float * src_col_major, // [dim, n_seq] float32 (ggml ne[0]=dim, ne[1]=n_seq)
    int dim,
    int n_seq,
    const std::vector<int32_t> & keep_indices,
    std::vector<uint16_t> & f16_buf
) {
    f16_buf.resize(keep_indices.size() * static_cast<size_t>(dim));
    for (size_t k = 0; k < keep_indices.size(); ++k) {
        const int col = keep_indices[k];
        if (col < 0 || col >= n_seq) continue;
        const float * col_ptr = src_col_major + static_cast<size_t>(col) * dim;
        uint16_t * dst_ptr = f16_buf.data() + k * dim;
        for (int j = 0; j < dim; ++j) {
            dst_ptr[j] = f32_to_f16(col_ptr[j]);
        }
    }
    out.write(reinterpret_cast<const char *>(f16_buf.data()),
              static_cast<std::streamsize>(f16_buf.size() * sizeof(uint16_t)));
}

bool cb_extract(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<ExtractState *>(user_data);
    const int fn_il = parse_suffix_layer(t->name, "model.layers.{}.ffn_out-");
    const int up_il = parse_suffix_layer(t->name, "ffn_up-");
    const int sw_il = parse_suffix_layer(t->name, "ffn_swiglu-");
    if (ask) {
        return (fn_il >= 0 || up_il >= 0 || sw_il >= 0);
    }

    if (fn_il >= 0 && t->type == GGML_TYPE_F32 && t->ne[0] == kDIn && t->ne[1] == st->cur_seq_len) {
        st->tmp_buf.resize(static_cast<size_t>(t->ne[0]) * t->ne[1]);
        ggml_backend_tensor_get(t, st->tmp_buf.data(), 0, st->tmp_buf.size() * sizeof(float));
        write_selected_rows(st->in_files[fn_il], st->tmp_buf.data(), kDIn, st->cur_seq_len, st->keep_indices, st->f16_buf);
        st->have_layer_in[fn_il] = true;
    } else if (up_il >= 0 && !st->have_layer_in[up_il]) {
        const struct ggml_tensor * inp = t->src[1];
        if (inp && inp->type == GGML_TYPE_F32 && inp->ne[0] == kDIn && inp->ne[1] == st->cur_seq_len) {
            st->tmp_buf.resize(static_cast<size_t>(inp->ne[0]) * inp->ne[1]);
            ggml_backend_tensor_get(inp, st->tmp_buf.data(), 0, st->tmp_buf.size() * sizeof(float));
            write_selected_rows(st->in_files[up_il], st->tmp_buf.data(), kDIn, st->cur_seq_len, st->keep_indices, st->f16_buf);
            st->have_layer_in[up_il] = true;
        }
    } else if (sw_il >= 0 && t->type == GGML_TYPE_F32 && t->ne[0] == kDFFN && t->ne[1] == st->cur_seq_len) {
        st->tmp_buf.resize(static_cast<size_t>(t->ne[0]) * t->ne[1]);
        ggml_backend_tensor_get(t, st->tmp_buf.data(), 0, st->tmp_buf.size() * sizeof(float));
        write_selected_rows(st->act_files[sw_il], st->tmp_buf.data(), kDFFN, st->cur_seq_len, st->keep_indices, st->f16_buf);
        st->saved_per_layer[sw_il] += st->keep_indices.size();
    }
    return true;
}

// ---------- Mode 3: Sparsity Simulator (`spec.bin`) ----------
struct LayerSpec {
    uint8_t mode = 0; // 0=dense, 1=oracle_topk, 2=pred_topk
    uint32_t top_k = kNTiles;
    uint32_t rank = 0;
    std::vector<int32_t> perm; // [8192]: tile t element j -> perm[t*64 + j]
    std::vector<float> w1;     // [r, 2048] row-major (r rows of 2048)
    std::vector<float> w2;     // [128, r] row-major (128 rows of r)
    std::vector<float> b2;     // [128]
};

bool load_spec_bin(const std::string & path, std::vector<LayerSpec> & specs) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "Cannot open spec %s\n", path.c_str());
        return false;
    }
    uint32_t magic = 0, nl = 0, di = 0, df = 0, ts = 0;
    f.read(reinterpret_cast<char *>(&magic), 4);
    f.read(reinterpret_cast<char *>(&nl), 4);
    f.read(reinterpret_cast<char *>(&di), 4);
    f.read(reinterpret_cast<char *>(&df), 4);
    f.read(reinterpret_cast<char *>(&ts), 4);
    if (magic != kSpecMagic || nl != kNLayers || di != kDIn || df != kDFFN || ts != kTileSize) {
        std::fprintf(stderr, "Invalid spec header magic=%x nl=%u\n", magic, nl);
        return false;
    }
    specs.resize(kNLayers);
    for (int il = 0; il < kNLayers; ++il) {
        auto & sp = specs[il];
        f.read(reinterpret_cast<char *>(&sp.mode), 1);
        f.read(reinterpret_cast<char *>(&sp.top_k), 4);
        f.read(reinterpret_cast<char *>(&sp.rank), 4);
        sp.perm.resize(kDFFN);
        f.read(reinterpret_cast<char *>(sp.perm.data()), static_cast<std::streamsize>(kDFFN * sizeof(int32_t)));
        if (sp.mode == 2 && sp.rank > 0) {
            sp.w1.resize(static_cast<size_t>(sp.rank) * kDIn);
            sp.w2.resize(static_cast<size_t>(kNTiles) * sp.rank);
            sp.b2.resize(kNTiles);
            f.read(reinterpret_cast<char *>(sp.w1.data()), static_cast<std::streamsize>(sp.w1.size() * sizeof(float)));
            f.read(reinterpret_cast<char *>(sp.w2.data()), static_cast<std::streamsize>(sp.w2.size() * sizeof(float)));
            f.read(reinterpret_cast<char *>(sp.b2.data()), static_cast<std::streamsize>(sp.b2.size() * sizeof(float)));
        }
    }
    return static_cast<bool>(f);
}

void quantize_rowwise_int8_sim(std::vector<float> & w, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        float * row = w.data() + static_cast<size_t>(r) * cols;
        float mx = 0.0f;
        for (int c = 0; c < cols; ++c) mx = std::max(mx, std::fabs(row[c]));
        if (mx < 1e-8f) continue;
        const float s = mx / 127.0f;
        const float inv_s = 127.0f / mx;
        for (int c = 0; c < cols; ++c) {
            row[c] = std::round(row[c] * inv_s) * s;
        }
    }
}

struct EvalCbState {
    std::vector<LayerSpec> specs;
    bool active = true;
    int batch_union_m = 1;          // 1 = per-token mask; 4 = share union over 4-token spans
    int32_t mask_start_col = 0;     // cols < mask_start_col remain dense (e.g. prompt prefix during val)
    int32_t cur_seq_len = 0;

    std::vector<float> cur_in[kNLayers]; // cached [n_seq, 2048]
    bool have_in[kNLayers] = {};
    std::vector<float> tmp_buf;
    std::vector<float> hidden_tmp;
    std::vector<uint8_t> tile_mask; // [n_seq * 128]
    std::vector<float> scores;      // [n_seq * 128]

    // Telemetry accumulators (only on layers with mode != 0)
    double sum_energy_keep = 0.0;
    uint64_t cnt_energy = 0;
    double sum_union_active = 0.0;
    uint64_t cnt_union = 0;
    double sum_oracle_recall = 0.0;
    uint64_t cnt_recall = 0;
    bool record_metrics = false;

    void reset_seq(int32_t seq_len, int32_t start_col) {
        cur_seq_len = seq_len;
        mask_start_col = start_col;
        for (int i = 0; i < kNLayers; ++i) have_in[i] = false;
    }
};

void compute_predictor_scores(
    const LayerSpec & sp,
    const float * x_col, // [2048]
    float * h_buf,       // [rank]
    float * out_scores   // [128]
) {
    const int r = static_cast<int>(sp.rank);
    for (int i = 0; i < r; ++i) {
        const float * w1r = sp.w1.data() + static_cast<size_t>(i) * kDIn;
        float acc = 0.0f;
        for (int j = 0; j < kDIn; ++j) acc += w1r[j] * x_col[j];
        h_buf[i] = acc > 0.0f ? acc : 0.0f; // ReLU bottleneck
    }
    for (int t = 0; t < kNTiles; ++t) {
        const float * w2r = sp.w2.data() + static_cast<size_t>(t) * r;
        float acc = sp.b2[t];
        for (int i = 0; i < r; ++i) acc += w2r[i] * h_buf[i];
        out_scores[t] = acc;
    }
}

bool cb_eval_mask(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<EvalCbState *>(user_data);
    if (!st->active) return true;
    const int fn_il = parse_suffix_layer(t->name, "model.layers.{}.ffn_out-");
    const int up_il = parse_suffix_layer(t->name, "ffn_up-");
    const int sw_il = parse_suffix_layer(t->name, "ffn_swiglu-");

    int interesting_il = -1;
    if (fn_il >= 0) interesting_il = fn_il;
    else if (up_il >= 0) interesting_il = up_il;
    else if (sw_il >= 0) interesting_il = sw_il;

    if (ask) {
        if (interesting_il < 0) return false;
        return st->specs[interesting_il].mode != 0;
    }

    if (fn_il >= 0 && t->type == GGML_TYPE_F32 && t->ne[0] == kDIn && t->ne[1] > 0) {
        st->cur_in[fn_il].resize(static_cast<size_t>(kDIn) * t->ne[1]);
        ggml_backend_tensor_get(t, st->cur_in[fn_il].data(), 0, st->cur_in[fn_il].size() * sizeof(float));
        st->have_in[fn_il] = true;
    } else if (up_il >= 0 && !st->have_in[up_il] && st->specs[up_il].mode == 2) {
        const struct ggml_tensor * inp = t->src[1];
        if (inp && inp->type == GGML_TYPE_F32 && inp->ne[0] == kDIn && inp->ne[1] > 0) {
            st->cur_in[up_il].resize(static_cast<size_t>(kDIn) * inp->ne[1]);
            ggml_backend_tensor_get(inp, st->cur_in[up_il].data(), 0, st->cur_in[up_il].size() * sizeof(float));
            st->have_in[up_il] = true;
        }
    } else if (sw_il >= 0 && st->specs[sw_il].mode != 0 &&
               t->type == GGML_TYPE_F32 && t->ne[0] == kDFFN && t->ne[1] > 0) {
        const auto & sp = st->specs[sw_il];
        const int n_seq = static_cast<int>(t->ne[1]);
        const int col_start = std::max(0, st->mask_start_col - (st->cur_seq_len - n_seq));
        if (col_start >= n_seq) return true;
        if (sp.mode == 2 && st->cur_in[sw_il].size() != static_cast<size_t>(kDIn) * n_seq) {
            std::fprintf(stderr, "Layer %d cur_in size mismatch: %zu vs %d\n", sw_il, st->cur_in[sw_il].size(), kDIn * n_seq);
            return false;
        }
        const size_t n_elems = static_cast<size_t>(kDFFN) * n_seq;
        st->tmp_buf.resize(n_elems);
        ggml_backend_tensor_get(t, st->tmp_buf.data(), 0, n_elems * sizeof(float));

        const int k_keep = std::clamp<int>(static_cast<int>(sp.top_k), 1, kNTiles);
        st->tile_mask.assign(static_cast<size_t>(n_seq) * kNTiles, 1);
        st->scores.resize(static_cast<size_t>(n_seq) * kNTiles);
        if (sp.rank > 0) st->hidden_tmp.resize(sp.rank);

        // Compute per-token top-k tile selection first
        std::vector<uint8_t> tok_mask(static_cast<size_t>(n_seq) * kNTiles, 0);
        int idx_arr[kNTiles];
        float oracle_e[kNTiles];
        int oracle_idx[kNTiles];

        for (int c = col_start; c < n_seq; ++c) {
            const float * act = st->tmp_buf.data() + static_cast<size_t>(c) * kDFFN;
            double total_e = 0.0;
            for (int ti = 0; ti < kNTiles; ++ti) {
                float e = 0.0f;
                const int base = ti * kTileSize;
                for (int j = 0; j < kTileSize; ++j) {
                    const float v = act[sp.perm[base + j]];
                    e += v * v;
                }
                oracle_e[ti] = e;
                oracle_idx[ti] = ti;
                total_e += e;
            }
            if (sp.mode == 1) {
                for (int ti = 0; ti < kNTiles; ++ti) st->scores[c * kNTiles + ti] = oracle_e[ti];
            } else {
                const float * xin = st->cur_in[sw_il].data() + static_cast<size_t>(c) * kDIn;
                compute_predictor_scores(sp, xin, st->hidden_tmp.data(), st->scores.data() + c * kNTiles);
            }
            std::iota(idx_arr, idx_arr + kNTiles, 0);
            const float * sc = st->scores.data() + c * kNTiles;
            std::nth_element(idx_arr, idx_arr + k_keep, idx_arr + kNTiles,
                             [sc](int a, int b) { return sc[a] > sc[b]; });
            for (int i = 0; i < k_keep; ++i) {
                tok_mask[static_cast<size_t>(c) * kNTiles + idx_arr[i]] = 1;
            }

            if (st->record_metrics && total_e > 1e-12) {
                std::nth_element(oracle_idx, oracle_idx + k_keep, oracle_idx + kNTiles,
                                 [&oracle_e](int a, int b) { return oracle_e[a] > oracle_e[b]; });
                uint8_t om[kNTiles] = {};
                for (int i = 0; i < k_keep; ++i) om[oracle_idx[i]] = 1;
                double hit = 0.0, e_keep = 0.0;
                for (int ti = 0; ti < kNTiles; ++ti) {
                    if (tok_mask[static_cast<size_t>(c) * kNTiles + ti]) {
                        e_keep += oracle_e[ti];
                        if (om[ti]) hit += 1.0;
                    }
                }
                st->sum_energy_keep += e_keep / total_e;
                st->cnt_energy += 1;
                st->sum_oracle_recall += hit / static_cast<double>(k_keep);
                st->cnt_recall += 1;
            }
        }

        // Apply batch_union_m across consecutive chunks starting from col_start
        const int M = std::max(1, st->batch_union_m);
        for (int c0 = col_start; c0 < n_seq; c0 += M) {
            const int c1 = std::min(n_seq, c0 + M);
            uint8_t umask[kNTiles] = {};
            int active_u = 0;
            for (int ti = 0; ti < kNTiles; ++ti) {
                uint8_t on = 0;
                for (int c = c0; c < c1; ++c) on |= tok_mask[static_cast<size_t>(c) * kNTiles + ti];
                umask[ti] = on;
                active_u += on;
            }
            if (st->record_metrics && (c1 - c0) == M) {
                st->sum_union_active += static_cast<double>(active_u) / static_cast<double>(kNTiles);
                st->cnt_union += 1;
            }
            for (int c = c0; c < c1; ++c) {
                float * act = st->tmp_buf.data() + static_cast<size_t>(c) * kDFFN;
                for (int ti = 0; ti < kNTiles; ++ti) {
                    if (!umask[ti]) {
                        const int base = ti * kTileSize;
                        for (int j = 0; j < kTileSize; ++j) act[sp.perm[base + j]] = 0.0f;
                    }
                }
            }
        }
        ggml_backend_tensor_set(t, st->tmp_buf.data(), 0, n_elems * sizeof(float));
    }
    return true;
}

double compute_token_nll(const float * logits, int n_vocab, int target_tok) {
    float max_l = logits[0];
    for (int v = 1; v < n_vocab; ++v) max_l = std::max(max_l, logits[v]);
    double sum_e = 0.0;
    for (int v = 0; v < n_vocab; ++v) sum_e += std::exp(static_cast<double>(logits[v] - max_l));
    const double lse = static_cast<double>(max_l) + std::log(sum_e);
    return lse - static_cast<double>(logits[target_tok]);
}

int argmax_vec(const float * v, int n) {
    int best = 0;
    float mx = v[0];
    for (int i = 1; i < n; ++i) {
        if (v[i] > mx) {
            mx = v[i];
            best = i;
        }
    }
    return best;
}

std::string json_escape(const std::string & s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '\"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    out.push_back('\"');
    return out;
}

struct BenchPrompt {
    std::string id;
    std::string text;
};

std::vector<BenchPrompt> get_6_prompts() {
    return {
        {"json_edit_t1",
         "Update the JSON record below by changing only \"plan\" to \"pro\" and \"active\" to true, "
         "keeping all other fields identical. Return only the updated JSON object.\n"
         "{\"id\":\"usr_88412\",\"email\":\"ananya.verma@example.org\",\"role\":\"researcher\","
         "\"plan\":\"free\",\"active\":false,\"quota_mb\":2048,\"region\":\"ap-south-1\","
         "\"webhook_url\":\"https://api.example.org/hooks/v2/events\"}"},
        {"code_refactor_t1",
         "Refactor the duplicated check below into a helper function `is_ready(item)` "
         "and rewrite both branches cleanly in Python.\n```python\n"
         "if req.get(\"status\") == \"ready\" and req.get(\"schema_version\") == \"v2\" and req.get(\"retries\", 0) < 3:\n"
         "    dispatch(req[\"payload\"], req[\"schema_version\"])\n"
         "if job.get(\"status\") == \"ready\" and job.get(\"schema_version\") == \"v2\" and job.get(\"retries\", 0) < 3:\n"
         "    dispatch(job[\"payload\"], job[\"schema_version\"])\n```"},
        {"grounded_qa_t1",
         "Answer each question strictly using exact values from the device note below.\n"
         "Note: The test handset is a Vivo Y27 (model V2249) built around the MediaTek Helio G85 "
         "(mt6768) SoC with 6 Cortex-A55 cores at 1.80 GHz, 2 Cortex-A75 cores at 2.00 GHz, "
         "a shared 1 MB L3 cache, and dual-channel LPDDR4X memory peaking at 14.4 GB/s. "
         "The model checkpoint uses 16 blocks (10 ShortConv blocks and 6 GQA attention blocks) "
         "with hidden dimension 2048 and vocab size 65536.\nQuestions:\n"
         "1. What is the exact SoC identifier, core split, and shared L3 cache size?\n"
         "2. What is the peak LPDDR4X bandwidth and how many ShortConv vs GQA blocks are in the model?"},
        {"open_math_t1",
         "Solve step by step: A mobile CPU loads 420 MB of model weights per token and has an "
         "effective sustained DRAM bandwidth of 11.2 GB/s. Suppose speculative decoding proposes "
         "4 draft tokens per verify step and achieves an average acceptance length of tau = 2.6 "
         "tokens per verify step while the batch verification latency increases by 8% over single-token "
         "decode. Calculate the baseline tokens per second and the expected net speculative tokens per second."},
        {"json_edit_t2",
         "Create a second user JSON object matching the exact same keys and formatting rules as the "
         "previous user record turn, but with user id usr_90517, email rohan.kulkarni@example.org, "
         "role engineer, plan pro, active true, quota 4096 MB, region ap-south-1, and webhook URL "
         "https://api.example.org/hooks/v2/events. Return only the JSON object."},
        {"code_refactor_t2",
         "Now write two concise pytest unit tests named test_is_ready_accepts_v2 and "
         "test_is_ready_rejects_expired for the is_ready(item) helper and dispatch call from the "
         "previous Python refactoring turn."}
    };
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr,
            "Usage:\n"
            "  path2_gguf_lab inspect <model.gguf> <dll_dir>\n"
            "  path2_gguf_lab extract <model.gguf> <dll_dir> <train.bin> <out_dir> [max_seqs=48] [max_tok_per_seq=256]\n"
            "  path2_gguf_lab eval <model.gguf> <dll_dir> <val.bin> [flags]\n"
            "    flags: --spec <path> --save-ref <path> --ref <path> --int8-pred --batch-union <M> --n-predict <N> --max-val-seqs <K> --out-json <path>\n");
        return 2;
    }

    const std::string mode = argv[1];
    const std::string model_path = argv[2];
    const std::string dll_dir = argv[3];

    llama_log_set([](enum ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) std::fprintf(stderr, "%s", text);
    }, nullptr);

    ggml_backend_load_all_from_path(dll_dir.c_str());
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.load_mode = LLAMA_LOAD_MODE_NONE;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "Failed loading %s\n", model_path.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    if (mode == "inspect") {
        InspectState st;
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = 64;
        cparams.n_batch = 64;
        cparams.n_ubatch = 64;
        cparams.n_seq_max = 1;
        cparams.n_threads = 4;
        cparams.n_threads_batch = 4;
        cparams.cb_eval = cb_inspect;
        cparams.cb_eval_user_data = &st;
        llama_context * ctx = llama_init_from_model(model, cparams);
        llama_batch batch = llama_batch_init(8, 0, 1);
        batch.n_tokens = 4;
        for (int i = 0; i < 4; ++i) set_batch_row(batch, i, 1 + i, i, i == 3);
        const int rc = llama_decode(ctx, batch);
        st.done = true;
        std::printf("inspect decode rc=%d, nodes_printed=%d\n", rc, st.seen);
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        return rc == 0 ? 0 : 1;
    }

    if (mode == "extract") {
        if (argc < 6) {
            std::fprintf(stderr, "extract needs <train.bin> <out_dir>\n");
            return 2;
        }
        const std::string train_path = argv[4];
        const std::string out_dir = argv[5];
        const int max_seqs = (argc >= 7) ? std::atoi(argv[6]) : 48;
        const int max_tok_per_seq = (argc >= 8) ? std::atoi(argv[7]) : 256;

        std::vector<SeqItem> all_seqs;
        if (!load_seq_bin(train_path, all_seqs)) return 1;
        fs::create_directories(out_dir);

        // Select evenly strided sequences across corpus domains
        std::vector<SeqItem> sel;
        if (max_seqs <= 0 || max_seqs >= static_cast<int>(all_seqs.size())) {
            sel = std::move(all_seqs);
        } else {
            for (int k = 0; k < max_seqs; ++k) {
                const size_t idx = (static_cast<size_t>(k) * all_seqs.size()) / static_cast<size_t>(max_seqs);
                sel.push_back(all_seqs[idx]);
            }
        }

        ExtractState st;
        st.in_files.resize(kNLayers);
        st.act_files.resize(kNLayers);
        for (int il = 0; il < kNLayers; ++il) {
            st.in_files[il].open(out_dir + "/layer_" + std::to_string(il) + "_in.f16", std::ios::binary);
            st.act_files[il].open(out_dir + "/layer_" + std::to_string(il) + "_act.f16", std::ios::binary);
            if (!st.in_files[il] || !st.act_files[il]) {
                std::fprintf(stderr, "Cannot open output files in %s\n", out_dir.c_str());
                return 1;
            }
        }
        std::ofstream meta_u8(out_dir + "/is_gen.u8", std::ios::binary);

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = 512;
        cparams.n_batch = 512;
        cparams.n_ubatch = 512;
        cparams.n_seq_max = 1;
        cparams.n_threads = 8;
        cparams.n_threads_batch = 8;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cparams.no_perf = true;
        cparams.cb_eval = cb_extract;
        cparams.cb_eval_user_data = &st;

        llama_context * ctx = llama_init_from_model(model, cparams);
        llama_memory_t mem = llama_get_memory(ctx);
        llama_batch batch = llama_batch_init(512, 0, 1);

        const auto t0 = std::chrono::steady_clock::now();
        size_t total_toks = 0, gen_toks = 0;

        for (size_t sidx = 0; sidx < sel.size(); ++sidx) {
            const auto & seq = sel[sidx];
            const int n_tok = std::min<int>(static_cast<int>(seq.tokens.size()), max_tok_per_seq);
            const int start_pred = std::max<int>(0, static_cast<int>(seq.prompt_len) - 1);

            st.cur_seq_len = n_tok;
            st.keep_indices.clear();
            // Save all generated positions + up to 24 evenly spaced prompt positions for prefill/gen coverage
            for (int p = 0; p < start_pred; p += std::max(1, start_pred / 24)) {
                st.keep_indices.push_back(p);
                const uint8_t z = 0;
                meta_u8.write(reinterpret_cast<const char *>(&z), 1);
            }
            for (int p = start_pred; p < n_tok; ++p) {
                st.keep_indices.push_back(p);
                const uint8_t o = 1;
                meta_u8.write(reinterpret_cast<const char *>(&o), 1);
                gen_toks += 1;
            }
            for (int il = 0; il < kNLayers; ++il) st.have_layer_in[il] = false;

            llama_memory_seq_rm(mem, 0, 0, -1);
            batch.n_tokens = n_tok;
            for (int i = 0; i < n_tok; ++i) set_batch_row(batch, i, seq.tokens[i], i, true);
            if (llama_decode(ctx, batch) != 0) {
                std::fprintf(stderr, "extract failed at seq %zu\n", sidx);
                return 1;
            }
            total_toks += st.keep_indices.size();
            if ((sidx + 1) % 12 == 0 || sidx + 1 == sel.size()) {
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(stderr, "[extract] seq %zu/%zu saved=%zu toks (gen=%zu) in %.1fs\n",
                             sidx + 1, sel.size(), total_toks, gen_toks, sec);
            }
        }

        std::ofstream mjson(out_dir + "/extract_meta.json");
        mjson << "{\n"
              << "  \"n_seqs\": " << sel.size() << ",\n"
              << "  \"n_tokens_saved\": " << total_toks << ",\n"
              << "  \"n_gen_tokens\": " << gen_toks << ",\n"
              << "  \"d_in\": " << kDIn << ",\n"
              << "  \"d_ffn\": " << kDFFN << ",\n"
              << "  \"n_layers\": " << kNLayers << ",\n"
              << "  \"layer0_saved\": " << st.saved_per_layer[0] << ",\n"
              << "  \"layer15_saved\": " << st.saved_per_layer[15] << "\n"
              << "}\n";

        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        return 0;
    }

    if (mode == "eval") {
        if (argc < 5) {
            std::fprintf(stderr, "eval needs <val.bin>\n");
            return 2;
        }
        const std::string val_path = argv[4];
        std::string spec_path, save_ref_path, ref_path, out_json_path;
        bool int8_pred = false;
        int batch_union_m = 1;
        int n_predict = 96;
        int max_val_seqs = 0;

        for (int i = 5; i < argc; ++i) {
            const std::string a = argv[i];
            auto need = [&](const char * fl) -> std::string {
                if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", fl); std::exit(2); }
                return argv[++i];
            };
            if (a == "--spec") spec_path = need("--spec");
            else if (a == "--save-ref") save_ref_path = need("--save-ref");
            else if (a == "--ref") ref_path = need("--ref");
            else if (a == "--int8-pred") int8_pred = true;
            else if (a == "--batch-union") batch_union_m = std::atoi(need("--batch-union").c_str());
            else if (a == "--n-predict") n_predict = std::atoi(need("--n-predict").c_str());
            else if (a == "--max-val-seqs") max_val_seqs = std::atoi(need("--max-val-seqs").c_str());
            else if (a == "--out-json") out_json_path = need("--out-json");
            else { std::fprintf(stderr, "Unknown flag: %s\n", a.c_str()); return 2; }
        }

        EvalCbState st;
        st.specs.resize(kNLayers);
        st.batch_union_m = batch_union_m;
        if (!spec_path.empty()) {
            if (!load_spec_bin(spec_path, st.specs)) return 1;
            if (int8_pred) {
                for (auto & sp : st.specs) {
                    if (sp.mode == 2 && sp.rank > 0) {
                        quantize_rowwise_int8_sim(sp.w1, static_cast<int>(sp.rank), kDIn);
                        quantize_rowwise_int8_sim(sp.w2, kNTiles, static_cast<int>(sp.rank));
                    }
                }
            }
        } else {
            st.active = false;
        }

        std::vector<SeqItem> val_seqs;
        if (!load_seq_bin(val_path, val_seqs)) return 1;
        if (max_val_seqs > 0 && static_cast<int>(val_seqs.size()) > max_val_seqs) {
            std::vector<SeqItem> strided;
            for (int k = 0; k < max_val_seqs; ++k) {
                const size_t idx = (static_cast<size_t>(k) * val_seqs.size()) / static_cast<size_t>(max_val_seqs);
                strided.push_back(std::move(val_seqs[idx]));
            }
            val_seqs = std::move(strided);
        }

        std::vector<int32_t> ref_top1;
        if (!ref_path.empty()) {
            std::ifstream rf(ref_path, std::ios::binary);
            if (!rf) { std::fprintf(stderr, "Cannot open ref %s\n", ref_path.c_str()); return 1; }
            uint32_t m = 0, n = 0;
            rf.read(reinterpret_cast<char *>(&m), 4);
            rf.read(reinterpret_cast<char *>(&n), 4);
            if (m != kRefMagic) { std::fprintf(stderr, "Bad ref magic\n"); return 1; }
            ref_top1.resize(n);
            rf.read(reinterpret_cast<char *>(ref_top1.data()), static_cast<std::streamsize>(n * sizeof(int32_t)));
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
        cparams.cb_eval = cb_eval_mask;
        cparams.cb_eval_user_data = &st;

        llama_context * ctx = llama_init_from_model(model, cparams);
        llama_memory_t mem = llama_get_memory(ctx);
        llama_batch batch = llama_batch_init(512, 0, 1);

        // 1. Evaluate val_ppl + 1-step top1 parity across val_seqs
        std::vector<int32_t> cur_top1;
        double sum_nll = 0.0;
        size_t n_pred_toks = 0;
        st.record_metrics = true;

        const auto t0 = std::chrono::steady_clock::now();
        for (size_t sidx = 0; sidx < val_seqs.size(); ++sidx) {
            const auto & seq = val_seqs[sidx];
            const int n_tok = static_cast<int>(seq.tokens.size());
            const int start_pred = std::max<int>(0, static_cast<int>(seq.prompt_len) - 1);
            if (n_tok < 2 || start_pred >= n_tok - 1) continue;

            st.reset_seq(n_tok, start_pred);
            llama_memory_seq_rm(mem, 0, 0, -1);
            batch.n_tokens = n_tok;
            for (int i = 0; i < n_tok; ++i) set_batch_row(batch, i, seq.tokens[i], i, i >= start_pred);
            if (llama_decode(ctx, batch) != 0) {
                std::fprintf(stderr, "val decode failed at %zu\n", sidx);
                return 1;
            }
            for (int i = start_pred; i < n_tok - 1; ++i) {
                const float * lg = llama_get_logits_ith(ctx, i);
                sum_nll += compute_token_nll(lg, n_vocab, seq.tokens[i + 1]);
                cur_top1.push_back(argmax_vec(lg, n_vocab));
                n_pred_toks += 1;
            }
        }
        const double val_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double val_ppl = n_pred_toks > 0 ? std::exp(sum_nll / static_cast<double>(n_pred_toks)) : 0.0;

        if (!save_ref_path.empty()) {
            std::ofstream sf(save_ref_path, std::ios::binary);
            const uint32_t n = static_cast<uint32_t>(cur_top1.size());
            sf.write(reinterpret_cast<const char *>(&kRefMagic), 4);
            sf.write(reinterpret_cast<const char *>(&n), 4);
            sf.write(reinterpret_cast<const char *>(cur_top1.data()), static_cast<std::streamsize>(n * sizeof(int32_t)));
        }

        double top1_parity = 1.0;
        if (!ref_top1.empty() && ref_top1.size() == cur_top1.size()) {
            size_t eq = 0;
            for (size_t i = 0; i < cur_top1.size(); ++i) {
                if (cur_top1[i] == ref_top1[i]) ++eq;
            }
            top1_parity = static_cast<double>(eq) / static_cast<double>(cur_top1.size());
        }

        // 2. Generate 6 Path I-A prompts greedily
        const auto prompts = get_6_prompts();
        struct GenOut {
            std::string id;
            std::vector<int32_t> ids;
            std::string text;
        };
        std::vector<GenOut> gen_outs;
        llama_batch dbatch = llama_batch_init(1, 0, 1);
        st.record_metrics = false;

        for (const auto & pr : prompts) {
            const std::string formatted = "<|im_start|>user\n" + pr.text + "<|im_end|>\n<|im_start|>assistant\n";
            std::vector<llama_token> ptoks(formatted.size() + 16);
            const int np = llama_tokenize(vocab, formatted.c_str(), static_cast<int32_t>(formatted.size()),
                                          ptoks.data(), static_cast<int32_t>(ptoks.size()), true, true);
            ptoks.resize(np);

            llama_memory_seq_rm(mem, 0, 0, -1);
            st.reset_seq(np, np); // keep prompt prefill dense during generation check (mask decode tokens!)
            batch.n_tokens = np;
            for (int i = 0; i < np; ++i) set_batch_row(batch, i, ptoks[i], i, i == np - 1);
            if (llama_decode(ctx, batch) != 0) return 1;

            int32_t next_tok = argmax_vec(llama_get_logits_ith(ctx, np - 1), n_vocab);
            GenOut go;
            go.id = pr.id;
            int pos = np;
            while (static_cast<int>(go.ids.size()) < n_predict && !llama_vocab_is_eog(vocab, next_tok)) {
                go.ids.push_back(next_tok);
                char piece[256];
                const int nch = llama_token_to_piece(vocab, next_tok, piece, sizeof(piece), 0, true);
                if (nch > 0) go.text.append(piece, nch);
                if (static_cast<int>(go.ids.size()) >= n_predict) break;

                st.reset_seq(1, 0);
                dbatch.n_tokens = 1;
                set_batch_row(dbatch, 0, next_tok, pos++, true);
                if (llama_decode(ctx, dbatch) != 0) return 1;
                next_tok = argmax_vec(llama_get_logits_ith(ctx, 0), n_vocab);
            }
            gen_outs.push_back(std::move(go));
        }

        const double mean_e_keep = st.cnt_energy > 0 ? st.sum_energy_keep / st.cnt_energy : 1.0;
        const double mean_recall = st.cnt_recall > 0 ? st.sum_oracle_recall / st.cnt_recall : 1.0;
        const double mean_union_m = st.cnt_union > 0 ? st.sum_union_active / st.cnt_union : 1.0;

        std::ostringstream js;
        js << "{\n"
           << "  \"spec_path\": " << json_escape(spec_path) << ",\n"
           << "  \"int8_pred\": " << (int8_pred ? "true" : "false") << ",\n"
           << "  \"batch_union_m\": " << batch_union_m << ",\n"
           << "  \"val_seqs\": " << val_seqs.size() << ",\n"
           << "  \"val_pred_tokens\": " << n_pred_toks << ",\n"
           << "  \"val_sec\": " << val_sec << ",\n"
           << "  \"val_ppl\": " << val_ppl << ",\n"
           << "  \"top1_parity\": " << top1_parity << ",\n"
           << "  \"mean_energy_keep\": " << mean_e_keep << ",\n"
           << "  \"mean_oracle_recall\": " << mean_recall << ",\n"
           << "  \"batch_union_active_frac\": " << mean_union_m << ",\n"
           << "  \"prompts\": [\n";
        for (size_t i = 0; i < gen_outs.size(); ++i) {
            const auto & g = gen_outs[i];
            js << "    {\"id\": " << json_escape(g.id) << ", \"n_gen\": " << g.ids.size()
               << ", \"token_ids\": [";
            for (size_t j = 0; j < g.ids.size(); ++j) {
                if (j > 0) js << ",";
                js << g.ids[j];
            }
            js << "], \"text\": " << json_escape(g.text) << "}" << (i + 1 < gen_outs.size() ? "," : "") << "\n";
        }
        js << "  ]\n}\n";

        if (!out_json_path.empty()) {
            std::ofstream oj(out_json_path);
            oj << js.str();
        }
        std::printf("%s", js.str().c_str());

        llama_batch_free(dbatch);
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        return 0;
    }

    std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
    return 2;
}
