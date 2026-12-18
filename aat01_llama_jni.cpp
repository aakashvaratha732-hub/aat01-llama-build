#include <jni.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>
#include "llama.h"

static std::mutex g_mutex;
static std::atomic<bool> g_cancel(false);
static llama_model* g_model = nullptr;
static llama_context* g_ctx = nullptr;
static std::string g_last_metrics = "{}";

static void free_unlocked() {
    if (g_ctx) {
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
    if (g_model) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
}

static size_t utf8_complete_prefix_len(const std::string& s) {
    size_t n = s.size();
    if (n == 0) return 0;
    size_t i = n;
    while (i > 0 && (static_cast<unsigned char>(s[i - 1]) & 0xC0) == 0x80) {
        i--;
    }
    if (i == 0) return 0;
    unsigned char lead = static_cast<unsigned char>(s[i - 1]);
    size_t needed = 1;
    if ((lead & 0x80) == 0) needed = 1;
    else if ((lead & 0xE0) == 0xC0) needed = 2;
    else if ((lead & 0xF0) == 0xE0) needed = 3;
    else if ((lead & 0xF8) == 0xF0) needed = 4;
    else return i - 1;
    if (n - (i - 1) < needed) {
        return i - 1;
    }
    return n;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_akryx_aat01_ai_NativeLlamaJni_nativeLoadModel(
        JNIEnv* env, jclass, jstring jPath, jint nCtx, jint nThreads, jint nBatch,
        jboolean useMmap, jboolean useMlock) {
    std::lock_guard<std::mutex> lock(g_mutex);
    free_unlocked();
    if (!jPath) return JNI_FALSE;

    const char* path = env->GetStringUTFChars(jPath, nullptr);
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.use_mmap = (useMmap == JNI_TRUE);
    mparams.use_mlock = (useMlock == JNI_TRUE);

    g_model = llama_model_load_from_file(path, mparams);
    env->ReleaseStringUTFChars(jPath, path);
    if (!g_model) return JNI_FALSE;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = nCtx >= 512 ? nCtx : 2048;
    cparams.n_batch = nBatch >= 32 ? nBatch : 128;
    cparams.n_threads = nThreads >= 1 ? nThreads : 4;
    cparams.n_threads_batch = cparams.n_threads;

    g_ctx = llama_init_from_model(g_model, cparams);
    if (!g_ctx) {
        free_unlocked();
        return JNI_FALSE;
    }
    return JNI_TRUE;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_akryx_aat01_ai_NativeLlamaJni_nativeGenerate(
        JNIEnv* env, jclass, jstring jPrompt, jint maxTokens,
        jfloat temperature, jfloat topP, jint topK, jobject callback) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_cancel.store(false);
    if (!g_model || !g_ctx || !jPrompt) {
        g_last_metrics = "{\"error\":\"Model not loaded\"}";
        return env->NewStringUTF("ERROR: Model not loaded");
    }

    auto t_start = std::chrono::steady_clock::now();
    const llama_vocab* vocab = llama_model_get_vocab(g_model);
    const char* promptCStr = env->GetStringUTFChars(jPrompt, nullptr);
    std::string prompt(promptCStr);
    env->ReleaseStringUTFChars(jPrompt, promptCStr);

    llama_memory_clear(llama_get_memory(g_ctx), true);

    const int nPromptMax = static_cast<int>(prompt.size()) + 16;
    std::vector<llama_token> tokens(nPromptMax);
    int nTokens = llama_tokenize(vocab, prompt.c_str(), static_cast<int>(prompt.size()),
                                 tokens.data(), nPromptMax, true, true);
    if (nTokens < 0) {
        g_last_metrics = "{\"error\":\"Tokenize failed\"}";
        return env->NewStringUTF("ERROR: Tokenize failed");
    }
    tokens.resize(nTokens);

    const int batchSize = std::max(32, static_cast<int>(llama_n_batch(g_ctx)));
    for (int pos = 0; pos < nTokens; pos += batchSize) {
        if (g_cancel.load()) break;
        int chunkLen = std::min(batchSize, nTokens - pos);
        llama_batch batch = llama_batch_get_one(tokens.data() + pos, chunkLen);
        if (llama_decode(g_ctx, batch) != 0) {
            g_last_metrics = "{\"error\":\"Prompt decode failed\"}";
            return env->NewStringUTF("ERROR: Prompt decode failed");
        }
    }
    auto t_prompt_done = std::chrono::steady_clock::now();

    auto sparams = llama_sampler_chain_default_params();
    llama_sampler* smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(topK > 0 ? topK : 20));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(topP > 0.0f ? topP : 0.95f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(temperature >= 0.0f ? temperature : 0.60f));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    jclass cbCls = callback ? env->GetObjectClass(callback) : nullptr;
    jmethodID onTokenMid = cbCls ? env->GetMethodID(cbCls, "onToken", "(Ljava/lang/String;)V") : nullptr;

    std::string output;
    std::string utf8Pending;
    int limit = maxTokens > 0 ? maxTokens : 512;
    int generated = 0;
    char buf[256];

    for (int i = 0; i < limit; i++) {
        if (g_cancel.load()) break;
        llama_token tok = llama_sampler_sample(smpl, g_ctx, -1);
        if (llama_vocab_is_eog(vocab, tok)) break;
        generated++;

        int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
        if (n > 0) {
            utf8Pending.append(buf, static_cast<size_t>(n));
            size_t emitLen = utf8_complete_prefix_len(utf8Pending);
            if (emitLen > 0) {
                std::string piece = utf8Pending.substr(0, emitLen);
                utf8Pending.erase(0, emitLen);
                output += piece;
                if (callback && onTokenMid) {
                    jstring jp = env->NewStringUTF(piece.c_str());
                    env->CallVoidMethod(callback, onTokenMid, jp);
                    env->DeleteLocalRef(jp);
                }
            }
        }

        llama_batch batch = llama_batch_get_one(&tok, 1);
        if (llama_decode(g_ctx, batch) != 0) break;
    }

    if (cbCls) env->DeleteLocalRef(cbCls);
    llama_sampler_free(smpl);

    auto t_end = std::chrono::steady_clock::now();
    long long promptMs = std::chrono::duration_cast<std::chrono::milliseconds>(t_prompt_done - t_start).count();
    long long decodeMs = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_prompt_done).count();
    double tps = decodeMs > 0 ? (static_cast<double>(generated) * 1000.0) / static_cast<double>(decodeMs) : 0.0;

    char metricsBuf[256];
    std::snprintf(
        metricsBuf, sizeof(metricsBuf),
        "{\"promptTokens\":%d,\"tokensGenerated\":%d,\"promptEvalMs\":%lld,\"decodeMs\":%lld,\"tokensPerSec\":%.2f}",
        nTokens, generated, promptMs, decodeMs, tps
    );
    g_last_metrics = metricsBuf;
    return env->NewStringUTF(output.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_akryx_aat01_ai_NativeLlamaJni_nativeGetLastMetrics(JNIEnv* env, jclass) {
    return env->NewStringUTF(g_last_metrics.c_str());
}

extern "C" JNIEXPORT void JNICALL
Java_com_akryx_aat01_ai_NativeLlamaJni_nativeCancel(JNIEnv*, jclass) {
    g_cancel.store(true);
}

extern "C" JNIEXPORT void JNICALL
Java_com_akryx_aat01_ai_NativeLlamaJni_nativeUnloadModel(JNIEnv*, jclass) {
    std::lock_guard<std::mutex> lock(g_mutex);
    free_unlocked();
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_akryx_aat01_ai_NativeLlamaJni_nativeBackendInfo(JNIEnv* env, jclass) {
    return env->NewStringUTF("llama.cpp ARM64 JNI In-App (Qwen3-1.7B Ready, 2048 ctx)");
}
