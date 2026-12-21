// Offline forced-choice decisions with DwarfStar. No server or answer key.
#define _POSIX_C_SOURCE 200809L
#include "ds4.h"
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { CONTEXT = 2048, MAX_OPTIONS = 10 };

static double milliseconds(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now)) {
        perror("clock_gettime");
        exit(1);
    }
    return now.tv_sec * 1000.0 + now.tv_nsec / 1e6;
}

static long long reads(void) {
    FILE *f = fopen("/proc/self/io", "r");
    if (!f) return -1;
    char line[256];
    long long value = -1;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "read_bytes: %lld", &value) == 1) break;
    }
    fclose(f);
    return value;
}

static int letter(ds4_engine *engine, int index) {
    char text[2] = {(char)('A' + index), 0};
    ds4_tokens ids = {0};
    ds4_tokenize_text(engine, text, &ids);
    int id = ids.len == 1 ? ids.v[0] : -1;
    if (id >= 0) {
        size_t n = 0;
        char *decoded = ds4_token_text(engine, id, &n);
        if (!decoded || n != 1 || decoded[0] != text[0]) id = -1;
        free(decoded);
    }
    ds4_tokens_free(&ids);
    return id;
}

static int decide(ds4_engine *engine, ds4_session *session, const int *letters,
                  int count, const char *text) {
    ds4_tokens prompt = {0};
    char error[512] = {0};
    ds4_session_invalidate(session);
    long long before = reads();
    double start = milliseconds();
    ds4_encode_chat_prompt(engine,
        "Answer the question using the given state. Reply with just the letter of the best option.",
        text, DS4_THINK_NONE, &prompt);
    int length = prompt.len;
    if (length <= 0 || length >= CONTEXT ||
        ds4_session_sync(session, &prompt, error, sizeof(error))) {
        fprintf(stderr, "Prompt failed (%d tokens): %s\n", length, error);
        ds4_tokens_free(&prompt);
        return 1;
    }
    ds4_tokens_free(&prompt);
    ds4_token_score scores[MAX_OPTIONS];
    int best = 0;
    for (int i = 0; i < count; i++) {
        if (!ds4_session_token_logprob(session, letters[i], &scores[i]) ||
                !isfinite(scores[i].logprob) || scores[i].logprob > 0) return 1;
        if (scores[i].logprob > scores[best].logprob) best = i;
    }
    double elapsed = milliseconds() - start;
    long long after = reads();
    if (before < 0 || after < before) return 1;
    printf("%d %d %.4f %lld", best, length, elapsed, after - before);
    for (int i = 0; i < count; i++) printf(" %.9g", scores[i].logprob);
    puts("");
    return fflush(stdout) != 0;
}

static int evaluate(ds4_engine *engine, ds4_session *session) {
    int letters[MAX_OPTIONS];
    for (int i = 0; i < MAX_OPTIONS; i++) {
        letters[i] = letter(engine, i);
        if (letters[i] < 0) {
            fprintf(stderr, "Invalid candidate token %c\n", 'A' + i);
            return 1;
        }
    }
    char line[4096];
    while (fgets(line, sizeof(line), stdin)) {
        char *separator = NULL;
        long count = strtol(line, &separator, 10);
        char *end = strchr(line, '\n');
        if (!end || *separator != '\t' || count < 2 || count > MAX_OPTIONS ||
            separator + 1 >= end) return 1;
        *end = 0;
        if (decide(engine, session, letters, (int)count, separator + 1)) return 1;
    }
    return ferror(stdin) != 0;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: mistral-score FILE EXPERT_SLOTS (0 = resident)\n");
        return 2;
    }
    char *end = NULL;
    errno = 0;
    long slots = strtol(argv[2], &end, 10);
    if (errno || *end || end == argv[2] || slots < 0 || slots > 32768) return 2;
    ds4_engine_options options = {
        .model_path = argv[1], .backend = DS4_BACKEND_CUDA, .n_threads = 4,
        .context_size = CONTEXT, .prefill_chunk = CONTEXT,
        .ssd_streaming = slots > 0, .ssd_streaming_cache_experts = (uint32_t)slots
    };
    ds4_engine *engine = NULL;
    ds4_session *session = NULL;
    double start = milliseconds();
    if (ds4_engine_open(&engine, &options)) return 1;
    if (!ds4_engine_is_mistral5(engine) || ds4_session_create(&session, engine, CONTEXT)) {
        ds4_engine_close(engine);
        return 1;
    }
    fprintf(stderr, "Ready %s slots=%ld startup_ms=%.2f\n",
            ds4_engine_mistral5_model_id(engine), slots, milliseconds() - start);
    int status = evaluate(engine, session);
    ds4_session_free(session);
    ds4_engine_close(engine);
    return status;
}
