/* ftok - CLI: ftok encode MODEL.ftok  (reads stdin, prints ids per line)
 *           ftok batch MODEL.ftok    (batch mode: N lines -> timing) */
#include "fast_tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static char *read_all(FILE *f, size_t *n) {
    size_t cap = 1 << 20, len = 0;
    char *b = malloc(cap);
    size_t r;
    while ((r = fread(b + len, 1, cap - len, f)) > 0) {
        len += r;
        if (len == cap) { cap *= 2; b = realloc(b, cap); }
    }
    *n = len; return b;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: ftok encode|bench MODEL.ftok\n"); return 2; }
    FtTokenizer *tk = ft_load_file(argv[2]);
    if (!tk) { fprintf(stderr, "load failed\n"); return 1; }
    if (!strcmp(argv[1], "info")) {
        printf("type=%d vocab=%zu flags=0x%x\n", ft_model_type(tk),
               ft_vocab_size(tk), 0);
        return 0;
    }
    if (!strcmp(argv[1], "bench")) {
        if (argc > 3) ft_set_threads(atoi(argv[3]));
        size_t n; char *data = read_all(stdin, &n);
        /* split into lines as batch */
        size_t cap = 1024, cnt = 0;
        char **texts = malloc(cap * sizeof(char*));
        size_t *lens = malloc(cap * sizeof(size_t));
        size_t pos = 0;
        while (pos < n) {
            size_t e = pos;
            while (e < n && data[e] != '\n') e++;
            if (cnt == cap) { cap *= 2; texts = realloc(texts, cap*sizeof(char*)); lens = realloc(lens, cap*sizeof(size_t)); }
            texts[cnt] = data + pos; lens[cnt] = e - pos; cnt++;
            pos = e + 1;
        }
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        uint32_t **ids; size_t *ns;
        ft_encode_batch(tk, (const char**)texts, lens, cnt, &ids, &ns);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double dt = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
        size_t tot = 0; for (size_t i = 0; i < cnt; i++) tot += ns[i];
        printf("batch=%zu total_ids=%zu time=%.4fs tok/s=%.0f\n",
               cnt, tot, dt, tot / dt);
        return 0;
    }
    if (!strcmp(argv[1], "lines")) {
        /* batch: stdin lines -> one line of ids per input line */
        size_t n; char *data = read_all(stdin, &n);
        size_t cap = 1024, cnt = 0, pos = 0;
        char **texts = malloc(cap * sizeof(char*));
        size_t *lens = malloc(cap * sizeof(size_t));
        while (pos < n) {
            size_t e = pos;
            while (e < n && data[e] != '\n') e++;
            if (cnt == cap) { cap *= 2;
                texts = realloc(texts, cap * sizeof(char*));
                lens = realloc(lens, cap * sizeof(size_t)); }
            texts[cnt] = data + pos; lens[cnt] = e - pos; cnt++;
            pos = e + 1;
        }
        uint32_t **ids; size_t *ns;
        if (ft_encode_batch(tk, (const char **)texts, lens, cnt,
                            &ids, &ns)) { fprintf(stderr, "encode failed\n"); return 1; }
        for (size_t i = 0; i < cnt; i++) {
            for (size_t j = 0; j < ns[i]; j++)
                printf("%u%s", ids[i][j], j + 1 < ns[i] ? " " : "");
            putchar('\n');
            free(ids[i]);
        }
        free(ids); free(ns); free(texts); free(lens);
        return 0;
    }
    if (!strcmp(argv[1], "records")) {
        /* batch: stdin = repeated [u32le len][bytes] records;
           stdout = one ids line per record */
        size_t n; unsigned char *data = (unsigned char *)read_all(stdin, &n);
        size_t cap = 1024, cnt = 0, pos = 0;
        char **texts = malloc(cap * sizeof(char*));
        size_t *lens = malloc(cap * sizeof(size_t));
        while (pos + 4 <= n) {
            uint32_t l;
            memcpy(&l, data + pos, 4); pos += 4;
            if (pos + l > n) break;
            if (cnt == cap) { cap *= 2;
                texts = realloc(texts, cap * sizeof(char*));
                lens = realloc(lens, cap * sizeof(size_t)); }
            texts[cnt] = (char *)data + pos; lens[cnt] = l; cnt++;
            pos += l;
        }
        uint32_t **ids; size_t *ns;
        if (ft_encode_batch(tk, (const char **)texts, lens, cnt,
                            &ids, &ns)) { fprintf(stderr, "encode failed\n"); return 1; }
        for (size_t i = 0; i < cnt; i++) {
            for (size_t j = 0; j < ns[i]; j++)
                printf("%u%s", ids[i][j], j + 1 < ns[i] ? " " : "");
            putchar('\n');
            free(ids[i]);
        }
        free(ids); free(ns); free(texts); free(lens); free(data);
        return 0;
    }
    /* encode: whole stdin as one input */
    size_t n; char *data = read_all(stdin, &n);
    uint32_t *ids; size_t ni;
    if (ft_encode(tk, data, n, &ids, &ni)) { fprintf(stderr, "encode failed\n"); return 1; }
    for (size_t i = 0; i < ni; i++) printf("%u%s", ids[i], i+1<ni?" ":"\n");
    if (ni) putchar('\n');
    free(ids);
    return 0;
}
