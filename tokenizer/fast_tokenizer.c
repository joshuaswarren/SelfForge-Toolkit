/* fast_tokenizer.c - pure C11, pthread-parallel, bit-exact BPE/Unigram
 * tokenizer matching HuggingFace `tokenizers` for the supported families.
 *
 *   - BPE byte-level (GPT-2 / Qwen: Split regex + ByteLevel)
 *   - BPE plain (Llama: no pretokenizer, optional byte_fallback)
 *   - Unigram (T5/Llama-SP: Precompiled charsmap + WhitespaceSplit +
 *     Metaspace)
 *
 * See fast_tokenizer.h / export_tokenizer.py for format and API.
 */
#define _POSIX_C_SOURCE 200809L
#include "fast_tokenizer.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__AVX2__)
#include <immintrin.h>
#define FT_HAVE_AVX2 1
#elif defined(__ARM_NEON) || (defined(__aarch64__) && defined(__ARM_NEON__))
#include <arm_neon.h>
#define FT_HAVE_NEON 1
#endif

/* ================= file format ================= */
#define FT_MAGIC   0x314B5446u
#define FT_VERSION 2u
#define MODEL_BPE     0u
#define MODEL_UNIGRAM 1u

#define FLAG_BYTE_FALLBACK (1u << 0)
#define FLAG_METASPACE_PFX (1u << 1)
#define FLAG_BYTE_LEVEL    (1u << 2)
#define FLAG_GPT2_PATTERN  (1u << 3)
#define FLAG_PLAIN_BPE     (1u << 4)
#define FLAG_WS_SPLIT      (1u << 5)
#define FLAG_NFC           (1u << 6)

/* added-token flag bits (added_tokens record) */
#define AF_SPECIAL     1u
#define AF_NORMALIZED  2u
#define AF_LSTRIP      4u
#define AF_RSTRIP      8u
#define AF_SINGLE_WORD 16u

/* ================= utils ================= */
static uint32_t rd32(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

typedef struct { const unsigned char *cur, *end; int err; } Reader;
static uint32_t r_u32(Reader *r) {
    if (r->err || r->end - r->cur < 4) { r->err = 1; return 0; }
    uint32_t v = rd32(r->cur); r->cur += 4; return v;
}
/* length-prefixed byte string -> pointer into file + len */
static const unsigned char *r_str(Reader *r, uint32_t *len) {
    uint32_t n = r_u32(r);
    if (r->err || r->end - r->cur < (ptrdiff_t)n) { r->err = 1; *len = 0; return NULL; }
    const unsigned char *p = r->cur; r->cur += n; *len = n; return p;
}

static uint32_t utf8_decode(const unsigned char *s, size_t n, size_t *len) {
    if (!n) { *len = 0; return 0xFFFFFFFFu; }
    unsigned char c = s[0];
    if (c < 0x80) { *len = 1; return c; }
    uint32_t cp; int need;
    if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; need = 1; }
    else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; need = 2; }
    else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; need = 3; }
    else { *len = 1; return 0xFFFD; }
    if (n < (size_t)need + 1) { *len = 1; return 0xFFFD; }
    for (int i = 1; i <= need; i++) {
        unsigned char d = s[i];
        if ((d & 0xC0) != 0x80) { *len = 1; return 0xFFFD; }
        cp = (cp << 6) | (d & 0x3F);
    }
    if ((need == 1 && cp < 0x80) || (need == 2 && cp < 0x800) ||
        (need == 3 && cp < 0x10000) || cp > 0x10FFFF ||
        (cp >= 0xD800 && cp <= 0xDFFF)) {
        *len = 1; return 0xFFFD;
    }
    *len = (size_t)need + 1;
    return cp;
}

static size_t utf8_encode(uint32_t cp, unsigned char *out) {
    if (cp < 0x80) { out[0] = (unsigned char)cp; return 1; }
    if (cp < 0x800) {
        out[0] = (unsigned char)(0xC0 | (cp >> 6));
        out[1] = (unsigned char)(0x80 | (cp & 0x3F)); return 2;
    }
    if (cp < 0x10000) {
        out[0] = (unsigned char)(0xE0 | (cp >> 12));
        out[1] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (unsigned char)(0x80 | (cp & 0x3F)); return 3;
    }
    out[0] = (unsigned char)(0xF0 | (cp >> 18));
    out[1] = (unsigned char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (unsigned char)(0x80 | (cp & 0x3F)); return 4;
}

static int is_ws_cp(uint32_t cp) {
    switch (cp) {
        case 0x09: case 0x0A: case 0x0B: case 0x0C: case 0x0D: case 0x20:
        case 0x85: case 0xA0: case 0x1680: case 0x2028: case 0x2029:
        case 0x202F: case 0x205F: case 0x3000: return 1;
        default: return (cp >= 0x2000 && cp <= 0x200A);
    }
}
static int is_crlf_cp(uint32_t cp) { return cp == 0x0D || cp == 0x0A; }

/* ================= unicode tables ================= */
typedef struct { uint32_t n; const uint32_t *ranges; } UTable;
static int in_table(const UTable *t, uint32_t cp) {
    uint32_t lo = 0, hi = t->n;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        uint32_t a = t->ranges[mid * 2], b = t->ranges[mid * 2 + 1];
        if (cp < a) hi = mid;
        else if (cp > b) lo = mid + 1;
        else return 1;
    }
    return 0;
}

/* ================= byte-string map ================= */
typedef struct {
    uint64_t hash; uint32_t off, len, val; uint8_t used;
} StrEnt;
typedef struct {
    StrEnt *ents; size_t cap, n;
    unsigned char *pool; size_t pool_len, pool_cap;
} StrMap;

static uint64_t fnv1a(const unsigned char *p, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}
static void sm_init(StrMap *m, size_t hint) {
    size_t cap = 16; while (cap < hint * 2) cap <<= 1;
    m->ents = calloc(cap, sizeof(StrEnt)); m->cap = cap; m->n = 0;
    m->pool = NULL; m->pool_len = m->pool_cap = 0;
}
static void sm_free(StrMap *m) { free(m->ents); free(m->pool); memset(m, 0, sizeof *m); }
static const unsigned char *sm_str(const StrMap *m, uint32_t id,
                                   uint32_t *len) {
    /* id == insertion order; we must find entry by val. We keep a side
       index: sym_ids are dense, store (off,len) arrays built after load.
       Fallback: linear search is too slow; instead we maintain
       id->(off,len) via the ents scan ONCE at finalize. See sym_off/sym_len
       arrays in FtTokenizer. This helper is unused. */
    (void)m; (void)id; (void)len; return NULL;
}

static uint32_t sm_pool_add(StrMap *m, const unsigned char *p, uint32_t n) {
    if (m->pool_len + n + 1 > m->pool_cap) {
        size_t nc = m->pool_cap ? m->pool_cap * 2 : 1 << 20;
        while (nc < m->pool_len + n + 1) nc *= 2;
        m->pool = realloc(m->pool, nc); m->pool_cap = nc;
    }
    uint32_t off = (uint32_t)m->pool_len;
    memcpy(m->pool + off, p, n); m->pool[off + n] = 0;
    m->pool_len += n + 1;
    return off;
}
static size_t sm_slot(StrMap *m, const unsigned char *key, uint32_t klen,
                      uint64_t kh, int *found, uint32_t *val) {
    size_t mask = m->cap - 1, i = (size_t)(kh & mask);
    while (m->ents[i].used) {
        StrEnt *e = &m->ents[i];
        if (e->hash == kh && e->len == klen &&
            memcmp(m->pool + e->off, key, klen) == 0) {
            *found = 1; *val = e->val; return i;
        }
        i = (i + 1) & mask;
    }
    *found = 0; *val = UINT32_MAX; return i;
}
static void sm_grow(StrMap *m) {
    size_t nc = m->cap * 2, mask = nc - 1;
    StrEnt *ne = calloc(nc, sizeof(StrEnt));
    for (size_t i = 0; i < m->cap; i++) {
        StrEnt *e = &m->ents[i];
        if (!e->used) continue;
        size_t j = (size_t)(e->hash & mask);
        while (ne[j].used) j = (j + 1) & mask;
        ne[j] = *e;
    }
    free(m->ents); m->ents = ne; m->cap = nc;
}
static uint32_t sm_intern(StrMap *m, const unsigned char *key, uint32_t klen) {
    uint64_t h = fnv1a(key, klen);
    int f; uint32_t v;
    size_t s = sm_slot(m, key, klen, h, &f, &v);
    if (f) return v;
    if ((m->n + 1) * 10 >= m->cap * 7) { sm_grow(m); s = sm_slot(m, key, klen, h, &f, &v); }
    StrEnt *e = &m->ents[s];
    e->used = 1; e->hash = h; e->len = klen;
    e->off = sm_pool_add(m, key, klen);
    e->val = (uint32_t)m->n; m->n++;
    return e->val;
}
static int sm_find(const StrMap *m, const unsigned char *key, uint32_t klen,
                   uint32_t *val) {
    StrMap *mm = (StrMap *)m;
    uint64_t h = fnv1a(key, klen);
    int f; uint32_t v;
    sm_slot(mm, key, klen, h, &f, &v);
    if (f) { *val = v; return 1; }
    return 0;
}

/* ================= u64 map (merge pairs) ================= */
typedef struct { uint64_t *keys; uint32_t *vals; uint8_t *used; size_t cap, n; } U64Map;
static void um_init(U64Map *m, size_t hint) {
    size_t cap = 16; while (cap < hint * 2) cap <<= 1;
    m->keys = malloc(cap * 8); m->vals = malloc(cap * 4); m->used = calloc(cap, 1);
    m->cap = cap; m->n = 0;
}
static void um_free(U64Map *m) { free(m->keys); free(m->vals); free(m->used); memset(m,0,sizeof *m); }
static uint64_t mhash(uint64_t k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL; k ^= k >> 33; return k;
}
static void um_put(U64Map *m, uint64_t key, uint32_t val) {
    if ((m->n + 1) * 10 >= m->cap * 7) {
        size_t nc = m->cap * 2, mask = nc - 1, oc = m->cap;
        uint64_t *ok = m->keys; uint32_t *ov = m->vals; uint8_t *ou = m->used;
        m->keys = malloc(nc * 8); m->vals = malloc(nc * 4); m->used = calloc(nc, 1);
        m->cap = nc;
        for (size_t i = 0; i < oc; i++) if (ou[i]) {
            size_t j = (size_t)(mhash(ok[i]) & mask);
            while (m->used[j]) j = (j + 1) & mask;
            m->keys[j] = ok[i]; m->vals[j] = ov[i]; m->used[j] = 1;
        }
        free(ok); free(ov); free(ou);
    }
    size_t mask = m->cap - 1, i = (size_t)(mhash(key) & mask);
    while (m->used[i]) {
        if (m->keys[i] == key) { m->vals[i] = val; return; }
        i = (i + 1) & mask;
    }
    m->used[i] = 1; m->keys[i] = key; m->vals[i] = val; m->n++;
}
static int um_get(const U64Map *m, uint64_t key, uint32_t *val) {
    size_t mask = m->cap - 1, i = (size_t)(mhash(key) & mask);
    while (m->used[i]) {
        if (m->keys[i] == key) { *val = m->vals[i]; return 1; }
        i = (i + 1) & mask;
    }
    return 0;
}

/* ================= charsmap (darts double-array) ================= */
typedef struct {
    const uint32_t *units; size_t n_units;         /* malloc'd aligned copy */
    const unsigned char *norm; size_t norm_len; /* into file bytes */
} Charsmap;
static inline uint32_t du_label(uint32_t u) { return u & (0x80000000u | 0xFFu); }
static inline int du_has_leaf(uint32_t u) { return (int)((u >> 8) & 1u); }
static inline uint32_t du_offset(uint32_t u) { return (u >> 10) << ((u & (1u << 9)) >> 6); }
static inline uint32_t du_value(uint32_t u) { return u & 0x7FFFFFFFu; }


/* ================= unigram trie ================= */
typedef struct {
    int32_t first_child;   /* node index or -1 */
    int32_t next_sib;      /* sibling node index or -1 */
    uint8_t byte;
    int32_t tok_id;        /* >=0 if terminal */
    float score;
} UNode;
typedef struct { UNode *nodes; uint32_t n, cap; } UTRIE;

/* ---- unigram trie ops ---- */
static void ut_init(UTRIE *t) { t->nodes = NULL; t->n = t->cap = 0; }
static void ut_free(UTRIE *t) { free(t->nodes); memset(t, 0, sizeof *t); }
static uint32_t ut_node(UTRIE *t) {
    if (t->n == t->cap) {
        t->cap = t->cap ? t->cap * 2 : 1024;
        t->nodes = realloc(t->nodes, t->cap * sizeof(UNode));
    }
    UNode *u = &t->nodes[t->n];
    u->first_child = -1; u->next_sib = -1; u->byte = 0;
    u->tok_id = -1; u->score = 0.f;
    return t->n++;
}
/* find child of `parent` with byte b, or -1 */
static int32_t ut_find_child(const UTRIE *t, int32_t parent, uint8_t b) {
    for (int32_t c = t->nodes[parent].first_child; c >= 0;
         c = t->nodes[c].next_sib)
        if (t->nodes[c].byte == b) return c;
    return -1;
}
static void ut_insert(UTRIE *t, const unsigned char *key, uint32_t klen,
                      int32_t tok_id, float score) {
    uint32_t cur = 0; /* root */
    for (uint32_t i = 0; i < klen; i++) {
        int32_t ch = ut_find_child(t, (int32_t)cur, key[i]);
        if (ch < 0) {
            uint32_t nn = ut_node(t);
            t->nodes[nn].byte = key[i];
            t->nodes[nn].next_sib = t->nodes[cur].first_child;
            t->nodes[cur].first_child = (int32_t)nn;
            ch = (int32_t)nn;
        }
        cur = (uint32_t)ch;
    }
    t->nodes[cur].tok_id = tok_id;
    t->nodes[cur].score = score;
}

/* ================= model ================= */
typedef struct {
    uint32_t id;
    const unsigned char *bytes;   /* raw content (into file) */
    uint32_t len;
    uint32_t flags;               /* AF_* bits */
    unsigned char *norm;          /* normalized=true: normalized pattern */
    uint32_t norm_len;
} AddedTok;
typedef struct {
    unsigned char *from, *to;
    uint32_t flen, tlen;
} ReplaceOp;

struct FtTokenizer {
    unsigned char *file; size_t file_len;

    uint32_t model_type, flags;
    int32_t unk_id;
    int ws_split;

    UTable tab_L, tab_M, tab_N;
    UTable tab_w[5];              /* Alphabetic,M,Nd,Pc,Join_Control */

    /* grapheme cluster break + InCB + ExtPict (present iff charsmap) */
    UTable tab_gcb[14];           /* Control,CR,LF,Extend,ZWJ,RI,Prepend,
                                     SpacingMark,L,V,T,LV,LVT,ExtPict */
    UTable tab_InCB[3];           /* Consonant,Linker,Extend */

    /* NFC */
    uint32_t *nfc_dec_cp, *nfc_dec_off, *nfc_dec_len; uint32_t n_nfc_dec;
    uint32_t *nfc_dec_pool; uint32_t n_nfc_pool;
    uint32_t *nfc_ccc_cp, *nfc_ccc_val; uint32_t n_nfc_ccc;
    uint32_t *nfc_cmp;            /* triples a,b,result */ uint32_t n_nfc_cmp;

    Charsmap cmap;
    unsigned char *cmap_units;      /* aligned copy, freed */
    unsigned char *prepend; uint32_t prepend_len;
    ReplaceOp *replaces; uint32_t n_replaces;
    AddedTok *added; uint32_t n_added;

    /* BPE */
    StrMap syms;
    uint32_t *sym_tok;       /* sym id -> token id or UINT32_MAX */
    uint8_t  *sym_frozen;
    uint32_t *sym_off, *sym_len; /* sym id -> string (into syms.pool) */
    U64Map merges;           /* (a<<32|b) -> merge index */
    uint32_t *merge_res;     /* merge index -> result sym id */
    uint32_t n_syms, n_merges;
    uint32_t byte_sym[256];  /* bytelevel: byte -> sym id or UNKNOWN */
    uint32_t fb_sym[256];    /* byte_fallback: byte -> "<0xHH>" sym id */
    int has_fb;

    /* Unigram */
    UTRIE trie;
    StrMap pieces;           /* piece bytes -> piece index (for byte_fb) */
    int32_t *piece_tok;      /* piece index -> tok id */
    float    *piece_score;
    float     min_score;
    uint32_t n_pieces;
    int32_t byte_fb_id[256];
    float    byte_fb_score[256];
    uint32_t vocab_size;
};

#define FT_UNKNOWN 0xFFFFFFFFu

/* GPT-2 bytes_to_unicode: byte -> unicode char (as UTF-8 string) */
static void byte_char_bytes(int b, unsigned char out[4], uint32_t *n) {
    static const int printable[256] = {
        /* computed once below via function */
    };
    (void)printable;
    int is_print = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) ||
                   (b >= 174 && b <= 255);
    uint32_t cp;
    if (is_print) cp = (uint32_t)b;
    else {
        /* count non-printable bytes below b */
        int cnt = 0;
        for (int i = 0; i < b; i++) {
            int p = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) ||
                    (i >= 174 && i <= 255);
            if (!p) cnt++;
        }
        cp = 256u + (uint32_t)cnt;
    }
    *n = (uint32_t)utf8_encode(cp, out);
}

/* ================= loader ================= */
static int read_u32s(Reader *r, uint32_t **out, uint32_t n) {
    uint32_t *b = malloc((size_t)n * 4);
    if (!b) return -1;
    for (uint32_t i = 0; i < n; i++) b[i] = r_u32(r);
    if (r->err) { free(b); return -1; }
    *out = b; return 0;
}

static int read_ranges(Reader *r, UTable *t) {
    t->n = r_u32(r);
    if (r->err || t->n > (1u << 22)) return -1;
    return read_u32s(r, (uint32_t **)&t->ranges, t->n * 2);
}

static int load_header(FtTokenizer *tk, Reader *r) {
    tk->model_type = r_u32(r);
    tk->flags = r_u32(r);
    tk->unk_id = (int32_t)r_u32(r);
    tk->ws_split = (int)r_u32(r);
    if (r->err || tk->model_type > MODEL_UNIGRAM) return -1;
    UTable *tabs[3] = { &tk->tab_L, &tk->tab_M, &tk->tab_N };
    for (int i = 0; i < 3; i++)
        if (read_ranges(r, tabs[i])) return -1;
    /* word-char tables (\w for single_word added tokens) */
    for (int i = 0; i < 5; i++)
        if (read_ranges(r, &tk->tab_w[i])) return -1;
    /* NFC tables */
    tk->n_nfc_dec = r_u32(r);
    if (r->err || tk->n_nfc_dec > (1u << 20)) return -1;
    if (tk->n_nfc_dec) {
        tk->nfc_dec_cp = malloc(tk->n_nfc_dec * 4);
        tk->nfc_dec_off = malloc(tk->n_nfc_dec * 4);
        tk->nfc_dec_len = malloc(tk->n_nfc_dec * 4);
        uint32_t pool_n = 0;
        /* first pass would need two reads; entries are cp,len,cps...
           we must buffer: read all into temp then split */
        /* entries: [cp][len][cps x len] repeated; pool total unknown.
           Read cp+len pairs first is impossible (stream). Instead read
           into a staging buffer. */
        /* Simpler: file layout is sequential; we read cp, len, then len
           cps appending to a growable pool. */
        uint32_t pcap = 1 << 16, pn = 0;
        tk->nfc_dec_pool = malloc(pcap * 4);
        for (uint32_t i = 0; i < tk->n_nfc_dec; i++) {
            if (r->end - r->cur < 8) { r->err = 1; return -1; }
            tk->nfc_dec_cp[i] = r_u32(r);
            tk->nfc_dec_len[i] = r_u32(r);
            uint32_t L = tk->nfc_dec_len[i];
            if (L > 64 || r->end - r->cur < (ptrdiff_t)(L * 4)) { r->err = 1; return -1; }
            if (pn + L > pcap) {
                while (pn + L > pcap) pcap *= 2;
                tk->nfc_dec_pool = realloc(tk->nfc_dec_pool, pcap * 4);
            }
            tk->nfc_dec_off[i] = pn;
            for (uint32_t j = 0; j < L; j++) tk->nfc_dec_pool[pn++] = r_u32(r);
        }
        tk->n_nfc_pool = pn;
        pool_n = pn; (void)pool_n;
    }
    tk->n_nfc_ccc = r_u32(r);
    if (r->err || tk->n_nfc_ccc > (1u << 20)) return -1;
    if (tk->n_nfc_ccc) {
        tk->nfc_ccc_cp = malloc(tk->n_nfc_ccc * 4);
        tk->nfc_ccc_val = malloc(tk->n_nfc_ccc * 4);
        for (uint32_t i = 0; i < tk->n_nfc_ccc; i++) {
            tk->nfc_ccc_cp[i] = r_u32(r);
            tk->nfc_ccc_val[i] = r_u32(r);
            /* ccc indexes a 256-bucket counting sort in NFC reorder; a
               corrupt .ftok value must not reach it. */
            if (tk->nfc_ccc_val[i] > 255) return -1;
        }
        if (r->err) return -1;
    }
    tk->n_nfc_cmp = r_u32(r);
    if (r->err || tk->n_nfc_cmp > (1u << 22)) return -1;
    if (tk->n_nfc_cmp) {
        tk->nfc_cmp = malloc(tk->n_nfc_cmp * 12);
        if (read_u32s(r, &tk->nfc_cmp, tk->n_nfc_cmp * 3)) return -1;
    }
    /* charsmap */
    uint32_t cn = r_u32(r);
    if (r->err) return -1;
    if (cn) {
        if (r->end - r->cur < (ptrdiff_t)cn || cn < 4) return -1;
        const unsigned char *cb = r->cur; r->cur += cn;
        uint32_t tsize = rd32(cb);
        if (tsize >= cn - 4 || tsize < 1024 || (tsize & 0x3FF)) return -1;
        tk->cmap.n_units = tsize / 4;
        tk->cmap_units = aligned_alloc(64, (tk->cmap.n_units * 4 + 63) & ~63ull);
        if (!tk->cmap_units) return -1;
        memcpy(tk->cmap_units, cb + 4, tk->cmap.n_units * 4);
        tk->cmap.units = (const uint32_t *)(const void *)tk->cmap_units;
        tk->cmap.norm = cb + 4 + tsize;
        tk->cmap.norm_len = cn - 4 - tsize;
        /* 14 GCB tables + 3 InCB tables follow the charsmap blob */
        UTable *gt[17] = {
            &tk->tab_gcb[0], &tk->tab_gcb[1], &tk->tab_gcb[2],
            &tk->tab_gcb[3], &tk->tab_gcb[4], &tk->tab_gcb[5],
            &tk->tab_gcb[6], &tk->tab_gcb[7], &tk->tab_gcb[8],
            &tk->tab_gcb[9], &tk->tab_gcb[10], &tk->tab_gcb[11],
            &tk->tab_gcb[12], &tk->tab_gcb[13],
            &tk->tab_InCB[0], &tk->tab_InCB[1], &tk->tab_InCB[2],
        };
        for (int i = 0; i < 17; i++)
            if (read_ranges(r, gt[i])) return -1;
    }
    /* prepend */
    uint32_t n; const unsigned char *p = r_str(r, &n);
    if (r->err) return -1;
    tk->prepend = malloc(n ? n : 1);
    memcpy(tk->prepend, p, n); tk->prepend_len = n;
    /* replaces */
    tk->n_replaces = r_u32(r);
    if (r->err || tk->n_replaces > 64) return -1;
    tk->replaces = calloc(tk->n_replaces, sizeof(ReplaceOp));
    for (uint32_t i = 0; i < tk->n_replaces; i++) {
        uint32_t fl, tl;
        const unsigned char *fb = r_str(r, &fl);
        const unsigned char *tb = r_str(r, &tl);
        if (r->err) return -1;
        tk->replaces[i].from = malloc(fl ? fl : 1);
        tk->replaces[i].to = malloc(tl ? tl : 1);
        memcpy(tk->replaces[i].from, fb, fl);
        memcpy(tk->replaces[i].to, tb, tl);
        tk->replaces[i].flen = fl; tk->replaces[i].tlen = tl;
    }
    /* added tokens */
    tk->n_added = r_u32(r);
    if (r->err || tk->n_added > 4096) return -1;
    tk->added = calloc(tk->n_added, sizeof(AddedTok));
    /* sort by length desc for longest-match; keep stable by id order */
    for (uint32_t i = 0; i < tk->n_added; i++) {
        tk->added[i].id = r_u32(r);
        uint32_t al; const unsigned char *ab = r_str(r, &al);
        uint8_t sp = 0;
        if (r->end - r->cur < 1) { r->err = 1; return -1; }
        sp = *r->cur++;
        if (r->err) return -1;
        tk->added[i].bytes = ab; /* into file buffer */
        tk->added[i].len = al;
        tk->added[i].flags = sp;
    }
    /* sort added tokens by descending length (simple insertion; n small) */
    for (uint32_t i = 1; i < tk->n_added; i++) {
        AddedTok tmp = tk->added[i];
        int32_t j = (int32_t)i - 1;
        while (j >= 0 && tk->added[j].len < tmp.len) {
            tk->added[j + 1] = tk->added[j]; j--;
        }
        tk->added[j + 1] = tmp;
    }
    return 0;
}

/* ================= BPE loader ================= */
static int load_bpe(FtTokenizer *tk, Reader *r) {
    uint32_t nv = r_u32(r);
    if (r->err || nv > (1u << 24)) return -1;
    sm_init(&tk->syms, nv * 2 + 4096);
    um_init(&tk->merges, nv + 1024);

    /* vocab pairs: sym id -> token id, applied after all interns */
    uint32_t *vp_sid = malloc(nv * 4), *vp_tid = malloc(nv * 4);
    if (!vp_sid || !vp_tid) { free(vp_sid); free(vp_tid); return -1; }
    for (uint32_t i = 0; i < nv; i++) {
        if (r->end - r->cur < 8) { r->err = 1; break; }
        uint32_t tid = r_u32(r);
        r->cur += 4; /* f32 score unused for BPE */
        uint32_t sl; const unsigned char *p = r_str(r, &sl);
        if (r->err) break;
        vp_sid[i] = sm_intern(&tk->syms, p, sl);
        vp_tid[i] = tid;
    }
    if (r->err) { free(vp_sid); free(vp_tid); return -1; }
    tk->vocab_size = nv;

    uint32_t nm = r_u32(r);
    if (r->err || nm > (1u << 24)) { free(vp_sid); free(vp_tid); return -1; }
    tk->n_merges = nm;
    tk->merge_res = malloc((size_t)nm * 4);
    if (!tk->merge_res) { free(vp_sid); free(vp_tid); return -1; }
    for (uint32_t i = 0; i < nm; i++) {
        uint32_t al, bl;
        const unsigned char *a = r_str(r, &al);
        const unsigned char *b = r_str(r, &bl);
        if (r->err) { free(vp_sid); free(vp_tid); return -1; }
        uint32_t sa = sm_intern(&tk->syms, a, al);
        uint32_t sb = sm_intern(&tk->syms, b, bl);
        /* result string = concat */
        unsigned char *cat = malloc(al + bl);
        memcpy(cat, a, al); memcpy(cat + al, b, bl);
        uint32_t sr = sm_intern(&tk->syms, cat, al + bl);
        free(cat);
        um_put(&tk->merges, ((uint64_t)sa << 32) | sb, i);
        tk->merge_res[i] = sr;
    }

    /* finalize sym arrays */
    tk->n_syms = tk->syms.n;
    tk->sym_tok = malloc(tk->n_syms * 4);
    tk->sym_frozen = calloc(tk->n_syms, 1);
    if (!tk->sym_tok || !tk->sym_frozen) { free(vp_sid); free(vp_tid); return -1; }
    for (uint32_t i = 0; i < tk->n_syms; i++) tk->sym_tok[i] = UINT32_MAX;
    for (uint32_t i = 0; i < nv; i++) tk->sym_tok[vp_sid[i]] = vp_tid[i];
    free(vp_sid); free(vp_tid);

    /* mark byte-fallback symbols "<0xHH>" frozen; build fb_sym map */
    for (int b = 0; b < 256; b++) {
        char tmp[8];
        snprintf(tmp, sizeof tmp, "<0x%02X>", b);
        uint32_t sid;
        if (sm_find(&tk->syms, (const unsigned char *)tmp, 6, &sid)) {
            tk->fb_sym[b] = sid;
            tk->sym_frozen[sid] = 1;
        } else {
            /* try lowercase hex just in case */
            snprintf(tmp, sizeof tmp, "<0x%02x>", b);
            if (sm_find(&tk->syms, (const unsigned char *)tmp, 6, &sid)) {
                tk->fb_sym[b] = sid;
                tk->sym_frozen[sid] = 1;
            } else tk->fb_sym[b] = FT_UNKNOWN;
        }
    }
    tk->has_fb = (tk->flags & FLAG_BYTE_FALLBACK) != 0;

    /* bytelevel byte -> sym */
    if (tk->flags & FLAG_BYTE_LEVEL) {
        for (int b = 0; b < 256; b++) {
            unsigned char cb[4]; uint32_t cn;
            byte_char_bytes(b, cb, &cn);
            uint32_t sid;
            if (sm_find(&tk->syms, cb, cn, &sid)) tk->byte_sym[b] = sid;
            else tk->byte_sym[b] = FT_UNKNOWN;
        }
    }
    return 0;
}

/* ================= Unigram loader ================= */
static int load_unigram(FtTokenizer *tk, Reader *r) {
    ut_init(&tk->trie);
    ut_node(&tk->trie); /* node 0 = root */
    sm_init(&tk->pieces, 1024);
    uint32_t nv = r_u32(r);
    if (r->err || nv > (1u << 24)) return -1;
    tk->vocab_size = nv;
    tk->n_pieces = nv;
    tk->piece_tok = malloc(nv * 4);
    tk->piece_score = malloc(nv * 4);
    if (!tk->piece_tok || !tk->piece_score) return -1;
    tk->min_score = 0.f;
    for (uint32_t i = 0; i < nv; i++) {
        if (r->end - r->cur < 12) { r->err = 1; return -1; }
        uint32_t tid = r_u32(r);
        float score;
        memcpy(&score, r->cur, 4); r->cur += 4;
        uint32_t sl; const unsigned char *p = r_str(r, &sl);
        if (r->err) return -1;
        tk->piece_tok[i] = (int32_t)tid;
        tk->piece_score[i] = score;
        if (i == 0 || score < tk->min_score) tk->min_score = score;
        uint32_t pidx;
        if (!sm_find(&tk->pieces, p, sl, &pidx)) {
            pidx = tk->pieces.n;
            sm_intern(&tk->pieces, p, sl);
        }
        ut_insert(&tk->trie, p, sl, (int32_t)tid, score);
        (void)pidx;
    }
    /* byte fallback pieces "<0xHH>" */
    for (int b = 0; b < 256; b++) {
        char tmp[8];
        snprintf(tmp, sizeof tmp, "<0x%02X>", b);
        uint32_t pidx;
        tk->byte_fb_id[b] = -1;
        tk->byte_fb_score[b] = -1e30f;
        if (sm_find(&tk->pieces, (const unsigned char *)tmp, 6, &pidx)) {
            /* recover tok id + score: pieces map val = insertion idx which
               equals file order i; piece_tok/piece_score indexed by i */
            tk->byte_fb_id[b] = tk->piece_tok[pidx];
            tk->byte_fb_score[b] = tk->piece_score[pidx];
        } else {
            snprintf(tmp, sizeof tmp, "<0x%02x>", b);
            if (sm_find(&tk->pieces, (const unsigned char *)tmp, 6, &pidx)) {
                tk->byte_fb_id[b] = tk->piece_tok[pidx];
                tk->byte_fb_score[b] = tk->piece_score[pidx];
            }
        }
    }
    return 0;
}

/* ================= top-level load ================= */
static unsigned char *normalize_seg(const FtTokenizer *tk,
                                    const unsigned char *in, size_t n,
                                    size_t *out_n);

FtTokenizer *ft_load_mem(const void *data, size_t len) {
    const unsigned char *buf = (const unsigned char *)data;
    if (len < 32 || rd32(buf) != FT_MAGIC || rd32(buf + 4) != FT_VERSION)
        return NULL;
    FtTokenizer *tk = calloc(1, sizeof(FtTokenizer));
    if (!tk) return NULL;
    tk->file = malloc(len);
    if (!tk->file) { free(tk); return NULL; }
    memcpy(tk->file, buf, len);
    tk->file_len = len;
    for (int b = 0; b < 256; b++) { tk->fb_sym[b] = FT_UNKNOWN; tk->byte_sym[b] = FT_UNKNOWN; }
    for (int b = 0; b < 256; b++) { tk->byte_fb_id[b] = -1; tk->byte_fb_score[b] = -1e30f; }

    /* all string pointers must reference the persistent tk->file copy,
       not the caller's buffer */
    Reader r = { tk->file, tk->file + len, 0 };
    r.cur += 8;
    if (load_header(tk, &r)) goto fail;
    if (tk->model_type == MODEL_BPE) {
        if (load_bpe(tk, &r)) goto fail;
    } else {
        if (load_unigram(tk, &r)) goto fail;
    }
    if (r.err) goto fail;
    /* normalized=true added tokens: pattern = normalize(content) */
    for (uint32_t i = 0; i < tk->n_added; i++) {
        AddedTok *a = &tk->added[i];
        if (!(a->flags & AF_NORMALIZED)) continue;
        { size_t nl; a->norm = normalize_seg(tk, a->bytes, a->len, &nl); a->norm_len = (uint32_t)nl; }
        if (!a->norm) goto fail;
    }
    return tk;
fail:
    ft_free(tk);
    return NULL;
}

FtTokenizer *ft_load_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END)) { fclose(f); return NULL; }
    long n = ftell(f);
    if (n <= 0 || fseek(f, 0, SEEK_SET)) { fclose(f); return NULL; }
    void *buf = malloc((size_t)n);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    fclose(f);
    FtTokenizer *tk = ft_load_mem(buf, (size_t)n);
    free(buf);
    return tk;
}

void ft_free(FtTokenizer *tk) {
    if (!tk) return;
    free(tk->file);
    free((void *)tk->tab_L.ranges);
    free((void *)tk->tab_M.ranges);
    free((void *)tk->tab_N.ranges);
    for (int i = 0; i < 5; i++) free((void *)tk->tab_w[i].ranges);
    for (int i = 0; i < 14; i++) free((void *)tk->tab_gcb[i].ranges);
    for (int i = 0; i < 3; i++) free((void *)tk->tab_InCB[i].ranges);
    free(tk->nfc_dec_cp); free(tk->nfc_dec_off); free(tk->nfc_dec_len);
    free(tk->nfc_dec_pool);
    free(tk->nfc_ccc_cp); free(tk->nfc_ccc_val);
    free(tk->nfc_cmp);
    free(tk->cmap_units);
    free(tk->prepend);
    if (tk->replaces) {
        for (uint32_t i = 0; i < tk->n_replaces; i++) {
            free(tk->replaces[i].from); free(tk->replaces[i].to);
        }
        free(tk->replaces);
    }
    if (tk->added) {
        for (uint32_t i = 0; i < tk->n_added; i++) free(tk->added[i].norm);
        free(tk->added);
    }
    if (tk->model_type == MODEL_BPE) {
        sm_free(&tk->syms);
        um_free(&tk->merges);
        free(tk->sym_tok); free(tk->sym_frozen);
        free(tk->sym_off); free(tk->sym_len);
        free(tk->merge_res);
    } else {
        ut_free(&tk->trie);
        sm_free(&tk->pieces);
        free(tk->piece_tok); free(tk->piece_score);
    }
    free(tk);
}

int ft_model_type(const FtTokenizer *tk) { return (int)tk->model_type; }
size_t ft_vocab_size(const FtTokenizer *tk) { return tk->vocab_size; }

static int g_threads = 0;
void ft_set_threads(int n) { g_threads = n; }
int ft_threads(void) { return g_threads; }

/* ================= normalization ================= */
typedef struct { uint32_t cp; uint32_t off; } CpEnt;
static uint32_t decode_cps(const unsigned char *s, size_t n, CpEnt *out);
/* grapheme cluster break classes */
enum {
    GCB_OTHER, GCB_CONTROL, GCB_CR, GCB_LF, GCB_EXTEND, GCB_ZWJ,
    GCB_RI, GCB_PREPEND, GCB_SPACINGMARK, GCB_L, GCB_V, GCB_T,
    GCB_LV, GCB_LVT
};
static int gcb_of(const FtTokenizer *tk, uint32_t cp) {
    static const int idx[11] = {0,1,2,3,4,5,6,7,8,9,10};
    /* tab_gcb order: Control,CR,LF,Extend,ZWJ,RI,Prepend,SpacingMark,L,V,T */
    /* LV/LVT handled via Hangul formula; ExtPict is tab_gcb[13] */
    (void)idx;
    if (cp >= 0xAC00 && cp <= 0xD7A3) {
        uint32_t s = cp - 0xAC00, t = s % 28;
        return t ? GCB_LVT : GCB_LV;
    }
    static const struct { int cls; int slot; } map[] = {
        {GCB_CONTROL,0},{GCB_CR,1},{GCB_LF,2},{GCB_EXTEND,3},{GCB_ZWJ,4},
        {GCB_RI,5},{GCB_PREPEND,6},{GCB_SPACINGMARK,7},{GCB_L,8},
        {GCB_V,9},{GCB_T,10},
    };
    for (uint32_t i = 0; i < sizeof(map)/sizeof(map[0]); i++)
        if (in_table(&tk->tab_gcb[map[i].slot], cp)) return map[i].cls;
    return GCB_OTHER;
}
static int incb_of(const FtTokenizer *tk, uint32_t cp) {
    if (in_table(&tk->tab_InCB[0], cp)) return 1; /* Consonant */
    if (in_table(&tk->tab_InCB[1], cp)) return 2; /* Linker */
    if (in_table(&tk->tab_InCB[2], cp)) return 3; /* Extend */
    return 0;
}
static int extpict(const FtTokenizer *tk, uint32_t cp) {
    return in_table(&tk->tab_gcb[13], cp);
}

/* Does a grapheme break occur BEFORE cps[j] (j>=1)? UAX #29 subset:
   GB3-GB13, GB999. prev = cps[j-1]. */
static int gcb_break(const FtTokenizer *tk, const uint32_t *cps,
                     const uint32_t *offs, uint32_t j, uint32_t n,
                     const int *cls, const int *incb) {
    (void)offs; (void)n;
    uint32_t b = cps[j];
    int ca = cls[j-1], cb = cls[j];
    /* GB3: CR x LF */
    if (ca == GCB_CR && cb == GCB_LF) return 0;
    /* GB4/GB5: break after/before Control, CR, LF */
    if (ca == GCB_CONTROL || ca == GCB_CR || ca == GCB_LF) return 1;
    if (cb == GCB_CONTROL || cb == GCB_CR || cb == GCB_LF) return 1;
    /* GB6: L x (L|V|LV|LVT) */
    if (ca == GCB_L && (cb==GCB_L||cb==GCB_V||cb==GCB_LV||cb==GCB_LVT)) return 0;
    /* GB7: (LV|V) x (V|T) */
    if ((ca==GCB_LV||ca==GCB_V) && (cb==GCB_V||cb==GCB_T)) return 0;
    /* GB8: (LVT|T) x T */
    if ((ca==GCB_LVT||ca==GCB_T) && cb==GCB_T) return 0;
    /* GB9: x (Extend|ZWJ) */
    if (cb == GCB_EXTEND || cb == GCB_ZWJ) return 0;
    /* GB9a: x SpacingMark */
    if (cb == GCB_SPACINGMARK) return 0;
    /* GB9b: Prepend x */
    if (ca == GCB_PREPEND) return 0;
    /* GB9c: Consonant [Linker Extend]* Linker [Linker Extend]* x Consonant */
    if (incb[j] == 1 && incb[j-1] != 0) {
        /* scan back over InCB Extend/Linker */
        int k = (int)j - 1, saw_linker = 0;
        while (k >= 0 && (incb[k] == 2 || incb[k] == 3)) {
            if (incb[k] == 2) saw_linker = 1;
            k--;
        }
        if (k >= 0 && incb[k] == 1 && saw_linker) return 0;
    }
    /* GB11: ExtPict Extend* ZWJ x ExtPict */
    if (extpict(tk, b) && cls[j-1] == GCB_ZWJ) {
        int k = (int)j - 2;
        while (k >= 0 && (cls[k] == GCB_EXTEND || cls[k] == GCB_ZWJ)) {
            if (cls[k] == GCB_ZWJ) break;
            k--;
        }
        if (k >= 0 && cls[k] == GCB_ZWJ) {
            int m = k - 1;
            while (m >= 0 && cls[m] == GCB_EXTEND) m--;
            if (m >= 0 && extpict(tk, cps[m])) return 0;
        }
    }
    /* GB12/13: RI x RI (even number of RI before) */
    if (ca == GCB_RI && cb == GCB_RI) {
        int k = (int)j - 2, cnt = 0;
        while (k >= 0 && cls[k] == GCB_RI) { cnt++; k -= 2; }
        /* count consecutive RI ending at j-1 */
        int run = 0; k = (int)j - 1;
        while (k >= 0 && cls[k] == GCB_RI) { run++; k--; }
        (void)cnt;
        if (run % 2 == 1) return 0;
    }
    return 1;
}

/* shortest-match charsmap lookup (HF Precompiled takes first/shortest) */
static size_t cm_match_first(const Charsmap *cm, const unsigned char *key,
                             size_t klen, const unsigned char **repl) {
    if (!cm->units) return 0;
    size_t pos = 0;
    uint32_t unit = cm->units[pos];
    pos ^= du_offset(unit);
    for (size_t i = 0; i < klen; i++) {
        pos ^= (uint32_t)key[i];
        if (pos >= cm->n_units) break;
        unit = cm->units[pos];
        if (du_label(unit) != (uint32_t)key[i]) break;
        pos ^= du_offset(unit);
        if (du_has_leaf(unit) && pos < cm->n_units) {
            uint32_t v = du_value(cm->units[pos]);
            if (v < cm->norm_len) { *repl = cm->norm + v; return i + 1; }
        }
    }
    return 0;
}

/* NFC helpers */
static int hangul_decomp(uint32_t cp, uint32_t out[3]) {
    if (cp < 0xAC00 || cp > 0xD7A3) return 0;
    uint32_t s = cp - 0xAC00;
    out[0] = 0x1100 + s / 588;
    out[1] = 0x1161 + (s % 588) / 28;
    if (s % 28) { out[2] = 0x11A7 + s % 28; return 3; }
    return 2;
}
static int hangul_compose(uint32_t a, uint32_t b) {
    /* L x V or (LV) x T or LVT x T */
    if (a >= 0x1100 && a <= 0x1112 && b >= 0x1161 && b <= 0x1175) {
        uint32_t l = a - 0x1100, v = b - 0x1161;
        return (int)(0xAC00 + l * 588 + v * 28);
    }
    if (a >= 0xAC00 && a <= 0xD7A3 && (a - 0xAC00) % 28 == 0 &&
        b >= 0x11A8 && b <= 0x11C2) {
        return (int)(a + (b - 0x11A7));
    }
    return -1;
}
static int32_t nfc_dec(const FtTokenizer *tk, uint32_t cp) {
    /* binary search nfc_dec_cp */
    uint32_t lo = 0, hi = tk->n_nfc_dec;
    while (lo < hi) {
        uint32_t m = (lo + hi) / 2;
        if (tk->nfc_dec_cp[m] < cp) lo = m + 1; else hi = m;
    }
    if (lo < tk->n_nfc_dec && tk->nfc_dec_cp[lo] == cp) return (int32_t)lo;
    return -1;
}
static uint32_t nfc_ccc(const FtTokenizer *tk, uint32_t cp) {
    uint32_t lo = 0, hi = tk->n_nfc_ccc;
    while (lo < hi) {
        uint32_t m = (lo + hi) / 2;
        if (tk->nfc_ccc_cp[m] < cp) lo = m + 1; else hi = m;
    }
    if (lo < tk->n_nfc_ccc && tk->nfc_ccc_cp[lo] == cp) return tk->nfc_ccc_val[lo];
    return 0;
}
static int32_t nfc_compose(const FtTokenizer *tk, uint32_t a, uint32_t b) {
    int32_t r = hangul_compose((int)a, (int)b);
    if (r >= 0) return r;
    /* binary search pair (a,b) in nfc_cmp triples */
    uint32_t lo = 0, hi = tk->n_nfc_cmp;
    while (lo < hi) {
        uint32_t m = (lo + hi) / 2;
        uint32_t ma = tk->nfc_cmp[m*3], mb = tk->nfc_cmp[m*3+1];
        if (ma < a || (ma == a && mb < b)) lo = m + 1; else hi = m;
    }
    if (lo < tk->n_nfc_cmp && tk->nfc_cmp[lo*3] == a &&
        tk->nfc_cmp[lo*3+1] == b)
        return (int32_t)tk->nfc_cmp[lo*3+2];
    return -1;
}

/* canonical-order + compose over a cp array (in place). returns count.
   Linear, not quadratic: marks reorder per starter-delimited run (counting
   sort for long runs, insertion for short), and composition tracks the last
   starter index plus the max ccc since it instead of rescanning. */
static uint32_t nfc_reorder_compose(const FtTokenizer *tk,
                                    uint32_t *cps, uint32_t n) {
    /* canonical ordering: stable sort by ccc inside each maximal run of
       nonzero-ccc chars (ccc==0 starters delimit runs and never move). */
    uint32_t *tmp = NULL;
    uint32_t i = 0;
    while (i < n) {
        if (!nfc_ccc(tk, cps[i])) { i++; continue; }
        uint32_t a = i;
        while (i < n && nfc_ccc(tk, cps[i])) i++;
        uint32_t len = i - a;
        if (len < 2) continue;
        if (len <= 48) {
            for (uint32_t p = a + 1; p < i; p++) {
                uint32_t c = cps[p];
                uint32_t cc = nfc_ccc(tk, c);
                uint32_t j = p;
                while (j > a && nfc_ccc(tk, cps[j-1]) > cc) {
                    cps[j] = cps[j-1]; j--;
                }
                cps[j] = c;
            }
        } else {
            /* ccc <= 240 always; counting sort is stable like the insertion
               path and O(len) instead of O(len^2) on mark-heavy runs. */
            if (!tmp) tmp = malloc(n * sizeof(uint32_t));
            if (!tmp) return 0;
            uint32_t cnt[256] = {0};
            for (uint32_t p = a; p < i; p++) cnt[nfc_ccc(tk, cps[p])]++;
            uint32_t sum = 0;
            for (int b = 0; b < 256; b++) {
                uint32_t t = cnt[b]; cnt[b] = sum; sum += t;
            }
            for (uint32_t p = a; p < i; p++) {
                uint32_t cc = nfc_ccc(tk, cps[p]);
                tmp[cnt[cc]++] = cps[p];
            }
            memcpy(cps + a, tmp, len * sizeof(uint32_t));
        }
    }
    free(tmp);
    /* composition: starter = last appended ccc==0 char; a char is blocked
       iff the max ccc of the marks since that starter is >= its own ccc
       (ccc==0 chars are never blocked, matching the reference scan which
       only tests b==0 || b>=cc over chars after the last starter — and no
       ccc==0 char can sit there by definition). Composed chars are consumed
       before append, so they never enter max_ccc. */
    if (n == 0) return 0;
    uint32_t w = 0;
    int32_t starter = -1;
    uint32_t max_ccc = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t c = cps[i];
        uint32_t cc = nfc_ccc(tk, c);
        int composed = 0;
        /* cc==0: a starter composes only with an adjacent starter — any
           intervening char blocks it (ccc(B) >= 0 always). */
        if (w != 0 && starter >= 0 && (cc ? max_ccc < cc
                                      : starter == (int32_t)w - 1)) {
            int32_t comp = nfc_compose(tk, cps[starter], c);
            if (comp >= 0) {
                cps[starter] = (uint32_t)comp;
                composed = 1;
            }
        }
        if (composed) continue;
        cps[w] = c;
        if (!cc) { starter = (int32_t)w; max_ccc = 0; }
        else if (cc > max_ccc) max_ccc = cc;
        w++;
    }
    return w;
}

/* full NFC on a UTF-8 buffer -> new malloc'd buffer */
static unsigned char *nfc_normalize(const FtTokenizer *tk,
                                    const unsigned char *in, size_t n,
                                    size_t *out_n) {
    /* decode to cps (with byte offsets not needed) */
    uint32_t *cps = malloc((n + 1) * 4);
    CpEnt *ents = malloc((n + 1) * sizeof(CpEnt));
    uint32_t m = decode_cps(in, n, ents);
    for (uint32_t i = 0; i < m; i++) cps[i] = ents[i].cp;
    /* decompose */
    uint32_t cap = m * 4 + 64, w = 0;
    uint32_t *buf = malloc(cap * 4);
    for (uint32_t i = 0; i < m; i++) {
        uint32_t hd[3];
        int hn = hangul_decomp(cps[i], hd);
        if (hn) {
            for (int k = 0; k < hn; k++) {
                if (w == cap) { cap *= 2; buf = realloc(buf, cap*4); }
                buf[w++] = hd[k];
            }
            continue;
        }
        int32_t di = nfc_dec(tk, cps[i]);
        if (di >= 0) {
            uint32_t off = tk->nfc_dec_off[di], L = tk->nfc_dec_len[di];
            for (uint32_t k = 0; k < L; k++) {
                if (w == cap) { cap *= 2; buf = realloc(buf, cap*4); }
                buf[w++] = tk->nfc_dec_pool[off + k];
            }
        } else {
            if (w == cap) { cap *= 2; buf = realloc(buf, cap*4); }
            buf[w++] = cps[i];
        }
    }
    free(cps); free(ents);
    uint32_t nw = nfc_reorder_compose(tk, buf, w);
    /* encode */
    size_t ocap = nw * 4 + 8, on = 0;
    unsigned char *out = malloc(ocap);
    for (uint32_t i = 0; i < nw; i++) {
        unsigned char enc[4];
        size_t el = utf8_encode(buf[i], enc);
        if (on + el > ocap) { ocap *= 2; out = realloc(out, ocap); }
        memcpy(out + on, enc, el); on += el;
    }
    free(buf);
    *out_n = on;
    return out;
}

/* charsmap -> prepend -> replaces, producing a new buffer. */
static unsigned char *normalize_seg(const FtTokenizer *tk,
                                    const unsigned char *in, size_t n,
                                    size_t *out_n) {
    /* stage 0: NFC */
    unsigned char *cur0 = NULL;
    const unsigned char *inb = in;
    size_t nb = n;
    if (tk->flags & FLAG_NFC) {
        cur0 = nfc_normalize(tk, in, n, &nb);
        inb = cur0;
    }
    /* stage 1: charsmap (or identity) — grapheme-aware, shortest match */
    unsigned char *tmp = NULL;
    size_t tn = 0, tcap = 0;
    if (tk->cmap.units) {
        tcap = nb * 2 + 64;
        tmp = malloc(tcap);
        /* decode whole input to cps once */
        CpEnt *ents = malloc((nb + 1) * sizeof(CpEnt));
        uint32_t m = decode_cps(inb, nb, ents);
        uint32_t *cps = malloc(m * 4);
        int *cls = malloc(m * sizeof(int));
        int *incb = malloc(m * sizeof(int));
        for (uint32_t i = 0; i < m; i++) {
            cps[i] = ents[i].cp;
            cls[i] = gcb_of(tk, cps[i]);
            incb[i] = incb_of(tk, cps[i]);
        }
        size_t gi = 0; /* grapheme start cp index */
        for (uint32_t i = 1; i <= m; i++) {
            if (i < m && !gcb_break(tk, cps, NULL, i, m, cls, incb))
                continue;
            /* grapheme = cps[gi..i); byte range [ents[gi].off, next-off) */
            size_t goff = ents[gi].off;
            size_t gend = (i < m) ? ents[i].off : nb;
            size_t glen = gend - goff;
            const unsigned char *g = inb + goff;
            const unsigned char *repl = NULL;
            int whole_hit = 0;
            if (glen < 6) {
                size_t ml = cm_match_first(&tk->cmap, g, glen, &repl);
                if (ml) {
                    whole_hit = 1;
                    size_t rl = strlen((const char *)repl);
                    if (tn + rl > tcap) { tcap *= 2; tmp = realloc(tmp, tcap); }
                    memcpy(tmp + tn, repl, rl); tn += rl;
                }
            }
            if (whole_hit) { gi = i; continue; }
            /* no whole-grapheme match (or len>=6): per-char transform,
               exactly like spm_precompiled normalize_string */
            for (uint32_t k = gi; k < i; k++) {
                size_t coff = ents[k].off;
                size_t cend = (k + 1 < i) ? ents[k+1].off : gend;
                size_t cl;
                utf8_decode(inb + coff, cend - coff, &cl);
                if (!cl) cl = cend - coff;
                const unsigned char *cr = NULL;
                size_t ml = cm_match_first(&tk->cmap, inb + coff, cl, &cr);
                if (ml) {
                    size_t rl = strlen((const char *)cr);
                    if (tn + rl > tcap) { tcap *= 2; tmp = realloc(tmp, tcap); }
                    memcpy(tmp + tn, cr, rl); tn += rl;
                } else {
                    size_t el = cend - coff;
                    if (tn + el > tcap) { tcap *= 2; tmp = realloc(tmp, tcap); }
                    memcpy(tmp + tn, inb + coff, el); tn += el;
                }
            }
            gi = i;
        }
        free(ents); free(cps); free(cls); free(incb);
        free(cur0); cur0 = NULL;
    } else {
        tmp = malloc(nb ? nb : 1);
        memcpy(tmp, inb, nb); tn = nb;
    }
    free(cur0);
    in = tmp; n = tn;
    /* re-point: cur/tmp now holds stage-1 output */
    unsigned char *cur = tmp; size_t cn = tn;
    if (tk->prepend_len) {
        unsigned char *nb = malloc(tk->prepend_len + cn + 1);
        memcpy(nb, tk->prepend, tk->prepend_len);
        memcpy(nb + tk->prepend_len, cur, cn);
        free(cur);
        cur = nb; cn += tk->prepend_len;
    }
    /* stage 3: replaces (non-overlapping, left to right) */
    for (uint32_t ri = 0; ri < tk->n_replaces; ri++) {
        ReplaceOp *op = &tk->replaces[ri];
        if (!op->flen) continue;
        /* count occurrences */
        size_t cnt = 0, pos = 0;
        while (pos + op->flen <= cn) {
            if (memcmp(cur + pos, op->from, op->flen) == 0) { cnt++; pos += op->flen; }
            else pos++;
        }
        if (!cnt) continue;
        size_t nn = cn + cnt * (op->tlen - op->flen);
        unsigned char *nb = malloc(nn + 1);
        size_t w = 0; pos = 0;
        while (pos < cn) {
            if (pos + op->flen <= cn &&
                memcmp(cur + pos, op->from, op->flen) == 0) {
                memcpy(nb + w, op->to, op->tlen); w += op->tlen;
                pos += op->flen;
            } else nb[w++] = cur[pos++];
        }
        free(cur); cur = nb; cn = w;
    }
    *out_n = cn;
    return cur;
}

/* ================= codepoint view ================= */
/* decode bytes -> cp array; returns count, fills cps (malloc'd by caller
 * with capacity n+1) and offs parallel (byte offset of each cp) */
static uint32_t decode_cps(const unsigned char *s, size_t n,
                           CpEnt *out) {
    uint32_t m = 0; size_t i = 0;
    while (i < n) {
        size_t cl;
        uint32_t cp = utf8_decode(s + i, n - i, &cl);
        if (cl == 0) cl = 1;
        if (cp == 0xFFFD && cl == 1 && i < n && s[i] >= 0x80) {
            /* invalid byte -> U+FFFD consuming 1 byte (already handled) */
        }
        out[m].cp = cp; out[m].off = (uint32_t)i; m++;
        i += cl;
    }
    return m;
}

/* ================= pretoken matchers =================
 * Each returns end cp-index (exclusive) of match starting at i, or i
 * (no match -> caller advances 1 cp). n = cp count. */
static int cp_is_lm(const FtTokenizer *tk, uint32_t cp) {
    return in_table(&tk->tab_L, cp) || in_table(&tk->tab_M, cp);
}
static int cp_is_l(const FtTokenizer *tk, uint32_t cp) {
    return in_table(&tk->tab_L, cp);
}
static int cp_is_n(const FtTokenizer *tk, uint32_t cp) {
    return in_table(&tk->tab_N, cp);
}
static int cp_is_punct_q(const FtTokenizer *tk, uint32_t cp) {
    /* [^\s\p{L}\p{M}\p{N}] */
    return !is_ws_cp(cp) && !in_table(&tk->tab_L, cp) &&
           !in_table(&tk->tab_M, cp) && !in_table(&tk->tab_N, cp);
}
static int cp_is_punct_g(const FtTokenizer *tk, uint32_t cp) {
    /* [^\s\p{L}\p{N}]  (M allowed) */
    return !is_ws_cp(cp) && !in_table(&tk->tab_L, cp) &&
           !in_table(&tk->tab_N, cp);
}
static int cp_is_prefix_q(const FtTokenizer *tk, uint32_t cp) {
    /* [^\r\n\p{L}\p{N}]  (M and ws allowed) */
    return !(cp == 0x0D || cp == 0x0A) && !in_table(&tk->tab_L, cp) &&
           !in_table(&tk->tab_N, cp);
}

static int ascii_lower(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') ? (uint32_t)(cp + 32) : cp;
}

/* contraction suffixes in pattern order */
static const char *CONTR[] = { "s", "t", "re", "ve", "m", "ll", "d" };

/* try contraction at i; ci = case-insensitive flag. Returns end or 0. */
static uint32_t match_contraction(const CpEnt *cps, uint32_t i, uint32_t n,
                                  int ci) {
    if (cps[i].cp != '\'') return 0;
    for (int k = 0; k < 7; k++) {
        const char *s = CONTR[k];
        uint32_t sl = (uint32_t)strlen(s);
        if (i + 1 + sl > n) continue;
        uint32_t j;
        for (j = 0; j < sl; j++) {
            uint32_t cp = cps[i + 1 + j].cp;
            if (ci) cp = (uint32_t)ascii_lower(cp);
            if (cp != (uint8_t)s[j]) break;
        }
        if (j == sl) return i + 1 + sl;
    }
    return 0;
}

/* whitespace run helpers: return run end (exclusive) starting at i */
static uint32_t ws_run_end(const CpEnt *cps, uint32_t i, uint32_t n) {
    uint32_t j = i;
    while (j < n && is_ws_cp(cps[j].cp)) j++;
    return j;
}

/* alt: \s* [\r\n]+  -> match through LAST crlf in the ws run */
static uint32_t match_crlf_ws(const CpEnt *cps, uint32_t i, uint32_t n) {
    if (i >= n || !is_ws_cp(cps[i].cp)) return 0;
    uint32_t j = ws_run_end(cps, i, n);
    /* find last crlf index in [i,j) */
    int64_t last = -1;
    for (uint32_t k = i; k < j; k++)
        if (is_crlf_cp(cps[k].cp)) last = (int64_t)k;
    if (last < 0) return 0;
    return (uint32_t)last + 1;
}

/* alt: \s+ (?!\S)  -> whole run, or run-1 when followed by non-ws and len>1 */
static uint32_t match_trail_ws(const CpEnt *cps, uint32_t i, uint32_t n) {
    if (i >= n || !is_ws_cp(cps[i].cp)) return 0;
    uint32_t j = ws_run_end(cps, i, n);
    if (j >= n) return j;              /* end of text: lookahead ok */
    uint32_t len = j - i;
    if (len >= 2) return j - 1;        /* leave last ws for next match */
    return 0;                          /* single ws before non-ws: fail */
}

static uint32_t match_ws_plus(const CpEnt *cps, uint32_t i, uint32_t n) {
    if (i >= n || !is_ws_cp(cps[i].cp)) return 0;
    return ws_run_end(cps, i, n);
}

/* Qwen/o200k pattern */
static uint32_t match_qwen(const FtTokenizer *tk, const CpEnt *cps,
                           uint32_t i, uint32_t n) {
    uint32_t e;
    /* 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
    if ((e = match_contraction(cps, i, n, 1))) return e;
    /* 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ */
    {
        uint32_t j = i, p = 0;
        if (j < n && cp_is_prefix_q(tk, cps[j].cp) &&
            j + 1 < n && cp_is_lm(tk, cps[j + 1].cp)) {
            j++; p = 1;
        }
        if (j < n && cp_is_lm(tk, cps[j].cp)) {
            uint32_t k = j;
            while (k < n && cp_is_lm(tk, cps[k].cp)) k++;
            (void)p;
            return k;
        }
    }
    /* 3: \p{N} */
    if (cp_is_n(tk, cps[i].cp)) return i + 1;
    /* 4: ' ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*' */
    {
        uint32_t j = i;
        if (j < n && cps[j].cp == ' ') j++;
        if (j < n && cp_is_punct_q(tk, cps[j].cp)) {
            while (j < n && cp_is_punct_q(tk, cps[j].cp)) j++;
            while (j < n && is_crlf_cp(cps[j].cp)) j++;
            return j;
        }
    }
    /* 5: \s*[\r\n]+ */
    if ((e = match_crlf_ws(cps, i, n))) return e;
    /* 6: \s+(?!\S) */
    if ((e = match_trail_ws(cps, i, n))) return e;
    /* 7: \s+ */
    if ((e = match_ws_plus(cps, i, n))) return e;
    return i + 1; /* fallback: consume one cp (shouldn't happen) */
}

/* GPT-2 classic pattern */
static uint32_t match_gpt2(const FtTokenizer *tk, const CpEnt *cps,
                           uint32_t i, uint32_t n) {
    uint32_t e;
    /* 1: contractions, case sensitive */
    if ((e = match_contraction(cps, i, n, 0))) return e;
    /* 2: ' ?\p{L}+' */
    {
        uint32_t j = i;
        if (j < n && cps[j].cp == ' ') j++;
        if (j < n && cp_is_l(tk, cps[j].cp)) {
            while (j < n && cp_is_l(tk, cps[j].cp)) j++;
            return j;
        }
    }
    /* 3: ' ?\p{N}+' */
    {
        uint32_t j = i;
        if (j < n && cps[j].cp == ' ') j++;
        if (j < n && cp_is_n(tk, cps[j].cp)) {
            while (j < n && cp_is_n(tk, cps[j].cp)) j++;
            return j;
        }
    }
    /* 4: ' ?[^\s\p{L}\p{N}]+'  (M allowed in punct) */
    {
        uint32_t j = i;
        if (j < n && cps[j].cp == ' ') j++;
        if (j < n && cp_is_punct_g(tk, cps[j].cp)) {
            while (j < n && cp_is_punct_g(tk, cps[j].cp)) j++;
            return j;
        }
    }
    /* 5: \s+(?!\S) */
    if ((e = match_trail_ws(cps, i, n))) return e;
    /* 6: \s+ */
    if ((e = match_ws_plus(cps, i, n))) return e;
    return i + 1;
}

/* ================= jobs & thread pool ================= */
#define JOB_BPE 0u
#define JOB_UNI 1u

typedef struct {
    const unsigned char *ptr;
    uint32_t len;
    uint32_t kind;
    uint32_t *ids;
    uint32_t n_ids;
} Job;

typedef struct {
    const FtTokenizer *tk;
    Job *jobs;
    uint32_t njobs;
    atomic_uint next;
} Pool;

/* ---- BPE worker ---- */
static void bpe_merge_emit(const FtTokenizer *tk, const unsigned char *p,
                           uint32_t len, uint32_t **ids_out, uint32_t *n_out) {
    /* build initial symbol array */
    uint32_t cap = len * 2 + 16;
    uint32_t *sy = malloc(cap * 4), *tmp = malloc(cap * 4);
    uint32_t m = 0;
    if (tk->flags & FLAG_BYTE_LEVEL) {
        for (uint32_t i = 0; i < len; i++) {
            if (m == cap) { cap *= 2; sy = realloc(sy, cap*4); tmp = realloc(tmp, cap*4); }
            sy[m++] = tk->byte_sym[p[i]];
        }
    } else {
        /* plain BPE: per-codepoint symbols */
        size_t i = 0;
        while (i < len) {
            size_t cl;
            uint32_t cp = utf8_decode(p + i, len - i, &cl);
            if (cl == 0) cl = 1;
            int valid = !(cp == 0xFFFD && cl == 1 && p[i] >= 0x80);
            if (valid) {
                unsigned char eb[4]; uint32_t el = (uint32_t)utf8_encode(cp, eb);
                uint32_t sid;
                if (sm_find(&tk->syms, eb, el, &sid)) {
                    if (m == cap) { cap *= 2; sy = realloc(sy, cap*4); tmp = realloc(tmp, cap*4); }
                    sy[m++] = sid;
                } else if (tk->has_fb) {
                    /* byte fallback: each raw byte -> <0xHH> sym */
                    for (size_t k = 0; k < cl; k++) {
                        if (m == cap) { cap *= 2; sy = realloc(sy, cap*4); tmp = realloc(tmp, cap*4); }
                        sy[m++] = tk->fb_sym[p[i + k]];
                    }
                }
                /* else: char dropped (no vocab entry, no fallback) */
            } else if (tk->has_fb) {
                if (m == cap) { cap *= 2; sy = realloc(sy, cap*4); tmp = realloc(tmp, cap*4); }
                sy[m++] = tk->fb_sym[p[i]];
            }
            i += cl;
        }
    }

    /* merge loop: repeatedly merge all occurrences of the min-rank pair */
    for (;;) {
        uint32_t best = UINT32_MAX, ba = 0, bb = 0;
        for (uint32_t i = 0; i + 1 < m; i++) {
            uint32_t a = sy[i], b = sy[i + 1];
            if (a == FT_UNKNOWN || b == FT_UNKNOWN) continue;
            if (tk->sym_frozen[a] || tk->sym_frozen[b]) continue;
            uint32_t rank;
            if (um_get(&tk->merges, ((uint64_t)a << 32) | b, &rank) &&
                rank < best) {
                best = rank; ba = a; bb = b;
            }
        }
        if (best == UINT32_MAX) break;
        uint32_t w = 0;
        for (uint32_t i = 0; i < m; i++) {
            if (i + 1 < m && sy[i] == ba && sy[i + 1] == bb) {
                tmp[w++] = tk->merge_res[best];
                i++;
            } else tmp[w++] = sy[i];
        }
        uint32_t *sw = sy; sy = tmp; tmp = sw;
        m = w;
    }

    /* emit token ids */
    uint32_t *out = malloc((m + 1) * 4);
    uint32_t n = 0;
    for (uint32_t i = 0; i < m; i++) {
        if (sy[i] == FT_UNKNOWN) continue;
        uint32_t tid = tk->sym_tok[sy[i]];
        if (tid != UINT32_MAX) out[n++] = tid;
    }
    free(sy); free(tmp);
    *ids_out = out; *n_out = n;
}

/* ---- Unigram worker ----
 * Mirrors HF tokenizers unigram model.rs:
 *  - lattice over byte offsets, stepped at UTF-8 char boundaries
 *  - at each char start, all trie (vocab piece) matches are edges
 *  - if no matched piece has length == char byte length ("single node"),
 *    an unk edge of one char is added with score min_score - 10.0
 *  - backtrack, then fuse consecutive unk nodes into one surface run;
 *    a fused run first looks up its surface in vocab, else byte_fallback
 *    splits it into <0xHH> pieces when every byte has one, else unk_id. */
/* fused unk run p[s..e): surface vocab hit -> its id; else byte_fallback
   <0xHH> per byte when every byte has one; else a single unk_id. */
static void uni_emit_unk_run(const FtTokenizer *tk, const unsigned char *p,
                             uint32_t s, uint32_t e, uint32_t *out,
                             uint32_t *on) {
    uint32_t ridx;
    if (sm_find(&tk->pieces, p + s, e - s, &ridx)) {
        out[(*on)++] = (uint32_t)tk->piece_tok[ridx];
        return;
    }
    int all_fb = (tk->flags & FLAG_BYTE_FALLBACK) != 0;
    if (all_fb) {
        for (uint32_t b = s; b < e; b++)
            if (tk->byte_fb_id[p[b]] < 0) { all_fb = 0; break; }
    }
    if (all_fb) {
        for (uint32_t b = s; b < e; b++)
            out[(*on)++] = (uint32_t)tk->byte_fb_id[p[b]];
    } else if (tk->unk_id >= 0) {
        out[(*on)++] = (uint32_t)tk->unk_id;
    }
}

static void uni_viterbi(const FtTokenizer *tk, const unsigned char *p,
                        uint32_t len, uint32_t **ids_out, uint32_t *n_out) {
    uint32_t n = len;
    if (!n) { *ids_out = NULL; *n_out = 0; return; }
    float *best = malloc((n + 1) * 4);
    int32_t *par = malloc((n + 1) * 4);
    uint32_t *parid = malloc((n + 1) * 4);
    for (uint32_t i = 0; i <= n; i++) { best[i] = -1e30f; par[i] = -1; parid[i] = 0; }
    best[0] = 0.f;
    const float unk_score = tk->min_score - 10.0f;
    for (uint32_t i = 0; i < n; i++) {
        /* only char-start positions can begin an edge */
        if ((p[i] & 0xC0) == 0x80) continue;
        if (best[i] <= -1e29f) continue;
        size_t cl;
        utf8_decode(p + i, n - i, &cl);
        uint32_t mblen = cl ? (uint32_t)cl : 1;
        if (mblen > n - i) mblen = n - i;
        int has_single = 0;
        /* trie walk from i */
        int32_t node = 0;
        for (uint32_t j = i; j < n; j++) {
            node = ut_find_child(&tk->trie, node, p[j]);
            if (node < 0) break;
            const UNode *un = &tk->trie.nodes[node];
            if (un->tok_id >= 0) {
                uint32_t elen = j + 1 - i;
                float cand = best[i] + un->score;
                if (cand > best[j + 1]) {
                    best[j + 1] = cand; par[j + 1] = (int32_t)i;
                    parid[j + 1] = (uint32_t)un->tok_id;
                }
                if (!has_single && elen == mblen) has_single = 1;
            }
        }
        if (!has_single && tk->unk_id >= 0 && i + mblen <= n) {
            float cand = best[i] + unk_score;
            if (cand > best[i + mblen]) {
                best[i + mblen] = cand; par[i + mblen] = (int32_t)i;
                parid[i + mblen] = (uint32_t)tk->unk_id;
            }
        }
    }
    /* backtrack the chain, then emit forward fusing consecutive unk nodes */
    uint32_t *out = malloc((n * 2 + 2) * 4);
    uint32_t on = 0;
    if (best[n] > -1e29f) {
        /* reversed node list: start, end, id */
        uint32_t m = 0, cap = n + 2;
        uint32_t *rs = malloc(cap * 4), *re = malloc(cap * 4), *ri = malloc(cap * 4);
        uint32_t pos = n;
        while (pos > 0 && par[pos] >= 0) {
            rs[m] = (uint32_t)par[pos];
            re[m] = pos;
            ri[m] = parid[pos];
            pos = (uint32_t)par[pos];
            m++;
        }
        int in_run = 0;
        uint32_t run_s = 0, run_e = 0;
        for (int32_t q = (int32_t)m - 1; q >= 0; q--) {
            uint32_t st = rs[q], en = re[q], id = ri[q];
            if (tk->unk_id >= 0 && (int32_t)id == tk->unk_id) {
                if (!in_run) { in_run = 1; run_s = st; }
                run_e = en;
                continue;
            }
            if (in_run) {
                uni_emit_unk_run(tk, p, run_s, run_e, out, &on);
                in_run = 0;
            }
            out[on++] = id;
        }
        if (in_run) uni_emit_unk_run(tk, p, run_s, run_e, out, &on);
        free(rs); free(re); free(ri);
    }
    free(best); free(par); free(parid);
    *ids_out = out; *n_out = on;
}

static void run_job(const FtTokenizer *tk, Job *j) {
    if (j->kind == JOB_BPE)
        bpe_merge_emit(tk, j->ptr, j->len, &j->ids, &j->n_ids);
    else
        uni_viterbi(tk, j->ptr, j->len, &j->ids, &j->n_ids);
}

static void *pool_worker(void *arg) {
    Pool *p = (Pool *)arg;
    for (;;) {
        uint32_t i = atomic_fetch_add(&p->next, 1);
        if (i >= p->njobs) break;
        run_job(p->tk, &p->jobs[i]);
    }
    return NULL;
}

static uint32_t wanted_threads(uint32_t njobs) {
    int g = g_threads;
    long np = sysconf(_SC_NPROCESSORS_ONLN);
    int want = g > 0 ? g : (int)(np > 1 ? np - 1 : 1);
    if (want > 32) want = 32;
    if ((uint32_t)want > njobs) want = (int)njobs;
    if (want < 1) want = 1;
    return (uint32_t)want;
}

static void run_jobs(const FtTokenizer *tk, Job *jobs, uint32_t njobs) {
    if (!njobs) return;
    uint32_t nt = wanted_threads(njobs);
    if (nt <= 1) {
        for (uint32_t i = 0; i < njobs; i++) run_job(tk, &jobs[i]);
        return;
    }
    Pool p;
    p.tk = tk; p.jobs = jobs; p.njobs = njobs;
    atomic_init(&p.next, 0);
    pthread_t th[32];
    uint32_t spawned = 0;
    for (uint32_t i = 1; i < nt; i++) {
        if (pthread_create(&th[i - 1], NULL, pool_worker, &p) == 0)
            spawned++;
        else break;
    }
    pool_worker(&p); /* main thread participates */
    for (uint32_t i = 0; i < spawned; i++) pthread_join(th[i], NULL);
}

/* ================= segmentation & job creation ================= */
typedef struct {
    int is_special;
    uint32_t id;    /* special token id, or job index + 1 flag via is_special=0 */
    uint32_t job;   /* job index when !is_special */
} Unit;

typedef struct {
    Unit *units; uint32_t n, cap;
    Job  *jobs;  uint32_t njobs, jcap;
    unsigned char **segs; uint32_t nsegs, segcap; /* owned normalized bufs */
} Work;

static void work_init(Work *w) { memset(w, 0, sizeof *w); }
static void unit_push(Work *w, Unit u) {
    if (w->n == w->cap) { w->cap = w->cap ? w->cap * 2 : 64; w->units = realloc(w->units, w->cap * sizeof(Unit)); }
    w->units[w->n++] = u;
}
static uint32_t job_push(Work *w, const unsigned char *ptr, uint32_t len, uint32_t kind) {
    if (w->njobs == w->jcap) { w->jcap = w->jcap ? w->jcap * 2 : 256; w->jobs = realloc(w->jobs, w->jcap * sizeof(Job)); }
    uint32_t idx = w->njobs++;
    w->jobs[idx].ptr = ptr; w->jobs[idx].len = len; w->jobs[idx].kind = kind;
    w->jobs[idx].ids = NULL; w->jobs[idx].n_ids = 0;
    return idx;
}
static void seg_track(Work *w, unsigned char *p) {
    if (w->nsegs == w->segcap) { w->segcap = w->segcap ? w->segcap * 2 : 16; w->segs = realloc(w->segs, w->segcap * sizeof(void*)); }
    w->segs[w->nsegs++] = p;
}
static void work_free(Work *w) {
    for (uint32_t i = 0; i < w->njobs; i++) free(w->jobs[i].ids);
    free(w->jobs); free(w->units);
    for (uint32_t i = 0; i < w->nsegs; i++) free(w->segs[i]);
    free(w->segs);
}

/* \w for single_word: Alphabetic|M|Nd|Pc|Join_Control */
static int is_word_cp(const FtTokenizer *tk, uint32_t cp) {
    for (int i = 0; i < 5; i++)
        if (in_table(&tk->tab_w[i], cp)) return 1;
    return 0;
}
/* cp ending just before byte pos (pos>0); returns 0 at boundary */
static int prev_cp(const unsigned char *s, size_t pos, uint32_t *cp) {
    if (!pos) return 0;
    size_t st = pos;
    while (st > 0 && (s[st - 1] & 0xC0) == 0x80) st--;
    size_t cl;
    *cp = utf8_decode(s + st, pos - st, &cl);
    return 1;
}
/* cp starting at byte pos; returns byte len via *cl */
static int next_cp(const unsigned char *s, size_t pos, size_t n,
                   uint32_t *cp, size_t *cl) {
    if (pos >= n) return 0;
    *cp = utf8_decode(s + pos, n - pos, cl);
    if (!*cl) *cl = 1;
    return 1;
}

/* longest added-token match at pos.
   phase 0: normalized=false tokens, pattern = raw content, text = raw.
   phase 1: normalized=true tokens, pattern = normalized content,
            text = normalized segment.
   Applies lstrip/rstrip extension and single_word boundaries.
   Returns match length (incl. strip extension) or 0. */
static int added_match(const FtTokenizer *tk, const unsigned char *s,
                       size_t n, size_t pos, int phase,
                       uint32_t *id_out, size_t *mstart, size_t *mend) {
    size_t best_len = 0, bst = 0, ben = 0;
    uint32_t bid = 0;
    for (uint32_t i = 0; i < tk->n_added; i++) {
        const AddedTok *a = &tk->added[i];
        int want_norm = (a->flags & AF_NORMALIZED) != 0;
        if (want_norm != phase) continue;
        const unsigned char *pat = want_norm ? a->norm : a->bytes;
        uint32_t plen = want_norm ? a->norm_len : a->len;
        if (!plen || pos + plen > n) continue;
        if (memcmp(s + pos, pat, plen) != 0) continue;
        /* single_word: neighbors of the match must not be \w */
        if (a->flags & AF_SINGLE_WORD) {
            uint32_t pc;
            if (prev_cp(s, pos, &pc) && is_word_cp(tk, pc)) continue;
            uint32_t nc; size_t ncl;
            if (next_cp(s, pos + plen, n, &nc, &ncl) &&
                is_word_cp(tk, nc)) continue;
        }
        /* lstrip/rstrip extend the consumed span over whitespace */
        size_t st = pos, en = pos + plen;
        if (a->flags & AF_LSTRIP) {
            for (;;) {
                uint32_t pc;
                if (!prev_cp(s, st, &pc) || !is_ws_cp(pc)) break;
                size_t p = st - 1;
                while (p > 0 && (s[p] & 0xC0) == 0x80) p--;
                st = p;
            }
        }
        if (a->flags & AF_RSTRIP) {
            while (en < n) {
                uint32_t nc; size_t ncl;
                if (!next_cp(s, en, n, &nc, &ncl) || !is_ws_cp(nc)) break;
                en += ncl;
            }
        }
        if (en - st > best_len) {
            best_len = en - st; bst = st; ben = en; bid = a->id;
        }
    }
    if (best_len) {
        *id_out = bid; *mstart = bst; *mend = ben;
        return 1;
    }
    return 0;
}

/* push BPE pretoken jobs for one normalized segment */
static void pretok_bpe(const FtTokenizer *tk, Work *w,
                       const unsigned char *seg, size_t seglen) {
    if (!seglen) return;
    if (tk->flags & FLAG_PLAIN_BPE) {
        uint32_t j = job_push(w, seg, (uint32_t)seglen, JOB_BPE);
        unit_push(w, (Unit){0, 0, j});
        return;
    }
    /* bytelevel: decode cps, run regex matcher */
    CpEnt *cps = malloc((seglen + 1) * sizeof(CpEnt));
    uint32_t m = decode_cps(seg, seglen, cps);
    uint32_t i = 0;
    while (i < m) {
        uint32_t e = (tk->flags & FLAG_GPT2_PATTERN)
            ? match_gpt2(tk, cps, i, m)
            : match_qwen(tk, cps, i, m);
        if (e <= i) e = i + 1;
        uint32_t b0 = cps[i].off;
        uint32_t b1 = (e < m) ? cps[e].off : (uint32_t)seglen;
        uint32_t j = job_push(w, seg + b0, b1 - b0, JOB_BPE);
        unit_push(w, (Unit){0, 0, j});
        i = e;
    }
    free(cps);
}

/* push unigram piece jobs for one normalized segment */
static void pretok_uni(const FtTokenizer *tk, Work *w,
                       const unsigned char *seg, size_t seglen) {
    static const unsigned char US[] = {0xE2, 0x96, 0x81}; /* U+2581 */
    if (!seglen) return;
    int meta = (tk->flags & FLAG_METASPACE_PFX) != 0;
    if (!tk->ws_split) {
        /* whole segment is one piece; Metaspace replaces ' '->US and
           prepends US if flag */
        size_t extra = meta ? 3 : 0;
        for (size_t i = 0; i < seglen; i++) if (seg[i] == ' ') extra += 2;
        unsigned char *buf = malloc(seglen + extra + 1);
        size_t wpos = 0;
        if (meta) { memcpy(buf, US, 3); wpos = 3; }
        for (size_t i = 0; i < seglen; i++) {
            if (seg[i] == ' ') { memcpy(buf + wpos, US, 3); wpos += 3; }
            else buf[wpos++] = seg[i];
        }
        uint32_t j = job_push(w, buf, (uint32_t)wpos, JOB_UNI);
        seg_track(w, buf);
        unit_push(w, (Unit){0, 0, j});
        return;
    }
    /* WhitespaceSplit: non-ws cp runs become pieces; Metaspace prepends US */
    CpEnt *cps = malloc((seglen + 1) * sizeof(CpEnt));
    uint32_t m = decode_cps(seg, seglen, cps);
    uint32_t i = 0;
    while (i < m) {
        if (is_ws_cp(cps[i].cp)) { i++; continue; }
        uint32_t j = i;
        while (j < m && !is_ws_cp(cps[j].cp)) j++;
        uint32_t b0 = cps[i].off;
        uint32_t b1 = (j < m) ? cps[j].off : (uint32_t)seglen;
        uint32_t blen = b1 - b0;
        if (meta) {
            unsigned char *buf = malloc(blen + 3);
            memcpy(buf, US, 3); memcpy(buf + 3, seg + b0, blen);
            uint32_t jj = job_push(w, buf, blen + 3, JOB_UNI);
            seg_track(w, buf);
            unit_push(w, (Unit){0, 0, jj});
        } else {
            uint32_t jj = job_push(w, seg + b0, blen, JOB_UNI);
            unit_push(w, (Unit){0, 0, jj});
        }
        i = j;
    }
    free(cps);
}

/* emit pretok jobs for a gap inside an already-normalized segment */
static void emit_norm_gap(const FtTokenizer *tk, Work *w,
                          const unsigned char *seg, size_t b0, size_t b1) {
    if (b1 <= b0) return;
    if (tk->model_type == MODEL_BPE) pretok_bpe(tk, w, seg + b0, b1 - b0);
    else pretok_uni(tk, w, seg + b0, b1 - b0);
}

/* phase-1 extraction on a normalized segment: normalized=true added
   tokens match here; gaps go to the model pretok. */
static void extract_norm_phase(const FtTokenizer *tk, Work *w,
                               const unsigned char *seg, size_t n) {
    size_t pos = 0;
    while (pos < n) {
        /* leftmost match at/after pos */
        size_t k = pos, ms = 0, me = 0;
        uint32_t aid = 0;
        int found = 0;
        while (k < n) {
            if (added_match(tk, seg, n, k, 1, &aid, &ms, &me)) {
                found = 1; break;
            }
            k++;
        }
        if (!found) { emit_norm_gap(tk, w, seg, pos, n); break; }
        if (ms < pos) ms = pos;      /* don't cross previous unit */
        emit_norm_gap(tk, w, seg, pos, ms);
        unit_push(w, (Unit){1, aid, 0});
        pos = me;
    }
}

/* process one raw text segment: normalize, then phase-1 extract */
static void process_segment(const FtTokenizer *tk, Work *w,
                            const unsigned char *raw, size_t rawlen) {
    size_t nlen;
    unsigned char *nb = normalize_seg(tk, raw, rawlen, &nlen);
    seg_track(w, nb);
    if (!nlen) return;
    /* fast path: no normalized=true tokens -> whole segment is one gap */
    extract_norm_phase(tk, w, nb, nlen);
}

/* build work for one input text: phase-0 extraction on raw bytes
   (normalized=false added tokens), gaps normalized + phase-1. */
static void build_work(const FtTokenizer *tk, Work *w,
                       const unsigned char *text, size_t len) {
    size_t pos = 0;
    while (pos < len) {
        size_t k = pos, ms = 0, me = 0;
        uint32_t aid = 0;
        int found = 0;
        while (k < len) {
            if (added_match(tk, text, len, k, 0, &aid, &ms, &me)) {
                found = 1; break;
            }
            k++;
        }
        if (!found) {
            process_segment(tk, w, text + pos, len - pos);
            break;
        }
        if (ms < pos) ms = pos;
        if (ms > pos)
            process_segment(tk, w, text + pos, ms - pos);
        unit_push(w, (Unit){1, aid, 0});
        pos = me;
    }
}

/* pretok pool: build_work per text is independent */
typedef struct {
    const FtTokenizer *tk;
    Work *works;
    const unsigned char **texts;
    const size_t *lens;
    uint32_t n;
    _Atomic uint32_t next;
} PPool;

static void *ppool_worker(void *arg) {
    PPool *p = (PPool *)arg;
    for (;;) {
        uint32_t i = atomic_fetch_add(&p->next, 1);
        if (i >= p->n) break;
        build_work(p->tk, &p->works[i], p->texts[i], p->lens[i]);
    }
    return NULL;
}

static void run_pretok(const FtTokenizer *tk, Work *works,
                       const unsigned char **texts, const size_t *lens,
                       size_t ntext) {
    uint32_t nt = wanted_threads((uint32_t)ntext);
    if (nt <= 1) {
        for (size_t t = 0; t < ntext; t++)
            build_work(tk, &works[t], texts[t], lens[t]);
        return;
    }
    PPool p;
    p.tk = tk; p.works = works; p.texts = texts; p.lens = lens;
    p.n = (uint32_t)ntext;
    atomic_init(&p.next, 0);
    pthread_t th[32];
    uint32_t spawned = 0;
    for (uint32_t i = 1; i < nt; i++) {
        if (pthread_create(&th[i - 1], NULL, ppool_worker, &p) == 0)
            spawned++;
        else break;
    }
    ppool_worker(&p);
    for (uint32_t i = 0; i < spawned; i++) pthread_join(th[i], NULL);
}

/* ================= public encode ================= */
static int encode_many(const FtTokenizer *tk, const unsigned char **texts,
                       const size_t *lens, size_t ntext,
                       uint32_t ***ids_out, size_t **n_out) {
    Work *works = calloc(ntext, sizeof(Work));
    if (!works) return -1;
    /* gather all jobs across texts */
    Job *alljobs = NULL;
    uint32_t total_jobs = 0, jcap = 0;
    /* First pass: build per-text work but keep jobs separate per text? Jobs
       must run on shared pool; simplest: concatenate all jobs into one
       array, tracking per-text (job_start,job_count). */
    uint32_t *t_jstart = malloc(ntext * 4), *t_jcount = malloc(ntext * 4);
    if (!t_jstart || !t_jcount) { free(t_jstart); free(t_jcount); free(works); return -1; }

    /* We need jobs in one array for the pool. Build each text's Work,
       then copy its jobs into the global array, fixing unit.job indices. */
    run_pretok(tk, works, texts, lens, ntext);
    uint32_t jbase = 0;
    for (size_t t = 0; t < ntext; t++) {
        t_jstart[t] = jbase;
        t_jcount[t] = works[t].njobs;
        /* ensure capacity */
        if (jbase + works[t].njobs > jcap) {
            jcap = (jbase + works[t].njobs) * 2 + 16;
            alljobs = realloc(alljobs, jcap * sizeof(Job));
        }
        /* copy jobs; fix unit indices by offset */
        for (uint32_t j = 0; j < works[t].njobs; j++) {
            alljobs[jbase + j] = works[t].jobs[j];
        }
        for (uint32_t u = 0; u < works[t].n; u++)
            if (!works[t].units[u].is_special)
                works[t].units[u].job += jbase;
        jbase += works[t].njobs;
    }
    total_jobs = jbase;

    /* IMPORTANT: works[t].jobs entries were shallow-copied into alljobs;
       workers write ids into alljobs[i].ids. After run, read from
       alljobs, not works[t].jobs. */
    run_jobs(tk, alljobs, total_jobs);

    /* assemble outputs */
    uint32_t **oid = malloc(ntext * sizeof(*oid));
    size_t *onc = malloc(ntext * sizeof(*onc));
    if (!oid || !onc) { free(oid); free(onc); rc_fail:;
        for (uint32_t i = 0; i < total_jobs; i++) free(alljobs[i].ids);
        free(alljobs);
        for (size_t t = 0; t < ntext; t++) work_free(&works[t]);
        free(works); free(t_jstart); free(t_jcount);
        return -1;
    }
    int rc = 0;
    for (size_t t = 0; t < ntext && !rc; t++) {
        Work *w = &works[t];
        /* count total ids */
        size_t total = 0;
        for (uint32_t u = 0; u < w->n; u++) {
            if (w->units[u].is_special) total++;
            else total += alljobs[w->units[u].job].n_ids;
        }
        uint32_t *out = malloc((total + 1) * 4);
        size_t n = 0;
        for (uint32_t u = 0; u < w->n; u++) {
            Unit *un = &w->units[u];
            if (un->is_special) out[n++] = un->id;
            else {
                Job *j = &alljobs[un->job];
                memcpy(out + n, j->ids, j->n_ids * 4);
                n += j->n_ids;
            }
        }
        oid[t] = out;
        onc[t] = n;
    }
    *ids_out = oid;
    *n_out = onc;

    /* cleanup */
    for (uint32_t i = 0; i < total_jobs; i++) free(alljobs[i].ids);
    free(alljobs);
    for (size_t t = 0; t < ntext; t++) work_free(&works[t]);
    free(works); free(t_jstart); free(t_jcount);
    return rc;
}

int ft_encode(const FtTokenizer *tk, const char *text, size_t len,
              uint32_t **ids, size_t *n_ids) {
    const unsigned char *t = (const unsigned char *)text;
    uint32_t **os = NULL; size_t *ons = NULL;
    if (encode_many(tk, &t, &len, 1, &os, &ons)) return -1;
    *ids = os[0]; *n_ids = ons[0];
    free(os); free(ons);
    return 0;
}

int ft_encode_batch(const FtTokenizer *tk, const char **texts,
                    const size_t *lens, size_t n,
                    uint32_t ***ids_out, size_t **n_out) {
    const unsigned char **t = malloc(n * sizeof(void *));
    if (!t) return -1;
    for (size_t i = 0; i < n; i++) t[i] = (const unsigned char *)texts[i];
    int rc = encode_many(tk, t, lens, n, ids_out, n_out);
    free(t);
    return rc;
}
