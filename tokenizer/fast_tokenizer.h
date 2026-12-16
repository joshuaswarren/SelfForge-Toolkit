/* fast_tokenizer.h - pure C11 BPE / SentencePiece-Unigram tokenizer.
 *
 * Loads a compact .ftok binary produced by export_tokenizer.py and encodes
 * text to token ids bit-exactly matching the HuggingFace `tokenizers`
 * implementation for the supported model families:
 *   - BPE byte-level (GPT-2 / Qwen style: Split regex + ByteLevel)
 *   - BPE plain (Llama style: no pretokenizer, optional byte_fallback)
 *   - Unigram (T5/Llama-SP style: Precompiled charsmap + WhitespaceSplit
 *     + Metaspace)
 *
 * Encoding is multithreaded: pretokenization runs single-threaded per
 * input, then all pretoken/piece jobs are executed on a small pthread
 * pool, giving measured multi-core speedup on batches and long inputs.
 */
#ifndef FAST_TOKENIZER_H
#define FAST_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FtTokenizer FtTokenizer;

/* Load from a file path or from memory. Returns NULL on error. */
FtTokenizer *ft_load_file(const char *path);
FtTokenizer *ft_load_mem(const void *data, size_t len);
void ft_free(FtTokenizer *tk);

/* Number of worker threads used by ft_encode_batch. 0 = auto (nproc-1,
 * capped at 32). Default is auto. */
void ft_set_threads(int n);
int ft_threads(void);

/* Encode one input. On success returns 0 and sets *ids (malloc'd, caller
 * frees with free()) and *n_ids. Returns -1 on error. */
int ft_encode(const FtTokenizer *tk, const char *text, size_t len,
              uint32_t **ids, size_t *n_ids);

/* Encode a batch. texts/lens are parallel arrays of n inputs. On success
 * returns 0; ids_out[i] is malloc'd per input (free each with free()),
 * n_out[i] its length. Returns -1 on error (all-or-nothing). */
int ft_encode_batch(const FtTokenizer *tk, const char **texts,
                    const size_t *lens, size_t n,
                    uint32_t ***ids_out, size_t **n_out);

/* Model metadata */
int ft_model_type(const FtTokenizer *tk); /* 0=BPE, 1=Unigram */
size_t ft_vocab_size(const FtTokenizer *tk);

#ifdef __cplusplus
}
#endif
#endif /* FAST_TOKENIZER_H */
