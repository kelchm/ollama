#ifndef OLLAMA_ET_H
#define OLLAMA_ET_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct et_runner et_runner;

typedef void (*et_token_cb)(const char *token, void *user);

typedef struct et_stats {
	int32_t prompt_tokens;
	int32_t generated_tokens;
	int64_t prompt_ms;
	int64_t generate_ms;
} et_stats;

et_runner *et_create(const char *pte_path, const char *tokenizer_path, char *err, int errlen);
int et_load(et_runner *r, char *err, int errlen);
int et_generate(et_runner *r, const char *prompt, float temperature, int32_t max_new_tokens,
		et_token_cb cb, void *user, et_stats *stats, char *err, int errlen);
int et_tokenize(et_runner *r, const char *text, int32_t *out, int32_t outlen, char *err, int errlen);
int32_t et_context_length(et_runner *r);
void et_stop(et_runner *r);
void et_destroy(et_runner *r);

#ifdef __cplusplus
}
#endif

#endif
