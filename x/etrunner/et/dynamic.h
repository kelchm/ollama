#ifndef OLLAMA_ET_DYNAMIC_H
#define OLLAMA_ET_DYNAMIC_H

#ifdef _WIN32
#include <windows.h>
#define ET_DLSYM(handle, symbol) (void *)GetProcAddress((HMODULE)((handle).ctx), symbol)
#else
#include <dlfcn.h>
#define ET_DLSYM(handle, symbol) dlsym((handle).ctx, symbol)
#endif

#include "et.h"

typedef struct {
	void *ctx;
} et_dynamic_handle;

int et_dynamic_load(et_dynamic_handle *handle, const char *path);
void et_dynamic_unload(et_dynamic_handle *handle);

et_runner *et_dyn_create(const char *pte_path, const char *tokenizer_path, char *err, int errlen);
int et_dyn_load(et_runner *r, char *err, int errlen);
int et_dyn_generate(et_runner *r, const char *prompt, float temperature, int32_t max_new_tokens,
		et_token_cb cb, void *user, et_stats *stats, char *err, int errlen);
int et_dyn_tokenize(et_runner *r, const char *text, int32_t *out, int32_t outlen, char *err, int errlen);
int32_t et_dyn_context_length(et_runner *r);
void et_dyn_stop(et_runner *r);
void et_dyn_destroy(et_runner *r);

#endif
