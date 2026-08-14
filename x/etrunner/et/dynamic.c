#include "dynamic.h"

#include <stdio.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#define DLOPEN(path) LoadLibraryA(path)
#define DLCLOSE(handle) FreeLibrary((HMODULE)(handle))
#else
#include <dlfcn.h>
#define DLOPEN(path) dlopen(path, RTLD_LAZY | RTLD_LOCAL)
#define DLCLOSE(handle) dlclose(handle)
#endif

et_runner *(*et_create_)(const char *, const char *, char *, int);
int (*et_load_)(et_runner *, char *, int);
int (*et_generate_)(et_runner *, const char *, float, int32_t, et_token_cb, void *, et_stats *, char *, int);
int (*et_tokenize_)(et_runner *, const char *, int32_t *, int32_t, char *, int);
int32_t (*et_context_length_)(et_runner *);
void (*et_stop_)(et_runner *);
void (*et_destroy_)(et_runner *);

#define CHECK_LOAD(handle, x)                       \
	*(void **)(&x##_) = ET_DLSYM(handle, #x);   \
	if (x##_ == NULL) {                         \
		return 1;                           \
	}

int et_dynamic_load(et_dynamic_handle *handle, const char *path) {
	handle->ctx = (void *)DLOPEN(path);
	if (handle->ctx == NULL) {
		return 1;
	}
	CHECK_LOAD(*handle, et_create);
	CHECK_LOAD(*handle, et_load);
	CHECK_LOAD(*handle, et_generate);
	CHECK_LOAD(*handle, et_tokenize);
	CHECK_LOAD(*handle, et_context_length);
	CHECK_LOAD(*handle, et_stop);
	CHECK_LOAD(*handle, et_destroy);
	return 0;
}

void et_dynamic_unload(et_dynamic_handle *handle) {
	if (handle->ctx) {
		DLCLOSE(handle->ctx);
		handle->ctx = NULL;
	}
}

et_runner *et_dyn_create(const char *pte_path, const char *tokenizer_path, char *err, int errlen) {
	return et_create_(pte_path, tokenizer_path, err, errlen);
}

int et_dyn_load(et_runner *r, char *err, int errlen) {
	return et_load_(r, err, errlen);
}

int et_dyn_generate(et_runner *r, const char *prompt, float temperature, int32_t max_new_tokens,
		et_token_cb cb, void *user, et_stats *stats, char *err, int errlen) {
	return et_generate_(r, prompt, temperature, max_new_tokens, cb, user, stats, err, errlen);
}

int et_dyn_tokenize(et_runner *r, const char *text, int32_t *out, int32_t outlen, char *err, int errlen) {
	return et_tokenize_(r, text, out, outlen, err, errlen);
}

int32_t et_dyn_context_length(et_runner *r) {
	return et_context_length_(r);
}

void et_dyn_stop(et_runner *r) {
	et_stop_(r);
}

void et_dyn_destroy(et_runner *r) {
	et_destroy_(r);
}
