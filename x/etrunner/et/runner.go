//go:build cgo

package et

/*
#include "dynamic.h"
#include <stdlib.h>
extern void et_go_token_cb(const char*, void*);
*/
import "C"

import (
	"context"
	"fmt"
	"runtime"
	"time"
	"unsafe"
)

const errBufLen = 512

type Runner struct {
	ptr *C.et_runner
}

func Create(ptePath, tokenizerPath string) (*Runner, error) {
	if err := CheckInit(); err != nil {
		return nil, err
	}

	cPTE := C.CString(ptePath)
	cTok := C.CString(tokenizerPath)
	defer C.free(unsafe.Pointer(cPTE))
	defer C.free(unsafe.Pointer(cTok))

	var errBuf [errBufLen]C.char
	ptr := C.et_dyn_create(cPTE, cTok, &errBuf[0], errBufLen)
	if ptr == nil {
		return nil, fmt.Errorf("create executorch runner: %s", C.GoString(&errBuf[0]))
	}

	r := &Runner{ptr: ptr}
	runtime.SetFinalizer(r, (*Runner).Close)
	return r, nil
}

func (r *Runner) Load() error {
	if r == nil || r.ptr == nil {
		return fmt.Errorf("executorch runner is nil")
	}
	var errBuf [errBufLen]C.char
	if C.et_dyn_load(r.ptr, &errBuf[0], errBufLen) != 0 {
		return fmt.Errorf("load executorch model: %s", C.GoString(&errBuf[0]))
	}
	return nil
}

func (r *Runner) Generate(ctx context.Context, prompt string, temperature float32, maxNewTokens int, cb TokenCallback) (Stats, error) {
	if r == nil || r.ptr == nil {
		return Stats{}, fmt.Errorf("executorch runner is nil")
	}

	stop := context.AfterFunc(ctx, func() {
		r.Stop()
	})
	defer stop()

	cPrompt := C.CString(prompt)
	defer C.free(unsafe.Pointer(cPrompt))

	var (
		errBuf [errBufLen]C.char
		stats  C.et_stats
	)
	handle := newTokenHandle(cb)
	defer handle.delete()

	rc := C.et_dyn_generate(
		r.ptr,
		cPrompt,
		C.float(temperature),
		C.int32_t(maxNewTokens),
		(C.et_token_cb)(C.et_go_token_cb),
		unsafe.Pointer(handle),
		&stats,
		&errBuf[0],
		errBufLen,
	)
	if rc != 0 {
		msg := C.GoString(&errBuf[0])
		if ctx.Err() != nil {
			return Stats{}, ctx.Err()
		}
		return Stats{}, fmt.Errorf("executorch generate: %s", msg)
	}
	if err := ctx.Err(); err != nil {
		return Stats{}, err
	}

	return Stats{
		PromptTokens:     int(stats.prompt_tokens),
		GeneratedTokens:  int(stats.generated_tokens),
		PromptDuration:   time.Duration(stats.prompt_ms) * time.Millisecond,
		GenerateDuration: time.Duration(stats.generate_ms) * time.Millisecond,
	}, nil
}

func (r *Runner) Tokenize(text string) ([]int, error) {
	if r == nil || r.ptr == nil {
		return nil, fmt.Errorf("executorch runner is nil")
	}
	cText := C.CString(text)
	defer C.free(unsafe.Pointer(cText))

	var errBuf [errBufLen]C.char
	n := int(C.et_dyn_tokenize(r.ptr, cText, nil, 0, &errBuf[0], errBufLen))
	if n < 0 {
		return nil, fmt.Errorf("tokenize: %s", C.GoString(&errBuf[0]))
	}
	if n == 0 {
		return []int{}, nil
	}
	buf := make([]C.int32_t, n)
	got := int(C.et_dyn_tokenize(r.ptr, cText, &buf[0], C.int32_t(n), &errBuf[0], errBufLen))
	if got < 0 {
		return nil, fmt.Errorf("tokenize: %s", C.GoString(&errBuf[0]))
	}
	out := make([]int, got)
	for i := 0; i < got; i++ {
		out[i] = int(buf[i])
	}
	return out, nil
}

func (r *Runner) ContextLength() int {
	if r == nil || r.ptr == nil {
		return 0
	}
	return int(C.et_dyn_context_length(r.ptr))
}

func (r *Runner) Stop() {
	if r == nil || r.ptr == nil {
		return
	}
	C.et_dyn_stop(r.ptr)
}

func (r *Runner) Close() {
	if r == nil || r.ptr == nil {
		return
	}
	C.et_dyn_destroy(r.ptr)
	r.ptr = nil
	runtime.SetFinalizer(r, nil)
}
