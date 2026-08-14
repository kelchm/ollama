//go:build cgo

package et

/*
#include "et.h"
*/
import "C"

import (
	"runtime/cgo"
	"unsafe"
)

type tokenHandle cgo.Handle

func newTokenHandle(cb TokenCallback) tokenHandle {
	return tokenHandle(cgo.NewHandle(cb))
}

func (h tokenHandle) delete() {
	if h != 0 {
		cgo.Handle(h).Delete()
	}
}

//export et_go_token_cb
func et_go_token_cb(token *C.char, user unsafe.Pointer) {
	cb, ok := cgo.Handle(user).Value().(TokenCallback)
	if !ok || cb == nil {
		return
	}
	cb(C.GoString(token))
}
