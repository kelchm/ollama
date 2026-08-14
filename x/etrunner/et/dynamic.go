//go:build cgo

package et

/*
#cgo !windows LDFLAGS: -ldl
#include "dynamic.h"
#include <stdlib.h>
*/
import "C"

import (
	"fmt"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ollama/ollama/ml"
)

var (
	initOnce      sync.Once
	initError     error
	initLoadError string
	initLoaded    string
)

func CheckInit() error {
	initOnce.Do(loadLibrary)
	if initLoaded != "" {
		slog.Debug("executorch runner library loaded", "path", initLoaded)
	}
	if initError != nil && initLoadError != "" {
		slog.Error(initLoadError)
	}
	return initError
}

func loadLibrary() {
	for _, dir := range libraryDirs() {
		if tryLoadFromDir(dir) {
			return
		}
	}
	initError = fmt.Errorf("executorch runner library not found; rebuild with -DOLLAMA_ET=ON")
	if initLoadError != "" {
		initError = fmt.Errorf("%w (%s)", initError, initLoadError)
	}
}

func libraryDirs() []string {
	var dirs []string
	add := func(path string) {
		if path != "" {
			dirs = append(dirs, path)
		}
	}
	add(ml.LibOllamaPath)
	if exe, err := os.Executable(); err == nil {
		if eval, err := filepath.EvalSymlinks(exe); err == nil {
			exe = eval
		}
		exeDir := filepath.Dir(exe)
		add(filepath.Join(exeDir, "lib", "ollama"))
		add(filepath.Join(exeDir, "..", "lib", "ollama"))
		add(exeDir)
	}
	if cwd, err := os.Getwd(); err == nil {
		add(filepath.Join(cwd, "build", "lib", "ollama"))
	}
	return dirs
}

func tryLoadFromDir(dir string) bool {
	pattern := "libetrunner.*"
	if runtime.GOOS == "windows" {
		pattern = "etrunner.*"
	}
	matches, err := fs.Glob(os.DirFS(dir), pattern)
	if err != nil || len(matches) == 0 {
		return false
	}
	for _, match := range matches {
		path := filepath.Join(dir, match)
		cPath := C.CString(path)
		var handle C.et_dynamic_handle
		if C.et_dynamic_load(&handle, cPath) != 0 {
			C.free(unsafe.Pointer(cPath))
			initLoadError = fmt.Sprintf("failed to load executorch runner library: path=%s", path)
			continue
		}
		C.free(unsafe.Pointer(cPath))
		initLoaded = path
		return true
	}
	return false
}
