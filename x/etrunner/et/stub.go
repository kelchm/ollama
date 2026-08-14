//go:build !cgo

package et

import (
	"context"
	"fmt"
)

// Runner is a placeholder when CGO is disabled.
type Runner struct{}

func CheckInit() error {
	return fmt.Errorf("executorch runner requires CGO; rebuild with CGO_ENABLED=1")
}

func Create(ptePath, tokenizerPath string) (*Runner, error) {
	return nil, CheckInit()
}

func (r *Runner) Load() error {
	return CheckInit()
}

func (r *Runner) Generate(ctx context.Context, prompt string, temperature float32, maxNewTokens int, cb TokenCallback) (Stats, error) {
	return Stats{}, CheckInit()
}

func (r *Runner) Tokenize(text string) ([]int, error) {
	return nil, CheckInit()
}

func (r *Runner) ContextLength() int {
	return 0
}

func (r *Runner) Stop() {}

func (r *Runner) Close() {}
