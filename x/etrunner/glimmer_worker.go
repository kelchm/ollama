package etrunner

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
	"time"
)

// glimmerWorker is a long-lived Muse muse_glimmer_worker (JSONL on stdio).
type glimmerWorker struct {
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	stdout *bufio.Reader
	mu     sync.Mutex
}

type glimmerLine struct {
	Ready            bool    `json:"ready"`
	Token            string  `json:"token"`
	Done             bool    `json:"done"`
	Error            string  `json:"error"`
	PromptTokens     int     `json:"prompt_tokens"`
	CompletionTokens int     `json:"completion_tokens"`
	PrefillMS        float64 `json:"prefill_ms"`
	DecodeMS         float64 `json:"decode_ms"`
	DecodeTokS       float64 `json:"decode_tok_s"`
}

func ensureMetallib(workerPath string) {
	dir := filepath.Dir(workerPath)
	dest := filepath.Join(dir, "mlx.metallib")
	if _, err := os.Stat(dest); err == nil {
		return
	}
	// Official ET MLX build installs this next to cmake-out/lib.
	home, err := os.UserHomeDir()
	if err != nil {
		return
	}
	src := filepath.Join(home, "Development", "experiments", "executorch", "cmake-out", "lib", "mlx.metallib")
	in, err := os.Open(src)
	if err != nil {
		return
	}
	defer in.Close()
	out, err := os.OpenFile(dest, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return
	}
	defer out.Close()
	if _, err := io.Copy(out, in); err != nil {
		slog.Warn("failed to copy mlx.metallib next to glimmer worker", "error", err)
	}
}

func startGlimmerWorker(ptePath, tokenizerPath string) (*glimmerWorker, error) {
	bin, err := findGlimmerWorker()
	if err != nil {
		return nil, err
	}
	ensureMetallib(bin)

	cmd := exec.Command(bin,
		"--model_path", ptePath,
		"--tokenizer_path", tokenizerPath,
		"--artifact_mode", "dflash",
		"--dflash_block_length", "4",
		"--dflash_n_draft", "3",
	)
	cmd.Dir = filepath.Dir(bin)
	cmd.Stderr = os.Stderr

	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		stdin.Close()
		return nil, err
	}

	slog.Info("starting muse glimmer worker", "bin", bin, "pte", ptePath)
	if err := cmd.Start(); err != nil {
		stdin.Close()
		return nil, fmt.Errorf("start muse_glimmer_worker: %w", err)
	}

	w := &glimmerWorker{cmd: cmd, stdin: stdin, stdout: bufio.NewReader(stdout)}

	// 19GB Metal PTE load can take several minutes.
	deadline := time.Now().Add(8 * time.Minute)
	for {
		if time.Now().After(deadline) {
			_ = cmd.Process.Kill()
			return nil, fmt.Errorf("timeout waiting for muse_glimmer_worker ready")
		}
		line, err := w.readLine(deadline)
		if err != nil {
			_ = cmd.Process.Kill()
			return nil, fmt.Errorf("muse_glimmer_worker exited before ready: %w", err)
		}
		if line.Error != "" {
			_ = cmd.Process.Kill()
			return nil, fmt.Errorf("muse_glimmer_worker: %s", line.Error)
		}
		if line.Ready {
			slog.Info("muse glimmer worker ready")
			return w, nil
		}
	}
}

func (w *glimmerWorker) readLine(_ time.Time) (glimmerLine, error) {
	var zero glimmerLine
	for {
		raw, err := w.stdout.ReadBytes('\n')
		if err != nil {
			return zero, err
		}
		trim := bytes.TrimSpace(raw)
		if len(trim) == 0 || trim[0] != '{' {
			slog.Debug("glimmer worker skipped non-json stdout", "line", bytesPreview(raw))
			continue
		}
		var line glimmerLine
		if err := json.Unmarshal(trim, &line); err != nil {
			slog.Debug("glimmer worker skipped stdout", "error", err, "line", bytesPreview(raw))
			continue
		}
		return line, nil
	}
}

func bytesPreview(b []byte) string {
	s := string(b)
	if len(s) > 160 {
		return s[:160] + "…"
	}
	return s
}

func (w *glimmerWorker) Generate(ctx context.Context, prompt string, temperature float32, maxNewTokens int, cb TokenCallback) (Stats, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	if maxNewTokens <= 0 {
		maxNewTokens = 128
	}
	req := map[string]any{
		"prompt":         prompt,
		"max_new_tokens": maxNewTokens,
		"temperature":    temperature,
	}
	payload, err := json.Marshal(req)
	if err != nil {
		return Stats{}, err
	}
	if _, err := w.stdin.Write(append(payload, '\n')); err != nil {
		return Stats{}, fmt.Errorf("write glimmer request: %w", err)
	}

	var stats Stats
	for {
		if err := ctx.Err(); err != nil {
			// Drain until done so the worker does not block on a full stdout pipe.
			go w.drainUntilDone()
			return stats, err
		}
		line, err := w.readLine(time.Now().Add(10 * time.Minute))
		if err != nil {
			return stats, fmt.Errorf("read glimmer response: %w", err)
		}
		if line.Error != "" {
			return stats, fmt.Errorf("muse_glimmer_worker: %s", line.Error)
		}
		if line.Token != "" && cb != nil {
			cb(line.Token)
		}
		if line.Done {
			stats.PromptTokens = line.PromptTokens
			stats.GeneratedTokens = line.CompletionTokens
			stats.PromptDuration = time.Duration(line.PrefillMS * float64(time.Millisecond))
			stats.GenerateDuration = time.Duration(line.DecodeMS * float64(time.Millisecond))
			if line.DecodeTokS > 0 {
				slog.Info("glimmer decode", "tok_s", line.DecodeTokS, "tokens", line.CompletionTokens)
			}
			return stats, nil
		}
	}
}

func (w *glimmerWorker) drainUntilDone() {
	for {
		line, err := w.readLine(time.Now().Add(10 * time.Minute))
		if err != nil || line.Done || line.Error != "" {
			return
		}
	}
}

func (w *glimmerWorker) Close() {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.stdin != nil {
		_ = w.stdin.Close()
	}
	if w.cmd != nil && w.cmd.Process != nil {
		_ = w.cmd.Process.Kill()
		_, _ = w.cmd.Process.Wait()
	}
}
