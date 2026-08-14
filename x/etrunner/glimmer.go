package etrunner

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/types/model"
)

const glimmerWorkerName = "muse_glimmer_worker"

// glimmerSpecials are the same tokens MLX Glimmer requires in tokenizer.json.
var glimmerSpecials = []string{"<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>"}

// isGlimmerModel reports whether this ET model should use Muse's Metal/DFlash
// worker. Primary signal is Config.Renderer/Parser (Modelfile RENDERER/PARSER),
// matching MLX Glimmer. Tokenizer specials are a create-time / compat fallback.
func isGlimmerModel(modelName, ptePath, tokenizerPath string) bool {
	if v := os.Getenv("OLLAMA_ET_GLIMMER"); v == "1" || v == "true" {
		return true
	}
	if cfg, err := readModelConfig(modelName); err == nil {
		if cfg.Renderer == "glimmer" {
			return true
		}
		// Explicit renderer/parser means the Modelfile already chose a contract.
		if cfg.Renderer != "" || cfg.Parser != "" {
			return false
		}
	}
	// Compat: models created before renderer was persisted.
	return TokenizerLooksGlimmer(tokenizerPath)
}

func readModelConfig(modelName string) (model.ConfigV2, error) {
	var zero model.ConfigV2
	name := model.ParseName(modelName)
	if !name.IsValid() {
		return zero, fmt.Errorf("invalid model name %q", modelName)
	}
	mf, err := manifest.ParseNamedManifest(name)
	if err != nil {
		return zero, err
	}
	if mf.Config.Digest == "" {
		return zero, fmt.Errorf("model %s has no config blob", modelName)
	}
	path, err := manifest.BlobsPath(mf.Config.Digest)
	if err != nil {
		return zero, err
	}
	f, err := os.Open(path)
	if err != nil {
		return zero, err
	}
	defer f.Close()
	var cfg model.ConfigV2
	if err := json.NewDecoder(f).Decode(&cfg); err != nil {
		return zero, err
	}
	return cfg, nil
}

// TokenizerLooksGlimmer reports whether tokenizer.json contains Glimmer specials.
func TokenizerLooksGlimmer(path string) bool {
	if path == "" {
		return false
	}
	if strings.EqualFold(filepath.Base(path), "tokenizer.model") {
		return false
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return false
	}
	for _, tok := range glimmerSpecials {
		if !bytes.Contains(data, []byte(tok)) {
			return false
		}
	}
	return true
}

func findGlimmerWorker() (string, error) {
	if p := os.Getenv("OLLAMA_ET_GLIMMER_WORKER"); p != "" {
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return p, nil
		}
		return "", fmt.Errorf("OLLAMA_ET_GLIMMER_WORKER=%s is not a file", p)
	}

	var candidates []string
	if ml.LibOllamaPath != "" {
		candidates = append(candidates, filepath.Join(ml.LibOllamaPath, glimmerWorkerName))
	}
	if exe, err := os.Executable(); err == nil {
		dir := filepath.Dir(exe)
		candidates = append(candidates,
			filepath.Join(dir, glimmerWorkerName),
			filepath.Join(dir, "lib", "ollama", glimmerWorkerName),
			filepath.Join(dir, "build", "lib", "ollama", glimmerWorkerName),
		)
	}
	if home, err := os.UserHomeDir(); err == nil {
		candidates = append(candidates, filepath.Join(home,
			"Development", "experiments", "executorch", "cmake-out",
			"examples", "models", "muse-glimmer", glimmerWorkerName))
	}

	for _, c := range candidates {
		if st, err := os.Stat(c); err == nil && !st.IsDir() {
			return c, nil
		}
	}
	if runtime.GOOS != "darwin" {
		return "", fmt.Errorf("muse glimmer worker not found (Metal/MLX is macOS-only)")
	}
	return "", fmt.Errorf("muse_glimmer_worker not found; set OLLAMA_ET_GLIMMER_WORKER to the binary from the ExecuTorch 1.5 muse-glimmer MLX build")
}
