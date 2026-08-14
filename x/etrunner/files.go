package etrunner

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

const tokenizerMediaType = "application/vnd.ollama.image.tokenizer"

// ResolveFiles returns the .pte and tokenizer paths for a model name,
// a directory, or a .pte file.
func ResolveFiles(modelName string) (ptePath, tokenizerPath string, err error) {
	if modelName == "" {
		return "", "", fmt.Errorf("model is required")
	}

	if fi, statErr := os.Stat(modelName); statErr == nil {
		if fi.IsDir() {
			return resolveDir(modelName)
		}
		if isPTE(modelName) {
			return resolvePTEFile(modelName)
		}
	}

	return resolveManifest(modelName)
}

func resolveDir(dir string) (string, string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return "", "", err
	}

	var pte, tokenizer string
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		path := filepath.Join(dir, entry.Name())
		switch {
		case isPTE(entry.Name()) && pte == "":
			pte = path
		case isTokenizer(entry.Name()):
			if tokenizer == "" || strings.EqualFold(entry.Name(), "tokenizer.json") {
				tokenizer = path
			}
		}
	}
	if pte == "" {
		return "", "", fmt.Errorf("no .pte file found in %s", dir)
	}
	if tokenizer == "" {
		return "", "", fmt.Errorf("no tokenizer.json or tokenizer.model found in %s", dir)
	}
	return pte, tokenizer, nil
}

func resolvePTEFile(ptePath string) (string, string, error) {
	dir := filepath.Dir(ptePath)
	for _, name := range []string{"tokenizer.json", "tokenizer.model"} {
		candidate := filepath.Join(dir, name)
		if _, err := os.Stat(candidate); err == nil {
			return ptePath, candidate, nil
		}
	}
	return "", "", fmt.Errorf("no tokenizer.json or tokenizer.model next to %s", ptePath)
}

func resolveManifest(modelName string) (string, string, error) {
	name := model.ParseName(modelName)
	mf, err := manifest.ParseNamedManifest(name)
	if err != nil {
		return "", "", fmt.Errorf("resolve executorch model %s: %w", modelName, err)
	}

	var pte, tokenizer string
	for _, layer := range mf.Layers {
		path, err := manifest.BlobsPath(layer.Digest)
		if err != nil {
			return "", "", err
		}
		switch {
		case layer.MediaType == "application/vnd.ollama.image.model" && pte == "":
			pte = path
		case layer.MediaType == tokenizerMediaType || isTokenizer(layer.Name):
			if tokenizer == "" || strings.EqualFold(filepath.Base(layer.Name), "tokenizer.json") {
				tokenizer = path
			}
		}
	}
	if pte == "" {
		return "", "", fmt.Errorf("model %s has no .pte layer", modelName)
	}
	if tokenizer == "" {
		return "", "", fmt.Errorf("model %s has no tokenizer layer", modelName)
	}
	return pte, tokenizer, nil
}

func isPTE(name string) bool {
	return strings.EqualFold(filepath.Ext(name), ".pte")
}

func isTokenizer(name string) bool {
	base := strings.ToLower(filepath.Base(name))
	return base == "tokenizer.json" || base == "tokenizer.model"
}
