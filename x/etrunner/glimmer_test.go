package etrunner

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

func TestTokenizerLooksGlimmer(t *testing.T) {
	dir := t.TempDir()
	good := filepath.Join(dir, "tokenizer.json")
	body := `{"added_tokens":[{"content":"<|start|>"},{"content":"<|message|>"},{"content":"<|eom|>"},{"content":"<|eot|>"},{"content":"<|end_of_text|>"}]}`
	if err := os.WriteFile(good, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	if !TokenizerLooksGlimmer(good) {
		t.Fatal("expected glimmer specials to match")
	}
	bad := filepath.Join(dir, "tokenizer.json")
	if err := os.WriteFile(bad, []byte(`{"version":"1.0"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if TokenizerLooksGlimmer(bad) {
		t.Fatal("plain tokenizer.json must not look like glimmer")
	}
	if TokenizerLooksGlimmer(filepath.Join(dir, "tokenizer.model")) {
		t.Fatal("sentencepiece path must not look like glimmer")
	}
}

func TestIsGlimmerModelUsesConfigRenderer(t *testing.T) {
	t.Setenv("OLLAMA_ET_GLIMMER", "")
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	writeETConfig := func(t *testing.T, name string, cfg model.ConfigV2) {
		t.Helper()
		raw, err := json.Marshal(cfg)
		if err != nil {
			t.Fatal(err)
		}
		configLayer, err := manifest.NewLayer(bytes.NewReader(raw), "application/vnd.docker.container.image.v1+json")
		if err != nil {
			t.Fatal(err)
		}
		if err := manifest.WriteManifest(model.ParseName(name), configLayer, nil); err != nil {
			t.Fatal(err)
		}
	}

	writeETConfig(t, "et-glimmer", model.ConfigV2{ModelFormat: "executorch", Renderer: "glimmer"})
	if !isGlimmerModel("et-glimmer", "model.pte", "") {
		t.Fatal("RENDERER glimmer should select the Muse worker")
	}

	writeETConfig(t, "et-other", model.ConfigV2{ModelFormat: "executorch", Renderer: "gemma4"})
	if isGlimmerModel("et-other", "model.pte", "") {
		t.Fatal("non-glimmer renderer must not select the Muse worker")
	}

	plainTok := filepath.Join(t.TempDir(), "tokenizer.json")
	if err := os.WriteFile(plainTok, []byte(`{"version":"1.0"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	writeETConfig(t, "et-bare", model.ConfigV2{ModelFormat: "executorch"})
	if isGlimmerModel("et-bare", "model.pte", plainTok) {
		t.Fatal("empty config + plain tokenizer must not select glimmer")
	}
}

func TestIsGlimmerModelEnvOverride(t *testing.T) {
	t.Setenv("OLLAMA_ET_GLIMMER", "1")
	if !isGlimmerModel("some-model", "model.pte", "") {
		t.Fatal("OLLAMA_ET_GLIMMER=1 should force glimmer")
	}
}

func TestFindGlimmerWorkerEnv(t *testing.T) {
	dir := t.TempDir()
	bin := filepath.Join(dir, "muse_glimmer_worker")
	if err := os.WriteFile(bin, []byte("x"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("OLLAMA_ET_GLIMMER_WORKER", bin)
	got, err := findGlimmerWorker()
	if err != nil {
		t.Fatal(err)
	}
	if got != bin {
		t.Fatalf("got %q want %q", got, bin)
	}
}
