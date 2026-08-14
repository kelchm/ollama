package etrunner

import (
	"os"
	"path/filepath"
	"testing"
)

func TestIsGlimmerModel(t *testing.T) {
	t.Setenv("OLLAMA_ET_GLIMMER", "")
	if !isGlimmerModel("muse-glimmer-et:latest", "sha256:abc") {
		t.Fatal("expected glimmer name to match")
	}
	if !isGlimmerModel("foo", "muse-glimmer-k-quant-17G-128K-text-dflash-metal.pte") {
		t.Fatal("expected dflash pte name to match")
	}
	if isGlimmerModel("llama3.2-et", "llama3_2-1B.pte") {
		t.Fatal("llama3.2-et must stay on the XNNPACK runner")
	}
}

func TestIsGlimmerModelEnvOverride(t *testing.T) {
	t.Setenv("OLLAMA_ET_GLIMMER", "1")
	if !isGlimmerModel("llama3.2-et", "llama3_2-1B.pte") {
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
