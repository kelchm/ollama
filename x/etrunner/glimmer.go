package etrunner

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/ollama/ollama/ml"
)

const glimmerWorkerName = "muse_glimmer_worker"

// isGlimmerModel reports whether this ET model should use Muse's Metal/DFlash
// worker instead of the generic XNNPACK text runner.
func isGlimmerModel(modelName, ptePath string) bool {
	if os.Getenv("OLLAMA_ET_GLIMMER") == "1" || os.Getenv("OLLAMA_ET_GLIMMER") == "true" {
		return true
	}
	hay := strings.ToLower(modelName + " " + filepath.Base(ptePath))
	return strings.Contains(hay, "glimmer") || strings.Contains(hay, "dflash")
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
