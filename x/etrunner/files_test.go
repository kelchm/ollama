package etrunner

import (
	"os"
	"path/filepath"
	"testing"
)

func TestResolveFilesFromDirectory(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "model.pte"), []byte("pte"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}

	pte, tok, err := ResolveFiles(dir)
	if err != nil {
		t.Fatal(err)
	}
	if filepath.Base(pte) != "model.pte" {
		t.Fatalf("pte = %q", pte)
	}
	if filepath.Base(tok) != "tokenizer.json" {
		t.Fatalf("tokenizer = %q", tok)
	}
}

func TestResolveFilesPrefersJSONTokenizer(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "llama.pte"), []byte("pte"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.model"), []byte("spm"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}

	_, tok, err := ResolveFiles(dir)
	if err != nil {
		t.Fatal(err)
	}
	if filepath.Base(tok) != "tokenizer.json" {
		t.Fatalf("tokenizer = %q, want tokenizer.json", tok)
	}
}

func TestResolveFilesSiblingTokenizer(t *testing.T) {
	dir := t.TempDir()
	pte := filepath.Join(dir, "llama.pte")
	if err := os.WriteFile(pte, []byte("pte"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.model"), []byte("spm"), 0o644); err != nil {
		t.Fatal(err)
	}

	gotPTE, tok, err := ResolveFiles(pte)
	if err != nil {
		t.Fatal(err)
	}
	if gotPTE != pte {
		t.Fatalf("pte = %q, want %q", gotPTE, pte)
	}
	if filepath.Base(tok) != "tokenizer.model" {
		t.Fatalf("tokenizer = %q", tok)
	}
}

func TestResolveFilesMissingTokenizer(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "model.pte"), []byte("pte"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := ResolveFiles(dir); err == nil {
		t.Fatal("expected error")
	}
}
