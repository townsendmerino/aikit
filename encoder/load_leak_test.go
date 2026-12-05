package encoder

import (
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// vszKiB is this process's virtual size, the measure of mappings a failed load
// leaves behind.
func vszKiB(t *testing.T) int64 {
	t.Helper()
	out, err := exec.Command("ps", "-o", "vsz=", "-p", strconv.Itoa(os.Getpid())).Output()
	if err != nil {
		t.Skipf("ps unavailable: %v", err)
	}
	v, err := strconv.ParseInt(strings.TrimSpace(string(out)), 10, 64)
	if err != nil {
		t.Skipf("unparseable ps output %q", out)
	}
	return v
}

// TestLoad_failedLoadReleasesMapping: Load maps model.safetensors before it reads
// the tokenizer, and LoadWeights maps it before building the tensors; a failure
// after the mapping must release it, since the caller of a failed load holds
// nothing to Close. Measured as address-space growth over repeated failed loads of
// a ~32 MiB checkpoint, with LoadQ8 failing the same way as the control.
func TestLoad_failedLoadReleasesMapping(t *testing.T) {
	// A valid tiny checkpoint + one unused 32 MiB tensor so the mapping is visible; no tokenizer.json.
	const fillerFloats = 8 << 20
	dir := t.TempDir()
	_, V := ckptVocab()
	const D, heads, I = 16, 2, 24
	writeConfig := func(layers int) {
		ckptWriteJSON(t, filepath.Join(dir, "config.json"), map[string]any{
			"vocab_size": V, "n_embd": D, "n_layer": layers, "n_head": heads, "n_inner": I,
			"type_vocab_size": 2, "rotary_emb_base": 1000.0, "rotary_emb_fraction": 1.0,
			"layer_norm_epsilon": 1e-12, "activation_function": "swiglu", "scale_attn_weights": true,
		})
	}
	writeConfig(1)
	ts := newCkptTensors(1)
	ts.add("embeddings.word_embeddings.weight", V, D)
	ts.add("embeddings.token_type_embeddings.weight", 2, D)
	ts.add("emb_ln.weight", D)
	ts.add("emb_ln.bias", D)
	p := "encoder.layers.0."
	ts.add(p+"attn.Wqkv.weight", 3*D, D)
	ts.add(p+"attn.out_proj.weight", D, D)
	ts.add(p+"norm1.weight", D)
	ts.add(p+"norm1.bias", D)
	ts.add(p+"mlp.fc11.weight", I, D)
	ts.add(p+"mlp.fc12.weight", I, D)
	ts.add(p+"mlp.fc2.weight", D, I)
	ts.add(p+"norm2.weight", D)
	ts.add(p+"norm2.bias", D)
	ts.ts["zz_filler"] = stEntry{"F32", []int{fillerFloats}, make([]byte, 4*fillerFloats)}
	writeStFile(t, filepath.Join(dir, "model.safetensors"), ts.ts, false)
	fi, err := os.Stat(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	fileKiB := fi.Size() / 1024

	const n = 48
	growth := func(what string, load func() error) int64 {
		t.Helper()
		before := vszKiB(t)
		for range n {
			if err := load(); err == nil {
				t.Fatalf("%s succeeded; the fixture should make it fail", what)
			}
		}
		return vszKiB(t) - before
	}
	q8 := growth("LoadQ8", func() error { _, err := LoadQ8(dir); return err })
	tokFail := growth("Load", func() error {
		m, err := Load(dir)
		if err == nil {
			m.Close()
		}
		return err
	})
	writeConfig(2) // config claims a second layer the file lacks: LoadWeights refuses the tensors
	buildFail := growth("LoadWeights", func() error { _, err := LoadWeights(dir); return err })

	for _, c := range []struct {
		what string
		g    int64
	}{{"LoadQ8 (control)", q8}, {"Load, tokenizer missing", tokFail}, {"LoadWeights, tensor missing", buildFail}} {
		if c.g > 4*fileKiB {
			t.Errorf("%s: address space grew %d MiB over %d failed loads of a %d MiB checkpoint", c.what, c.g/1024, n, fileKiB/1024)
		}
	}
}
