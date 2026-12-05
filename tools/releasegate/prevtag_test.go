package main

import (
	"path/filepath"
	"testing"
)

// prevTag's "" means "no earlier tag" and lets apidiff and the additions check skip; a git that
// could not list tags must come back as an error, not as that "".
func TestPrevTag_gitFailureIsAnError(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("GIT_CEILING_DIRECTORIES", filepath.Dir(dir)) // dir is not inside any repository
	if prev, err := prevTag(dir, "9.9.9"); err == nil {
		t.Errorf("prevTag outside a git repository = %q, nil; want an error", prev)
	}
	t.Setenv("PATH", t.TempDir()) // a PATH with no git on it
	if prev, err := prevTag(dir, "9.9.9"); err == nil {
		t.Errorf("prevTag with no git = %q, nil; want an error", prev)
	}
}
