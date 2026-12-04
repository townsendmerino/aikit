package linalg

import (
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

var (
	vexText  = regexp.MustCompile(`^TEXT\s+·?([^(<\s]+)`)
	vexWide  = regexp.MustCompile(`\b[YZ]\d+$`)
	vexXDst  = regexp.MustCompile(`\bX\d+$`)
	vexSkips = regexp.MustCompile(`^U?COMIS[SD]$`) // compares: the last operand is read, not written
)

// legacySSEWrites lists the instructions in amd64 assembly src that use the legacy SSE encoding to write an X register after a Y or Z
// register was written in the same function, with no VZEROUPPER between them. Such an instruction must keep the register's upper half, so
// it stalls on it: in a kernel's setup that costs more than the kernel's loop. The VEX form (VMOVD, VMOVQ, VMOVSD, ...) does not.
func legacySSEWrites(src string) []string {
	var out []string
	fn, wide := "", false
	for line := range strings.SplitSeq(src, "\n") {
		line, _, _ = strings.Cut(line, "//")
		for ins := range strings.SplitSeq(strings.TrimSuffix(strings.TrimSpace(line), "\\"), ";") {
			ins = strings.TrimSpace(ins)
			if m := vexText.FindStringSubmatch(ins); m != nil {
				fn, wide = m[1], false
				continue
			}
			op, _, _ := strings.Cut(ins, " ")
			op, _, _ = strings.Cut(op, "\t")
			switch {
			case op == "VZEROUPPER" || op == "VZEROALL":
				wide = false
			case strings.HasPrefix(op, "V") && vexWide.MatchString(ins):
				wide = true
			case wide && !strings.HasPrefix(op, "V") && vexXDst.MatchString(ins) && !vexSkips.MatchString(op):
				out = append(out, fn+": "+strings.Join(strings.Fields(ins), " "))
			}
		}
	}
	return out
}

func TestAsm_noLegacySSEWriteWithDirtyUpperHalves(t *testing.T) {
	const bad = "TEXT ·f(SB), NOSPLIT, $0\n\tVPXOR Y1, Y1, Y1\n\tMOVQ\tAX, X2 // c\n\tVZEROUPPER\n\tMOVQ AX, X3\n\tRET\n"
	if got := legacySSEWrites(bad); len(got) != 1 || got[0] != "f: MOVQ AX, X2" {
		t.Fatalf("the scan does not find a planted fault: %q", got)
	}
	files := 0
	err := filepath.WalkDir("..", func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() || !strings.HasSuffix(path, "_amd64.s") {
			return nil
		}
		src, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		files++
		for _, f := range legacySSEWrites(string(src)) {
			t.Errorf("%s: %s: use the VEX form (a V prefix); this one stalls on the dirty upper half", path, f)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if files == 0 {
		t.Fatal("no amd64 assembly found")
	}
}
