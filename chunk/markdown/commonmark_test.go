package markdown

import (
	"fmt"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/chunk"
)

// CommonMark: a backtick fence's info string may not contain a backtick, so a
// paragraph line that merely STARTS with a triple-backtick inline code span is
// not a fence. Treating it as one opens a fence that nothing closes, and every
// heading after it is swallowed: the rest of the document is one chunk.
func TestChunk_inlineTripleBacktickIsNotAFence(t *testing.T) {
	var sb strings.Builder
	sb.WriteString("# Install\n\n```npm install foo``` installs the package.\n\n")
	for i := range 40 {
		fmt.Fprintf(&sb, "## Section %d\n\n%s\n\n", i, strings.Repeat("Some prose for this section. ", 10))
	}
	src := []byte(sb.String())
	chunks, err := New().Chunk(src, "markdown", 500)
	if err != nil {
		t.Fatal(err)
	}
	maxLen := 0
	for _, ch := range chunks {
		maxLen = max(maxLen, len(ch.Text))
	}
	if len(chunks) < 40 {
		t.Errorf("document of %d bytes with 41 headings and no code fence produced %d chunk(s) (largest %d bytes, chunkSize 500): "+
			"the inline ```code``` span on line 3 was taken for an opening fence", len(src), len(chunks), maxLen)
	}
}

// A fenced code block nested in a list item is indented by the item's content
// offset (4 spaces under "1.  " / a nested bullet). The scanner refuses a fence
// at 4+ spaces but still accepts a heading at ANY indent, so a shell comment in
// that code block becomes a section boundary and the fence is cut in two.
func TestChunk_indentedHashIsNotAHeading(t *testing.T) {
	src := "# Setup\n\n" +
		"1.  Install the dependencies:\n\n" +
		"    ```bash\n" +
		"    # install deps\n" +
		"    pip install foo\n" +
		"    ```\n\n" +
		"2.  Done.\n"
	chunks, err := New().Chunk([]byte(src), "markdown", 1500)
	if err != nil {
		t.Fatal(err)
	}
	for i, ch := range chunks {
		if strings.HasPrefix(ch.Text, "    # install deps") {
			t.Errorf("chunk %d starts INSIDE the fenced code block, at source line %d %q (a shell comment taken for an ATX heading); %d chunks", i, ch.StartLine, strings.SplitN(ch.Text, "\n", 2)[0], len(chunks))
		}
	}
	// the same with a plain 4-space indented code block
	src2 := "# Setup\n\nRun:\n\n    # install deps\n    pip install foo\n\nDone.\n"
	chunks2, err := New().Chunk([]byte(src2), "markdown", 1500)
	if err != nil {
		t.Fatal(err)
	}
	if len(chunks2) != 1 {
		t.Errorf("indented code block: %d chunks, want 1 (the 4-space-indented '# install deps' is code, not a heading); second chunk starts at line %d", len(chunks2), chunks2[len(chunks2)-1].StartLine)
	}
}

// TestChunkFile_everyMarkdownExtension: chunk.ChunkFile routes by
// chunk.Language, so every extension IsMarkdownPath recognizes, in any case,
// must reach the markdown chunker and chunk exactly as a .md file does.
func TestChunkFile_everyMarkdownExtension(t *testing.T) {
	var sb strings.Builder
	for i := range 30 {
		fmt.Fprintf(&sb, "## Section %d\n\nprose line one\nprose line two\n\n", i)
	}
	src := []byte(sb.String())
	want, err := chunk.ChunkFile("markdown", "doc.md", src, 200)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"doc.mdx", "doc.markdown", "DOC.MDX"} {
		if !IsMarkdownPath(name) {
			t.Fatalf("IsMarkdownPath(%q) = false", name)
		}
		got, err := chunk.ChunkFile("markdown", name, src, 200)
		if err != nil {
			t.Fatal(err)
		}
		same := len(got) == len(want)
		for i := 0; same && i < len(got); i++ {
			same = got[i].Text == want[i].Text
		}
		if !same {
			var cat strings.Builder
			for _, c := range got {
				cat.WriteString(c.Text)
			}
			t.Errorf("ChunkFile(\"markdown\", %q): %d chunks (first spans lines %d-%d; concatenation == source: %v); the same bytes as doc.md give %d heading-bounded chunks (first spans lines %d-%d)",
				name, len(got), got[0].StartLine, got[0].EndLine, cat.String() == string(src), len(want), want[0].StartLine, want[0].EndLine)
		}
	}
}

// TestScanLines_indentedFourColumnsIsNotAHeading: at four or more columns of
// indent (a tab counts as four) neither an ATX heading nor a setext underline is
// recognized; at three it still is.
func TestScanLines_indentedFourColumnsIsNotAHeading(t *testing.T) {
	cases := []struct {
		line string
		want lineKind
	}{
		{"   # h", lineHeadingATX},
		{"    # h", lineText},
		{"\t# h", lineText},
		{"  \t# h", lineText},
		{"   ---", lineSetextUnderline},
		{"    ---", lineText},
		{"\t===", lineText},
	}
	for _, c := range cases {
		if got := classifyContentLine([]byte(c.line)); got != c.want {
			t.Errorf("classifyContentLine(%q) = %v, want %v", c.line, got, c.want)
		}
	}
}

// TestDetectCodeFence_backtickInInfoString: a backtick run followed by another
// backtick on the line is an inline code span, not a fence; a tilde fence may
// carry backticks in its info string.
func TestDetectCodeFence_backtickInInfoString(t *testing.T) {
	cases := []struct {
		line   string
		wantCh byte
	}{
		{"```go", '`'},
		{"```", '`'},
		{"```npm install foo``` installs it", 0},
		{"``` a`b", 0},
		{"~~~ a`b", '~'},
	}
	for _, c := range cases {
		if ch, _ := detectCodeFence([]byte(c.line)); ch != c.wantCh {
			t.Errorf("detectCodeFence(%q) = %q, want %q", c.line, ch, c.wantCh)
		}
	}
}
