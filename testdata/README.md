# testdata

Golden fixtures for the Go test suite. The Python reference scripts that
produce them live under [`../scripts/`](../scripts/); the Go tests only
read these files, never write them.

## `golden.json`

Produced by `scripts/oracle/pin_inference.py`. 24 hand-picked cases. For each:

- input text
- WordPiece token strings and IDs (from HF tokenizer reference), `[UNK]` included
- `pooled_ids`: the IDs without the unknown token, which is what the reference pools
- per-token weights (from the `weights` tensor)
- ground-truth output vector (from a single-text `StaticModel.encode()`)
- three candidate pooling-recipe outputs (for debugging)

The top level records `unk_token_id` (the id the reference removes before
pooling) and `generator` (the `model2vec`, `tokenizers` and `numpy` versions
that wrote the file).

The empty-string and all-`[UNK]` rows have `ground_truth: null` and a
`degenerate_ground_truth` flag — the Go golden test asserts the
zero-vector contract for those directly rather than via cosine. An
all-`[UNK]` row also has `ground_truth_is_zero`, set when the reference
returned the zero vector.

To regenerate (from repo root, with `.venv/` bootstrapped — `model2vec`,
`safetensors`, `tokenizers`, `huggingface_hub`, `numpy`):

```bash
.venv/bin/python scripts/oracle/pin_inference.py
cp scripts/ken_golden.json testdata/golden.json
```

With `AIKIT_MODEL_DIR` set, the script reads the model from that directory
and downloads nothing:

```bash
AIKIT_MODEL_DIR=testdata/model HF_HUB_OFFLINE=1 .venv/bin/python scripts/oracle/pin_inference.py
```

(The script's own output filename is a pre-extraction leftover — it still
writes `scripts/ken_golden.json`, not `aikit_golden.json`; the `cp` step is
not optional.)

## `parity.jsonl` (gitignored)

Produced by `scripts/oracle/parity_dump.py`. The 100k-input corpus-scale
tokenizer parity fixture. Run the `parity`-tagged Go test against it:

```bash
.venv/bin/python scripts/oracle/parity_dump.py
go test -tags=parity ./embed/ -run TestParity -v
```

## `model/` (gitignored, per-machine)

A local snapshot of `minishlab/potion-code-16M` for tests that exercise
the full inference pipeline (the golden cosine assertion, and the parity
harness). Tests read `testdata/model/` directly and `t.Skip()` when it's
absent — CI without HF access stays green.

```bash
huggingface-cli download minishlab/potion-code-16M \
    tokenizer.json config.json model.safetensors \
    --local-dir testdata/model
```

aikit itself has no model-fetching CLI of its own; a symlink into an
existing local cache (e.g. `~/.cache/huggingface/...`) works equally well
as long as `testdata/model/` resolves to the three files above.

## `repo/`

The polyglot smoke fixture (tiny files in Python/Go/TypeScript/Java/Rust
plus a markdown stub). Used by chunker tests and the search/MCP
integration tests.
