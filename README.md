# aikit — a pure-Go retrieval toolkit

Composable building blocks for code/document retrieval and reranking, in **pure
Go with no cgo** in the core (stdlib + `golang.org/x/text` and `golang.org/x/sys` only). Chunk text,
embed it, search it lexically and semantically, fuse the rankings, and rerank
with a transformer reranking model — each package is small, independently
importable, and parity-tested against a Python reference.

The dependency DAG is shallow, and a test pins it
([`docs/architecture.md` § Package DAG](docs/architecture.md#package-dag)): `topk`, `fuse`, `chunk` and `mmap`
import no other aikit package, the indexes and kernels sit one or two imports above them, and nothing is more
than four deep. `encoder` requires `embed` + `linalg`; the SPLADE expansion head is its own package,
`encoder/splade`, which adds `sparse`. The one heavier dependency — `gotreesitter` (pure-Go, but a
large embedded-grammar payload) — is quarantined in the separate
`chunk/treesitter` submodule, so importing the core never pulls it in.

> **Generation lives in [`goinfer`](https://github.com/townsendmerino/goinfer).**
> The decoder-only LLM runtime (Gemma 3 / Qwen / Llama …), its SentencePiece/
> byte-level tokenizers, constrained decoding, and the optional WebGPU (cgo)
> backend were split out so aikit stays a small, cgo-free retrieval library.
> goinfer depends inward on aikit (`embed`, `linalg`).

> **Moved to goinfer: the vision and audio towers and the GPU tower backends (2026-10-26).**
> These paths are frozen at the tags the move copied from, root **`v1.75.0`** and **`gpu/v0.35.0`**.
> No code change lands on them in aikit after those tags, only the notices below; their development
> continues in goinfer as internal packages, which cite these tags as their provenance.
>
> | aikit path | frozen at | continues in goinfer as |
> |---|---|---|
> | `vision` | `v1.75.0`; **removed from aikit with the `linalg` surface rework** | `internal/vision` |
> | `audio` | `v1.75.0`; **removed from aikit in v1.77.0** | `internal/audio` |
> | `gpu` (the device module) | `gpu/v0.35.0` | `backend/cuda/internal/gpudev` and `backend/metal/internal/gpudev`; aikit's stays, below |
> | `gpu/qwencuda`, `gpu/visioncuda` | `gpu/v0.35.0` | the `backend/cuda` module |
> | `gpu/qwenmetal`, `gpu/visionmetal` | `gpu/v0.35.0` | the `backend/metal` module |
> | `gpu/webgpu` | `gpu/v0.35.0` | retired, not carried over (owner, 2026-10-26: nothing imported it, and goinfer's `gpu` module has its own WGSL shaders) |
>
> `vision` was in the Hard tier and is removed anyway (decided 2026-11-24): it moved into goinfer, was frozen
> since v1.76.0, and nothing imports it; a build that still imports `aikit/vision` keeps working on the tags
> before its removal. `audio` was Experimental: it carried its notice in v1.76.0 and is removed in the next minor,
> v1.77.0. A build that still imports `aikit/audio` keeps working on v1.76.x and earlier. The four tower
> backends and `gpu/webgpu` are retired, get no further tags, and were deleted from the tree on 2026-11-10.
> Their existing tags keep resolving, so a build pinned to one is unaffected.
> `gpu/anncuda`, `gpu/annmetal`, `gpu/enccuda` and `gpu/encmetal` stay in aikit and keep building on
> the frozen `gpu/v0.35.x` device module, which gets fixes only. `linalg`, `embed`, `encoder`, `mmap`
> and the retrieval packages are unaffected, and existing tags keep working. The plan is goinfer's
> `docs/completed/task-subsystems-2026-10.md`, Track AX; aikit's side is `docs/task-ax4-retire-moved-2026-10.md`.

## Packages

| Package | Purpose | Deps (beyond stdlib) |
|---|---|---|
| `topk` | bounded min-heap top-K selector (generic) | — |
| `ann` | cosine ANN over a dense matrix — exact flat scan + approximate HNSW graph | `linalg`, `linalg/bitvec`, `mmap`, `topk` |
| `bm25` | identifier-aware BM25 lexical index (Lucene-variant); `Tokenize` (code) + `TokenizePlain` (general text) | `mmap`, `topk` |
| `fuse` | rank fusion (RRF) + relative-score fusion (RSF) — blend lexical + dense rankings for hybrid search | — |
| `hybrid` *(Experimental)* | thin, opt-in wrapper around "retrieve dense + lexical, then `fuse.RRF`" — composes already-built indices, doesn't build/embed/tokenize/rerank | `ann`, `bm25`, `fuse` |
| `sparse` | learned-sparse (SPLADE) retrieval — inverted index + sparse-dot scoring over vectors from `encoder/splade` (in-process) or precomputed | `topk` |
| `late` *(Experimental)* | ColBERT-style late-interaction (MaxSim) reranking over pre-computed per-token vectors (`encoder.Model.EncodeTokens`) — a shortlist reranker, not a corpus-scale index | `linalg`, `topk` |
| `bench` | reproducible recall + latency harness for the dense indexes (Flat / HNSW / FlatI8) — Experimental tooling | `ann` |
| `linalg` | SIMD `f32` dot/matmul (NEON on arm64, AVX2/FMA on amd64) + int8/int4 quant kernels | `mmap` |
| `linalg/bitvec` | binary vectors: sign-bit packing of f32 rows and Hamming distance over packed rows (POPCNT, NEON) | — |
| `linalg/attn` | attention kernels: the f64-accumulating QK and AV matmuls (f32 and binary16 caches, per head and grouped) and the fused attention tile | `linalg/elem` |
| `linalg/elem` | elementwise kernels: exp, tanh, erf, SiLU, GELU and softmax, scalar and in-place forms, and the contract forms (every multiply-add fused, the same bits on every architecture) | — |
| `mmap` | read-only file mapping + `madvise` residency hints + a demand-signal-agnostic `SpanCache` (LRU spans under a byte budget) — the substrate the `ann`, `bm25`, `embed` and `linalg` mmap loaders sit on; cgo-free, `!unix` heap fallback | `golang.org/x/sys` *(darwin only)* |
| `safetensors` | zero-copy / mmap and `fs.FS` safetensors container reader + typed tensor accessors | `mmap` |
| `gguf` | GGUF v2/v3 container reader (single & split shards) + Q4_K / Q6_K / IQ / MXFP4 dequantization | `mmap`, `golang.org/x/sys` *(amd64 only)* |
| `tokenizer` | WordPiece, BPE, and Unigram tokenizers (`tokenizer.json`) | `golang.org/x/text` |
| `embed` | Model2Vec static-embedding inference + L2-norm + Matryoshka truncation | `safetensors`, `tokenizer` |
| `encoder` | BERT/RoBERTa/XLM-R/GTE/nomic-bert(+MoE) embedder family (12 certified models, `docs/embedder-coverage.md`, incl. CodeRankEmbed) + cross-encoder reranker — transformer inference with pluggable matmul `Backend` | `embed`, `linalg`, `linalg/elem`, `safetensors`, `tokenizer` |
| `encoder/splade` | SPLADE learned-sparse expansion (BERT + masked-LM head → `sparse.SparseVec`) | `encoder`, `linalg`, `linalg/elem`, `safetensors`, `sparse` |
| `chunk` | language-aware chunker registry + `regex`, `markdown`, `line` chunkers | — |
| `gpu` *(Experimental, darwin+linux; separate modules)* | cgo-free native-GPU device substrate — `Device`/`Buffer`/`Queue`/`Pipeline`/`Encoder` over Metal (darwin, runtime MSL compiler) or CUDA (linux, embedded PTX); the GPU analogue of `linalg`'s CPU role. Frozen on `gpu/v0.35.x`, fixes only. 4 one-backend-per-module leaves plug into 2 seams: `anncuda`/`annmetal` → `FlatI8.EnableGPU`; `enccuda`/`encmetal` → `encoder.RegisterBackend("cuda"/"metal", …)`. The tower backends (`qwencuda`/`qwenmetal`, `visioncuda`/`visionmetal`) moved to goinfer and were deleted here; their tags still resolve. Device tests are hand-run (no GPU CI); the default aikit build never imports any of them and stays pure-Go. See [`examples/gpu-ann`](examples/gpu-ann) for the `FlatI8.EnableGPU` seam end to end. | `github.com/ebitengine/purego` *(darwin)*, `github.com/eitamring/gocudrv` *(linux)* |
| `chunk/treesitter` *(submodule)* | tree-sitter-backed syntactic chunker | `gotreesitter`, `…/aikit/v2` |

`chunk/treesitter` is a **separate Go module** (`…/aikit/chunk/treesitter/v2`) so the
`gotreesitter` dependency is opt-in: `go get …/aikit/chunk/treesitter/v2` only when
you want syntactic chunking; the core stays dependency-light.

## Quick start — hybrid RAG retrieval

A runnable end-to-end pipeline (chunk → embed → ANN + BM25 → RRF fuse →
cross-encoder rerank → top-K) lives in [`examples/rag/`](examples/rag). The shape:

```go
// Lexical (BM25) and dense (ANN over embeddings) each rank the chunks…
lex := bm25Index.TopK(bm25.Tokenize(query), 50)
den := annIndex.Query(queryVec, 50)
// …fuse the two rankings (rank-based, no score-scale juggling)…
fused := fuse.RRF(fuse.DefaultK,
    fuse.Keys(lex, func(r bm25.Result) int { return r.Doc }),
    fuse.Keys(den, func(h ann.Hit) int { return h.Index }))
// …then rerank the fused shortlist with the encoder for final order.
```

The retrieve-then-fuse half of that (everything above the rerank line) is one
call via [`hybrid.Retriever`](hybrid) if you'd rather not hand-wire it:
`hybrid.New(annIndex, bm25Index).Query(queryVec, bm25.Tokenize(query), 50)`.
Purely a convenience — `examples/rag` above is unaffected and still hand-wires
it, and `hybrid` builds neither index nor reranks; see its package doc.

`encoder`'s matmul routes through a `Backend`; the default is pure-Go SIMD CPU.
A WebGPU backend can be slotted in by importing `goinfer/backend/webgpu` under `-tags gpu`
— without aikit ever importing cgo.

For the zero-deploy story, [`examples/embedded-corpus/`](examples/embedded-corpus)
is a single self-contained binary that `//go:embed`s the Model2Vec model, a prebuilt
int8 index, and the corpus, and answers Go/aikit questions over hybrid (dense +
lexical) search with **no external files** and ~50 ms startup — the
`//go:embed`-a-corpus lane no Python or ONNX stack reaches.

For the third retrieval signal, [`examples/splade/`](examples/splade) runs
learned-sparse (SPLADE) retrieval on its own (chunk → SPLADE expand → sparse
index → query → top-K) — the in-process, no-Python pipeline behind the
"learned-sparse" column in the capability matrix below. It composes into a
fused hybrid search the same way `examples/rag`'s dense and lexical signals
do, via `fuse.Keys(sparseHits, func(h sparse.Hit) int { return h.Index })`.

[`examples/colbert/`](examples/colbert) swaps `examples/rag`'s final rerank
stage for ColBERT-style late interaction: the same fused dense+lexical
shortlist, reranked by `late.Index`'s MaxSim (every candidate keeps its own
per-token vectors — `encoder.Model.EncodeTokens`, built for exactly this — and
each query token independently finds its best-matching document token) instead
of `encoder.CrossEncoder`'s one joint forward per pair. Run both examples on
the same query to compare.

[`examples/gpu-ann/`](examples/gpu-ann) is the native-GPU path
(`docs/task-native-gpu.md`) made visible: the same `ann.FlatI8` int8 index,
queried once on the CPU and once with `EnableGPU()`, checking the two agree
exactly and timing both. It's its own Go module (like `examples/embedded-corpus`)
since the GPU backends pull in `purego`/`gocudrv`, exactly what the core
module's cgo-free promise keeps out — see "Platforms" below. Needs no model:
`FlatI8` just quantizes whatever vectors it's given, so this runs on synthetic
data. Run on both backends this repo ships:

- **Metal** (M1 Pro — the same chip `gpu/annmetal`'s own kernel comments cite
  for their bench numbers, an integrated GPU): `cd examples/gpu-ann && GOWORK=off go run .` (1M
  vectors, dim 256, 256 queries) came out close to parity with the CPU across
  repeated one-shot runs — roughly 0.97–1.2×, not the larger wins
  `docs/task-native-gpu.md` reports from its own (presumably iterated/averaged)
  benchmark harness — while a small corpus (`-n 50000 -queries 8`) has the GPU
  clearly **losing** (dispatch overhead dominates).
- **CUDA** (a discrete RTX 2070 SUPER, verified over SSH): the same run
  measured **~69× over CPU** at 1M vectors, and still **~20× at 50k vectors /
  8 queries** — the small-scale regime where the integrated Metal GPU above
  loses outright. A discrete GPU's dispatch overhead is proportionally far
  smaller against its own much higher raw throughput, so "GPU loses below some
  N" is a property of the *hardware class*, not a fixed threshold in the code.

Both backends are correct, not just directionally plausible: every run's GPU
top-k was bit-identical to the CPU's, on both machines, at every scale tried —
this example checks that itself, and `gpu/anncuda`'s own test suite (run on
the same box) adds a much more exhaustive parity gate on top. The real lesson
here is the tradeoff `gpu/annmetal`'s large-N gating exists for, and that it's
hardware-dependent, not a cherry-picked best number from either box.

---

## Platforms

The core is pure Go (no cgo) and builds + tests on **Linux, macOS, and Windows**
(amd64 and arm64) — CI covers all three. SIMD acceleration in `linalg` uses NEON
on arm64 and AVX2/FMA on amd64 (runtime-detected, scalar fallback otherwise), on
every OS.

The mmap-backed loaders (`safetensors.OpenSafetensorsMmap`, `gguf.OpenGGUFMmap`) use real
memory-mapping on unix and **fall back to a heap read on Windows** — identical
API and results, just without OS-page-cache sharing (so a large checkpoint costs
heap RAM there). The non-mmap loaders (`safetensors.OpenSafetensors*`) are heap-backed on
every platform.

The only cgo in the ecosystem is the optional WebGPU backend (`goinfer/backend/webgpu`), which needs a C toolchain. `chunk/treesitter` (`gotreesitter`) is
pure-Go too — it's a separate opt-in module only because of its large embedded
grammars, not cgo. The core pulls in neither.

---

## How aikit compares

Measured against pure-Go ANN libraries on **real Model2Vec embeddings** (N=8000,
dim 256, M=16, EfSearch=64, k=10; recall@10 vs exact cosine). Reproduce with
[`benchmarks/`](benchmarks/) — `cd benchmarks && GOWORK=off go run .` — which also
documents the methodology and why synthetic vectors can't measure recall@k.

| index | recall@10 | p50 latency | index memory |
|---|---|---|---|
| **aikit HNSW** | **0.995** | 0.085 ms | ~2 MB |
| **aikit FlatI8** (int8) | **0.995** | 0.13 ms | ~2 MB |
| aikit Flat (exact) | 1.000 | 0.28 ms | ~0 MB (zero-copy) |
| [coder/hnsw](https://github.com/coder/hnsw) | 0.22 † | 0.058 ms | ~8 MB |
| [chromem-go](https://github.com/philippgille/chromem-go) (exact) | 1.000 | 3.77 ms | ~4 MB |

**FlatI8 is the standout** — 0.995 recall at near-exact latency and ¼ the float32
memory. † coder/hnsw's recall is *structurally* construction-limited on clustered
real embeddings (flat across search-ef 64→800; only ~0.4 even at M=64); it uses
plain greedy neighbor selection, whereas aikit defaults to the **Algorithm-4
diversity heuristic** built for exactly this case. Verified fair (canonical API,
correct distance, full k, finds the right region) — see the
[benchmark notes](benchmarks/README.md#reading-the-table).

### Capability matrix

| | cgo-free | model inference | image embed | exact | ANN graph | int8 | persistence | lexical + hybrid | learned-sparse | static binary |
|---|---|---|---|---|---|---|---|---|---|---|
| **aikit** | ✅ | ✅ Model2Vec + CodeRankEmbed | — (moved to goinfer) | ✅ Flat | ✅ HNSW (Alg-4) | ✅ FlatI8 | ✅ HNSW | ✅ BM25 + RRF/RSF | ✅ sparse | ✅ **1.8 MB** |
| coder/hnsw | ✅ | — | — | — | ✅ | — | ✅ | — | — | ✅ |
| chromem-go | ✅ | via external API | — | ✅ | — | — | ✅ | — | — | ✅ |
| Bleve v2 | dense needs cgo (faiss) | — | — | — | ✅ vector | — | ✅ | ✅ full-text | — | dense: ✗ |
| hugot | ✗ (ONNX Runtime) | ✅ HF pipelines | ✗ (ONNX) | — | — | — | — | — | — | ✗ |

aikit is the only one of these that ships the **whole pipeline** — local model
inference *and* dense + lexical + sparse retrieval *and* fusion — in a single
**1.8 MB pure-Go static binary** (`CGO_ENABLED=0`, the full `ann`+`bm25`+`fuse`+
`embed` surface). hugot covers inference but needs a cgo backend (the ONNX Runtime
native library); the vector DBs cover indexing but not inference. The
`//go:embed`-a-corpus, zero-deploy story is the lane no Python or ONNX stack reaches.

### Retrieval quality on a standard benchmark

On the **BeIR/scifact** test set (a canonical BEIR task), aikit — `potion-retrieval-32M`
embeddings + exact Flat cosine — scores **nDCG@10 0.638** (300 queries, 5183 docs).
That's a cross-referenceable number: SciFact + nDCG@10 is the standard MTEB/BEIR
protocol (the model's overall MTEB retrieval score is 35.06), and 0.638 is right where
a strong static retriever lands — near all-MiniLM-L6-v2's own SciFact nDCG@10, at a
fraction of the cost and pure-Go. Reproduce: `scripts/fixtures/prep_beir.py`, then
`cd benchmarks && GOWORK=off go run ./beir`.

### Inference throughput (vs hugot)

aikit runs the transformer paths — the MiniLM bi-encoder and the cross-encoder — in
pure Go. all-MiniLM-L6-v2 encodes short queries at **~22 texts/sec (≈46 ms/text, single
thread)**; at the full 256-token context the per-token rate climbs to **~710 tokens/sec
(≈360 ms/text)**. The gain is mostly PARALLELISM, not per-call amortization: at
256 tokens every linear clears `parallelThreshold` and row-splits across cores
(`encoder/parallel.go`), where a short query does not and really is single-threaded.
The cache-blocked GEMM (`linalg.MatmulBT`) is what each core then runs. All on CPU with no ONNX Runtime, no
GPU, `CGO_ENABLED=0`; concurrent encoding scales ~linearly across cores. (Primary dense retrieval uses Model2Vec static embeddings —
microseconds per text, the table above; the transformer path is the higher-fidelity
reranking/embedding step over a shortlist.) Measure it: `cd benchmarks && GOWORK=off go
run ./inference`.

The contrast with [hugot](https://github.com/knights-analytics/hugot) is a deployment
tradeoff, not a raw-speed one. hugot's fast CPU backend is ONNX Runtime — a native
shared library + cgo — and *is* faster than pure Go; it also ships a pure-Go GoMLX
backend its docs scope to "simpler workloads / smaller models." aikit's bet runs the
other way: no runtime to install, link, or version — one static binary that already
holds the model. Same checkpoint on both sides, so it's apples-to-apples on quality;
the difference is what you deploy.

---

## Stability tiers

Two tiers define aikit's compatibility promise: the Hard tier follows semver
(no breaking change before a v3.0), verified by `apidiff` on every tagged
release (`tools/releasegate`, enforced since v1.0 — see `RELEASING.md`); the
Experimental tier is explicitly excluded from that promise and may change in
any release until it graduates. v2.0.0 made breaking changes
(see the [CHANGELOG](CHANGELOG.md)); the promise below is the v2 line's.

### Hard — the semver-covered surface

No breaking change before a v3.0. This is the API to build on.

- `topk.Selector[T]`, `topk.New`, `topk.Selector.Threshold`
- `ann.New`, `ann.Flat.Query`, `ann.Hit`
- `bm25.Build`, `bm25.Index`, `bm25.Result`, `bm25.Tokenize`
- `fuse.RRF`, `fuse.RRFWeighted`, `fuse.Keys`, `fuse.Result`
- `embed.Load`, `embed.LoadFromFS`, `embed.StaticModel`, `embed.StaticModel.EncodeBatch`
- `tokenizer` — the whole package (in `embed` until v2.0.0)
- `safetensors` — the container reader, in `embed` until v2.0.0, less the mmap
  openers and members listed as Experimental below
- `encoder.Load`, `encoder.LoadFromFS`, `encoder.Model`, `encoder.Encoder` interface
- `chunk.Chunker` interface; `chunk.{Chunk, Register, Get, Names, ChunkFile, Language}`
- Concrete chunker names registered under `regex`, `markdown`, `treesitter`
- `encoder.Backend`, `encoder.RegisterBackend`, `encoder.NewBackend` — the
  matmul-provider seam, public since v0.4.0. goinfer's WebGPU backend
  (`backend/webgpu/register.go`) registers through it.
  **Graduated 2026-08-18.**
- `mmap` — the whole package. In aikit since v1.9.0 (12 minors survived);
  goinfer imports it in 4 non-test files. **Graduated 2026-08-18.**
- `linalg`'s `WeightMat` door, from v1.80.0 (the release that carries the
  surface rework, a break inside v1): the types `linalg.WeightMat` (its methods
  with it), `linalg.Workspace`, `linalg.Kind`, `linalg.Layout`, `linalg.BatchOp`,
  `linalg.ActQ` and `linalg.Kernels`; `linalg.Dot`, `linalg.MatmulBT`,
  `linalg.MatmulBTInto` and `linalg.MatmulBTBatchInto`; the constructors
  `linalg.WrapF32`, `linalg.WrapF16`, `linalg.WrapBF16`, `linalg.WrapInt8`,
  `linalg.WrapInt4`, `linalg.WrapQ4K`, `linalg.WrapQ5K`, `linalg.WrapQ6K`,
  `linalg.QuantizeInt8`, `linalg.QuantizeInt4`, `linalg.QuantizeF16`,
  `linalg.QuantizeBF16`, `linalg.RepackInt4InPlace` and
  `linalg.PreferredInt4Layout`; the constants `linalg.KindNone`, `linalg.KindF32`,
  `linalg.KindF16`, `linalg.KindBF16`, `linalg.KindInt8`, `linalg.KindInt4`,
  `linalg.KindQ4K`, `linalg.KindQ5K`, `linalg.KindQ6K`, `linalg.LayoutCanonical`,
  `linalg.LayoutRow4` and `linalg.LayoutSplitHalf`; and `linalg.ActiveKernels` and
  the process defaults `linalg.SetParallelThreshold`, `linalg.SetParallelWidth`
  and `linalg.SetActQuantGroup`. The gate checks exactly these names
  (`tools/releasegate`'s `hardSyms`), from the release after v1.80.0.

### Experimental — outside the semver promise

Young, tuning-driven surfaces that are **explicitly excluded from the
compatibility promise**: they may change in any release (minor or patch).
Supported and useful — but pin a version, or prefer the Hard-tier equivalent,
if you need stability. Each graduates to the Hard tier once an external
consumer uses it in production, organically found (not chased), for two-plus
consecutive quiet minors — `docs/internal/roadmap.md` §2.7's trigger, not a
fixed schedule. Age alone doesn't graduate a surface: several entries below
have shipped since v0.4.0/v1.x with no reported break, but stay here because
no such consumer has surfaced yet.

- `linalg` outside the Hard list above, and the kernel packages `linalg/attn`,
  `linalg/elem` and `linalg/bitvec`: the kernels themselves, the reference and
  conversion functions, and the five raw-slice matmuls `linalg`'s package doc
  lists as exceptions. The whole of `linalg` was Experimental from 2026-11-24 to
  v1.80.0, while its surface rework removed and moved names; `linalg.Dot`,
  `linalg.MatmulBT` and the int8/int4 quant kernels had been Hard from
  2026-08-18. The `linalg` entries below record when each group was added.
- `ann.HNSW` / `ann.NewHNSW` / `ann.BuildHNSW` / `ann.Config` — the `Hit`/`Query`
  surface is stable, but graph internals and `Config` defaults may tune. Neighbor
  selection defaults to the diversity heuristic (Algorithm 4) for high recall on
  clustered data; `Config.SimpleNeighbors` opts back to plain M-nearest.
- `ann.HNSW.MarshalBinary` / `ann.Load` — index persistence (the
  `//go:embed`-an-index pattern). The serialized format is versioned from day one
  but stays Experimental until the graph internals settle.
- `ann.LoadHNSWMmap` — zero-copy mmap loader for HNSW: aliases the vectors and,
  from a v5 blob (v1.71.0), the graph and int8 scales too, so a mapped load
  costs almost no heap. Covered by `ann.Load`'s existing Experimental status
  above.
- `ann.FlatI8` / `ann.NewFlatI8` — int8-quantized dense index (¼ the memory,
  scored via the W8A8 kernel). Same `Hit`/`Query` shape as `Flat`; new surface, so
  Experimental.
- `ann.Config.Int8` — int8-quantized HNSW: ¼ the vector memory, built + searched +
  persisted in the integer domain (uses `linalg.DotI8`). Recall is unchanged on
  real embeddings (measured Δ0 vs f32). New surface, settling.
- `linalg.MatmulBTAcc64` — `MatmulBT` with float64 dot accumulation (bit-identical
  to a scalar f64 reference), for f32 reassociation error amplified downstream
  (attention → discrete MoE router). New surface.
- `ann.FlatI8.MarshalBinary` / `ann.LoadFlatI8` / `ann.LoadFlatI8Mmap` — int8-index
  persistence (the `//go:embed`-an-index pattern). `LoadFlatI8Mmap` is zero-copy
  (aliases the int8 codes from a read-only mapping for instant startup + page-cache
  sharing); `FlatI8.Close` releases it. Versioned format, settling alongside
  `FlatI8`.
- `Flat`/`HNSW`/`FlatI8` `.QueryFilter(q, k, keep)` — query-time logical-delete /
  live-set filter (the index stays immutable). New surface, settling.
- `bm25.TokenizePlain` — new general-text (Unicode word) analyzer alongside the
  code-tuned `Tokenize` (which stays the default); pick whichever fits the corpus.
- `bm25.Index.TopKBatch` — batch query API mirroring `ann.FlatI8.QueryBatch`'s
  work-stealing dispatch, for bulk workloads. New surface.
- `bm25.MarshalTokens` / `bm25.UnmarshalTokens` — a cache for the *tokenized
  corpus* (`Build`'s input), for callers who rebuild on load. Caches roughly
  half of BM25's measured cold-start cost (tokenization), while `Build` still
  runs. New surface, may be reworked or dropped.
- `ann.MappedBackend` — optional extension of the `FlatI8.EnableGPU` backend seam:
  a unified-memory backend (`gpu/annmetal`) reads a `LoadFlatI8Mmap` index's codes
  from the mapping instead of copying them. New in v1.71.0.
- `encoder.LoadBERTWithOptions` / `encoder.LoadGTEWithOptions` / `encoder.LoadOptions`
  / `encoder.WordEmbPrecision` — how the word-embedding table is held. Default
  `WordEmbNative`: the checkpoint's own precision, read from the mapping (an
  F16/BF16 table is a 16-bit view widened per row, no heap). Opt-in heap tables:
  f16 (cosine ≥ 0.9999999 vs f32) or per-row int8 (≥ 0.99992). New in v1.71.0.
- `safetensors.Tensor.Uint16s` — an F16/BF16 tensor's raw 16-bit patterns as a view
  (error when misaligned). New in v1.71.0.
- `bm25.Builder` (`NewBuilder`, `Add`, `N`, `Build`) — builds an `Index` one
  document at a time, so a build holds the index plus one document instead of
  the whole tokenized corpus; identical to `bm25.Build` (which is now a loop over
  it). New in v1.71.0.
- `bm25.Index.WriteTo` / `bm25.ReadIndex` / `bm25.LoadIndexMmap` /
  `bm25.Index.Close` — the saved index (roadmap N4). `LoadIndexMmap` reads the
  postings arena straight from the mapping (no copy, no decode); every load
  validates the file and returns `bm25.ErrFormat` for a bad one. Format version
  1; later versions keep reading it (see "Serialized blob formats"). New in
  v1.71.0.
- `fuse.RSF` / `fuse.RSFWeighted` / `fuse.Scored` / `fuse.Scores` — new
  relative-score fusion alongside the rank-based `RRF`; new surface, settling.
- `embed.Truncate` — new Matryoshka (MRL) embedding truncate + L2-renormalize
  helper; pairs with `ann.FlatI8` for compounded memory reduction.
- `sparse` — the whole package is new (learned-sparse / SPLADE retrieval). The
  `SparseVec` / `Index` / `Query` shape is settled; `splade.SPLADE` (below) now
  provides the in-process masked-LM expansion head, closing the index+scorer
  package end-to-end. Stays Experimental — new surface, settling.
  `sparse.Index.QueryBatch` (batch query API, mirroring `bm25.Index.TopKBatch`
  above) is covered by the same status.
- `encoder.LoadQ8` / `encoder.ModelQ8` / `encoder.WeightsQ8` /
  `encoder.LayerWeightsQ8` (int8 quant) — alternate precision path.
- `encoder.LoadBERT` / `encoder.BERT` / `BERT.Encode` — MiniLM-class BERT encoder
  (learned positions + GELU FFN + mean pooling), cgo-free, parity-pinned to
  all-MiniLM-L6-v2 (cosine 1.0). New surface, settling.
- `splade.Load` / `splade.SPLADE` / `SPLADE.Expand` (`encoder/splade`) — in-process SPLADE
  learned-sparse expansion (BERT + masked-LM head → `sparse.SparseVec`), parity 1.0
  vs the reference. Closes the `sparse` loop end-to-end. New surface.
- `encoder.LoadCrossEncoder` / `encoder.CrossEncoder` / `CrossEncoder.Score` — BERT
  cross-encoder reranker (scores a query/document pair → relevance logit), parity-
  pinned to ms-marco-MiniLM-L-6-v2. The cross-encoder half of reranking. New surface.
- The mmap openers, `safetensors.OpenSafetensorsMmap` and
  `safetensors.OpenSafetensorsShardedMmap`.
- `ann.FlatBinary` / `ann.NewFlatBinary` / `ann.NewFlatBinaryOverquery` /
  `ann.DefaultOverquery` — binary (SimHash) prefilter + exact **float32** rerank,
  13–26× end-to-end over `FlatI8`. Recall is ≈1.0 on real embeddings but it is an
  **approximate** first stage, and `DefaultOverquery = 16` is a tuning constant
  chosen from a measured recall curve — both may move. Same `Hit`/`Query` shape as
  `Flat`; new surface, so Experimental, like `FlatI8` before it.
- `ann.FlatBinaryI8` / `ann.NewFlatBinaryI8` / `ann.NewFlatBinaryI8Overquery` —
  the same binary prefilter composed with `FlatI8`'s int8 rerank instead of
  `FlatBinary`'s float32 one: dim/8 + dim bytes per vector rather than dim/8 +
  4·dim, compounding the memory win on top of the same prefilter throughput gain.
  Recall is 1.0000 on the real Model2Vec corpus at `DefaultOverquery` (int8
  quantization costs essentially nothing beyond the prefilter's own
  approximation on real embeddings — same finding `FlatI8` itself made). Same
  `Hit`/`Query` shape as `FlatBinary`; shares its prefilter code exactly
  (`binaryPrefilter`), so the two never drift independently. New surface,
  Experimental.
- `ann.HNSW.WriteTo` / `ann.FlatI8.WriteTo` — streaming serialization
  (`io.WriterTo`), avoiding `MarshalBinary`'s full second copy of the index. They
  emit byte-identical output to `MarshalBinary` and inherit its tier: the format is
  versioned but stays Experimental until the graph internals settle.
- `embed.LoadMmap` — memory-mapped Model2Vec load. Peak heap falls 5.8×; time to
  first result rose 17% on nobara (linux/amd64, July) and fell 26% on an M1 Pro
  (October, warm cache). Since v1.71.0 it is also what `embed.LoadFromFS` does for
  a model on disk (an `os.DirFS`); `embed.LoadFromFSHeap` keeps the heap read.
  Experimental, as are `LoadFromFSHeap` and `StaticModel.Close`; the returned
  `*StaticModel` is the Hard-tier type.
- `safetensors.SafetensorsFile.ReleaseTensors` — advisory release of a consumed tensor's
  resident pages. **Explicitly Experimental despite living on a Hard-tier type**,
  because its observable effect is platform-conditional: it is a no-op on
  heap-backed files and on every OS but Linux (macOS does not honour
  `MADV_DONTNEED` for a read-only file-backed mapping). Freezing a method whose
  behaviour is "nothing" on some platforms is not a promise worth making yet.
- `safetensors.Tensor.SubF32` — zero-copy element sub-range of a tensor, for widening or
  quantizing a fused stack one slice at a time. Aliasing and lifetime rules match
  `Float32s`; new surface.
- `safetensors.Tensor.SubF32Transposed` — the same read for a slice stored with its two
  axes swapped: one `[rows, cols]` matrix of the stack, returned transposed in a
  fresh slice. Experimental with `SubF32`.
- `gguf.GGUFFile.LowBitRaw` — a low-bit GGUF tensor's raw blocks and ggml type
  name (`Q2_0`, `MXFP4`, `NVFP4`, `IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`), aliasing
  the mapping, for `linalg.WrapGGML`. New surface.
- `encoder.CrossEncoder.ScoreBatch` — the batch form of `CrossEncoder.Score`
  (7.56× over a `Score` loop at 50 documents, bit-identical scores). Covered by
  `CrossEncoder`'s existing Experimental status; listed here so the batch API is
  not read as a separate promise.
- `linalg`'s v1.15.0 additions (the scalar forms, `ExpF32Into`/`GELUInto`/`SiLUInto`/`SoftmaxRowInto`/`SoftmaxRowScaledInto`,
  `PackSignBits`, `QuantizeActivationsInto` and `HasFusedQ8Kernel` unexported since, as nothing outside their package called
  them) — the elementwise math kernels (now `linalg/elem`: `ExpF32`, `TanhF32`,
  `ErfF32`, `GELUF32`, `GELUTanhF32`, `SiLUF32` and their `*Into` forms,
  `SoftmaxRowInto`), the fused Q8 matmul (`MatmulBTQ8Fused{,Into}`,
  `HasFusedQ8Kernel`, `FusedQ8Applies`), W8A8 activation quantization
  (`QuantizeActivations{,Into}`, `MatmulBTW8A8Pre`, `DequantizeRowsInt8Into`) and
  the Hamming/SimHash primitives (now `linalg/bitvec`: `PackSignBits{,Row}`, `PackedWords`,
  `HammingRows`) — new surface.
- `linalg`'s fused attention (v1.35.0; now `linalg/attn`) — `AttendTileFused`, `FusedAttnScratch`,
  `NewFusedAttnScratch`, `FusedAttnKeyBlock`, `GatherVBlockMajor`. A
  FlashAttention-style single-tile schedule that keeps the score block resident
  rather than materializing `kt × nKeys`. **Deliberately NOT bit-identical to a
  materialized QK→softmax→AV** — the running-max rescale re-associates both the
  denominator and the AV fold — so it is Experimental in the strong sense: a
  caller needing bit-identity must not use it. Moved from goinfer (P19) body
  verbatim, gated raw-bit against that frozen body.
- `gguf` — the whole package (GGUF reader and dequantization).
- `late` — the whole package (ColBERT-style MaxSim reranking). New package.
- `hybrid` — the whole package (thin dense+lexical+`fuse.RRF` wrapper). New
  package.
- The concrete chunker structs (`regex.Chunker`, `markdown.Chunker`,
  `treesitter.Chunker`) and their `New()` — prefer `chunk.Get("regex")`.
- `linalg.MatmulQKAcc64Group` / `linalg.MatmulAVAcc64Group` (v1.46.0; now `linalg/attn`) — grouped
  float64-accumulating QK/AV attention kernels that share one KV head's K/V load
  across all `G` query heads instead of reloading it per head (the `Acc64`
  reassociation-error motivation is the same as `MatmulBTAcc64`, above, applied
  to the grouped shape). The pure-Go path is the oracle and the fallback for any
  `G`; arm64 additionally carries a hand-written NEON port for `G=6` (a real
  GQA group size), gated bit-identical against `G` separate per-head calls
  (528+ adversarial cases). New surface, tuning-driven (the NEON port's register
  allocation is hand-tuned per `G`), so Experimental like `MatmulBTAcc64`.
- `chunk/treesitter` — its own opt-in module, **on its own tag series, tagged
  when the submodule itself changes** (it requires `aikit/v2 v2.0.0` as a minimum).
  When a core release doesn't touch the submodule it gets no new
  tag — the existing one keeps working, since the core's `chunk.Chunker` contract
  is Hard-tier stable (e.g. nothing in 1.1.x or 1.2.0 changed it). Its
  `treesitter.Chunker` API is stable, but it stays Experimental because it depends
  on the pre-1.0, single-maintainer
  [`gotreesitter`](https://github.com/odvcencio/gotreesitter) — a break there
  could force a change here.

---

## Carry-over invariants (read these once)

- `bm25`'s tokenizer is **code-tuned** (identifier splitting: camelCase /
  PascalCase / ACRONYM / digit splits, plus the lowercased run). A feature for
  code/RAG consumers; a hidden assumption for general NLP.
- `encoder`'s CodeRankEmbed weights are **code-tuned**. Same caveat.
- `ann` assumes **L2-normalized** input vectors. The normalization contract
  lives at the `embed` boundary, not in `ann`.
- `embed` accumulates in **float64** during inference and indexes through
  `mapping[]` — both correctness-critical (float32 silently fails the ≥1−1e-5
  cosine bar on longer inputs; non-mapping access produces wrong embeddings).
- **Indexes are immutable after build** (`ann`, `bm25`, `sparse`) — a cornerstone
  that gives lock-free concurrent `Query` and snapshot consistency. Changing
  corpora are handled by rebuild-and-swap, base+delta+`fuse`, or logical delete
  (`QueryFilter`), never by mutating an index. See
  [architecture.md](docs/architecture.md#design-rules) design rule 4.

---

## Testing + golden fixtures

Model-dependent tests skip cleanly when their per-machine assets aren't present,
so a fresh `go test ./...` is green with embed/encoder parity tests skipped.
Populate the assets with the Hugging Face CLI (`pip install -U huggingface_hub`)
— no aikit-specific tooling required:

```bash
# Model2Vec (embed parity tests) → testdata/model
huggingface-cli download minishlab/potion-code-16M \
    tokenizer.json config.json model.safetensors --local-dir testdata/model

# CodeRankEmbed (encoder parity tests) → testdata/encoder-model
huggingface-cli download nomic-ai/CodeRankEmbed \
    tokenizer.json config.json model.safetensors --local-dir testdata/encoder-model
```

`embed.Load` handles both Model2Vec on-disk formats: the vocabulary-quantized
`potion-code-16M` (with `mapping`/`weights` tensors) **and** the standard format
with only an `embeddings` tensor (direct token-id indexing, mean pooling). For
**general (non-code) retrieval**, prefer **`minishlab/potion-retrieval-32M`** — the
strongest static retrieval model — over the code-tuned `potion-code-16M`.

(If you also use [`ken`](https://github.com/townsendmerino/ken), `ken
download-model [--rerank] --to <dir>` fetches the same snapshots.)

Regenerate the committed golden fixtures:

```bash
.venv/bin/python scripts/oracle/pin_inference.py    # Model2Vec → scripts/ken_golden.json
cp scripts/ken_golden.json testdata/golden.json
GOWORK=off go generate -run refforward ./encoder/    # the encoder goldens, via refforward (no Python)
```

---

## Versioning

aikit is past 1.0; the current release is the top entry of the
[CHANGELOG](CHANGELOG.md). **v0.4.0** split the LLM runtime out to `goinfer`,
promoted `linalg` to public, and added the `encoder.Backend` seam. **v2.0.0**
moved the module to `github.com/townsendmerino/aikit/v2` and split `embed` and
`encoder` into smaller packages. The Hard tier is verified by `apidiff` on every
tagged release (`tools/releasegate`; see `RELEASING.md`) and follows semver: no
breaking change before a v3.0. The Experimental tier (above) is excluded from that
promise and may change in any release until it graduates.

### Serialized blob formats

The persisted formats (`ann.HNSW` and `ann.FlatI8` `MarshalBinary`, the saved `bm25.Index`) are magic-tagged and
versioned, and every load rejects a version it does not read with `ann.ErrFormat` / `bm25.ErrFormat` — loud, never a
crash or a misread.

Per format:

- `ann.HNSW`: **v5 and v4 both load** (since v1.71.0). v5 stores the graph as CSR — offsets plus one flat id
  array — which [`ann.LoadHNSWMmap`](ann/hnsw_mmap.go) aliases from the mapping along with the vectors, so a mapped
  load costs almost no heap. v4 (v1.x before it) keeps loading because indexes on disk outlive the release that
  wrote them (ken keeps its indexes across aikit upgrades); saving a loaded v4 index writes v5.
- `bm25.Index`: version 1 (new in v1.71.0); its postings arena maps from disk. A later version keeps reading
  version 1 (`bm25/index_persist.go`).
- `ann.FlatI8`: **rebuild per minor** — `Load*` rejects any other version, so re-serialize after an aikit minor
  upgrade, or pin the minor if you `//go:embed` blobs (as [`examples/embedded-corpus`](examples/embedded-corpus)
  does with a `go generate` step).

The reserved header flags word in each format is the way to extend a version additively without a bump.

## Part of the stack

aikit is the shared pure-Go substrate of a local coding stack ([goinfer.dev](https://goinfer.dev)):

- **[tack](https://github.com/townsendmerino/tack)** — a coding agent for macOS that runs only on local models, built on `goinfer` and `ken` (pre-release).
- **[goinfer](https://github.com/townsendmerino/goinfer)** — pure-Go LLM inference: output your Go structs guarantee, CLI, and local OpenAI/Anthropic server.
- **[ken](https://github.com/townsendmerino/ken)** — hybrid lexical + semantic code search and Go type queries in one binary (`ken` CLI and `ken-mcp` MCP server).
- **aikit** — this repository: composable retrieval, quantization, and SIMD tensor primitives that `goinfer` and `ken` build on.
- **[refforward](https://github.com/townsendmerino/refforward)** — pinned reference forward passes anchoring per-family and encoder parity gates.

**How this is built.** Most of the Go in this repository is written by AI coding sessions directed and reviewed by Francis Townsend-Merino. Every change lands behind automated lint, reference-forward parity gates, and reproducible measurement records with negative results left on the record.

## License

Apache-2.0. See [`LICENSE`](LICENSE), [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) for Go
module licenses (`golang.org/x/sys`, `golang.org/x/text`), and [`NOTICE`](NOTICE)
for model attributions.
