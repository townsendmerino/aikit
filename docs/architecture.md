# aikit architecture

How the pieces fit together: the package DAG, the surrounding repo ecosystem,
the two dependency quarantines, and where the load-bearing invariants live.
For what each package *does*, see the [README package table](../README.md#packages);
for API stability, the [stability tiers](../README.md#stability-tiers). This
doc is about structure and the decisions behind it.

## Design rules

Four rules generate most of the structure:

1. **The core stays pure Go (no cgo).** Enforced in CI (`CGO_ENABLED=0` build
   + a dependency-graph grep). Anything that would break this is pushed
   behind a seam (§ Backend) or into a separate module (§ Quarantines).
2. **Packages are small leaves; the DAG stays shallow.** Enforced by a test:
   [`internal/importrules`](../internal/importrules/importrules_test.go) holds
   the exact list of aikit and external packages each core package imports,
   and fails, naming the edge, when the tree and the list disagree
   (§ Package DAG). The longest chain in the library is four imports
   (`encoder/splade` → `encoder` → `embed` → `safetensors` → `mmap`). Go-internal packages
   (invisible to importers) hold what several packages must share: `bm25` and
   `sparse` share `internal/accum` (a pooled scoring accumulator); `ann`, `bm25`
   and `gguf` share `internal/cursor` (the bounds-checked little-endian reader
   behind the HNSW/FlatI8 and BM25 blob formats and GGUF's container format);
   and `linalg` and its kernel packages read their CPU-feature flags from
   `internal/cpufeat`, one copy that `SelfCheck`'s repair and the `aikit_no*`
   tags write, so every kernel package dispatches on the same answer. `linalg`,
   `linalg/attn`, `gguf` and `safetensors` share `internal/half`, the one binary16
   decode, so an f16 weight widens the same in all of them. `gguf` and `linalg`
   share `internal/ggmltab`, ggml's dequantization tables (the IQ codebooks, the
   FP4 values and scale decoders), pinned to ggml's source.
3. **Numerics are parity-pinned.** Every model-touching path (`embed`,
   `encoder`, the `linalg` quant kernels) is tested against golden fixtures
   produced by Python references in [`scripts/`](../scripts/) — see
   [`testdata/README.md`](../testdata/README.md).
4. **Indexes are immutable after build.** Every retrieval index — `ann.Flat`,
   `ann.HNSW`, `ann.FlatI8`, `bm25.Index`, `sparse.Index` — is read-only once
   built. This is a cornerstone, not an accident: it buys two things the rest of
   the design leans on, and gives them up the moment in-place mutation is allowed.

   - **Lock-free concurrent reads.** A built index takes no locks in `Query`, so
     it scales across goroutines for free. Mutation would force an `RWMutex` (or
     hand-rolled lock-free structures) onto the query hot path — slower, and a
     whole class of concurrency bugs that immutability simply does not have.
   - **Snapshot consistency without coordination.** A "the corpus changed" update
     builds a *new* index and swaps a pointer atomically (ken's ADR-012 pattern);
     a reader holds one consistent snapshot for the life of a query — no torn
     reads, no mid-query mutation.

   Changing corpora are served *without* breaking this, in increasing order of
   freshness: **rebuild-and-swap** (the default — re-index, publish the new
   pointer); a **base + delta + fuse** split (a small, frequently-rebuilt delta
   index fused with the big base via `fuse.RRF`/`RSF`, periodically folded in);
   and **logical delete** via a caller-supplied tombstone predicate
   (`Flat`/`HNSW`/`FlatI8` `QueryFilter`) consulted at query time — the index
   itself is never mutated. True in-place mutation (HNSW tombstone graph-repair,
   concurrent `Add`-during-`Query`, incremental BM25 segments) is deliberately out
   of scope: it's a mutable-database concern that would trade away both properties
   above, for a use case outside aikit's embedded, read-heavy niche.

## Package DAG

Drawn from the table in
[`internal/importrules`](../internal/importrules/importrules_test.go), which
`go test ./...` checks against `go list` on linux, windows and darwin, amd64 and
arm64. A solid arrow is an import. If you change an import, the test fails
until the table changes, and this diagram changes with the table.

```mermaid
graph TD
    subgraph core ["aikit core (one module, pure Go, no cgo)"]
        subgraph leaves ["leaves: no aikit imports"]
            topk["topk<br/><i>bounded top-K heap</i>"]
            fuse["fuse<br/><i>RRF + RSF rank fusion</i>"]
            chunk["chunk<br/><i>chunker registry + line chunker</i>"]
            mmap["mmap<br/><i>read-only file mapping, SpanCache</i>"]
            accum["internal/accum<br/><i>pooled scoring accumulator</i>"]
            cursor["internal/cursor<br/><i>bounds-checked LE reader</i>"]
            cpufeat["internal/cpufeat<br/><i>CPU-feature flags + forced fallbacks</i>"]
            shape["linalg/internal/shape<br/><i>overflow-safe length checks</i>"]
            half["internal/half<br/><i>binary16 decode</i>"]
            ggmltab["internal/ggmltab<br/><i>ggml dequant tables</i>"]
            tokenizer["tokenizer<br/><i>WordPiece, BPE, Unigram</i>"]
        end
        chunkers["chunk/regex, chunk/markdown<br/><i>chunkers</i>"]
        linalg["linalg<br/><i>SIMD f32/int8/int4 kernels</i>"]
        elem["linalg/elem<br/><i>exp, tanh, erf, SiLU, GELU, softmax</i>"]
        attn["linalg/attn<br/><i>acc64 QK/AV, fused attention</i>"]
        bitvec["linalg/bitvec<br/><i>sign-bit packing, Hamming</i>"]
        embed["embed<br/><i>Model2Vec static embeddings</i>"]
        safetensors["safetensors<br/><i>safetensors reader</i>"]
        gguf["gguf<br/><i>GGUF reader + dequantization</i>"]
        splade["encoder/splade<br/><i>SPLADE expansion</i>"]
        bm25["bm25<br/><i>identifier-aware lexical index</i>"]
        sparse["sparse<br/><i>learned-sparse (SPLADE) index</i>"]
        ann["ann<br/><i>flat / FlatI8 / HNSW cosine ANN</i>"]
        late["late<br/><i>MaxSim late-interaction reranker</i>"]
        encoder["encoder<br/><i>BERT-family embedders +<br/>cross-encoder reranker</i>"]
        hybrid["hybrid<br/><i>dense + lexical + fuse.RRF wrapper</i>"]
        bench["bench<br/><i>recall + latency harness</i>"]

        chunkers --> chunk
        linalg --> mmap
        linalg --> cpufeat
        elem --> cpufeat
        attn --> elem
        attn --> cpufeat
        attn --> half
        attn --> shape
        linalg --> shape
        linalg --> half
        linalg --> ggmltab
        embed --> safetensors
        embed --> tokenizer
        safetensors --> mmap
        safetensors --> half
        gguf --> mmap
        gguf --> cursor
        gguf --> half
        gguf --> ggmltab
        bm25 --> topk
        bm25 --> mmap
        bm25 --> accum
        bm25 --> cursor
        sparse --> topk
        sparse --> accum
        ann --> linalg
        ann --> bitvec
        bitvec --> cpufeat
        bitvec --> shape
        ann --> topk
        ann --> mmap
        ann --> cursor
        late --> linalg
        late --> topk
        encoder --> embed
        encoder --> linalg
        encoder --> elem
        encoder --> safetensors
        encoder --> tokenizer
        splade --> encoder
        splade --> linalg
        splade --> elem
        splade --> safetensors
        splade --> sparse
        hybrid --> ann
        hybrid --> bm25
        hybrid --> fuse
        bench --> ann
    end
    ts["chunk/treesitter<br/><i>separate module</i>"] -.->|implements chunk.Chunker| chunk
    gpu["gpu/* — device module + 4 CUDA/Metal backends<br/><i>separate modules</i>"]
    gpu -.->|EnableGPU| ann
    gpu -.->|RegisterBackend #quot;cuda#quot;/#quot;metal#quot;| encoder
    ts --> gts["gotreesitter<br/>(pure Go, large grammars)"]
    tokenizer --> xtext["golang.org/x/text"]
    gguf -->|amd64 only| xsys["golang.org/x/sys"]
    mmap -->|darwin only| xsys
```

Not drawn, but in the table: the three `examples/*` programs and
`bench/cmd/benchreport`, which sit on top and which nothing imports,
`internal/importrules` itself, and the over-read gate's two test helpers, which
only tests import: `internal/guardmem` (the guard-page harness, a stdlib-only
leaf) and `internal/kernreg` (the registry of assembly entry points, which
imports it); and `linalg/internal/outputcontract`, the output-contract gate's harness
that each kernel package's tests register their writers with. Test-only imports are not in the table either
(`ann`'s tests import `embed` and `fuse`, for one); the rule is about what an
importer's build pulls in.

**Leaves.** `topk`, `fuse`, `chunk`, `mmap`, `internal/accum`,
`internal/cursor`, `internal/cpufeat`, `internal/half`, `internal/ggmltab`,
`linalg/internal/shape` and `tokenizer` import no aikit package. `mmap` is the newest of them and
the one most of the tree now rests on: it is the read-only file mapping under
every loader that maps a blob from disk instead of copying it.

**One step up.** `linalg/elem` (the elementwise kernels, split out of `linalg`) imports
`internal/cpufeat` on amd64 and nothing else. `linalg/attn` (the attention kernels, split out
of `linalg`) imports `linalg/elem` (its fused tile's contract exp), `internal/half`,
`linalg/internal/shape` and, on amd64, `internal/cpufeat`, and nothing from `linalg`.
`linalg/bitvec` (sign-bit packing and Hamming, split out of `linalg`) imports
`linalg/internal/shape` and, on amd64, `internal/cpufeat`, and nothing else. `linalg` imports `mmap`, `internal/cpufeat`, `internal/half` and `linalg/internal/shape`
(the length checks its kernel packages share), so it is no longer a leaf. `safetensors` imports `mmap` and
`internal/half`; `gguf` adds `internal/cursor` and `internal/ggmltab`. `sparse` imports `topk`
and `internal/accum`. `bm25` imports `topk`, `internal/accum`,
`internal/cursor` and `mmap`: its postings arena maps from disk and its blob
format is read through the shared cursor. `chunk/regex` and `chunk/markdown`
import `chunk`; the line chunker is a file in `chunk`, not a package.

**Two steps up and beyond.** `ann` selects through `topk`, scores through `linalg`'s SIMD
dot kernels, reads its blobs through `internal/cursor` and maps them through
`mmap`. `late` (ColBERT-style MaxSim reranking) imports `linalg` and `topk`.
`embed` is on `safetensors` and `tokenizer`; `encoder`, the model tower, is on
`embed`, `linalg`, `linalg/elem`, `safetensors` and `tokenizer`; and
`encoder/splade` is on top of `encoder`. `splade.SPLADE.Expand` produces the
`sparse.SparseVec` values the `sparse` package indexes, so the SPLADE loop
(BERT + masked-LM head → sparse vector → inverted index) runs end-to-end
in-process. The `vision` and `audio` towers moved to goinfer and have been removed
(see the README). `hybrid` composes `ann`, `bm25` and `fuse`; `bench` imports `ann`.

**External dependencies.** Two modules, three imports, all in the table:
`tokenizer` imports `golang.org/x/text/unicode/norm` (normalization) on
every platform; `gguf` imports `golang.org/x/sys/cpu` on amd64 (feature detection for the
Q4_K dequant kernel); `mmap` imports `golang.org/x/sys/unix` on darwin only
(`madvise`). No other package imports anything outside the stdlib and aikit.

**The dotted edges are registry-based, not imports**, and the same test
asserts that no core package reaches `gpu/` or `chunk/treesitter`, directly or
through a dependency. `chunk/treesitter` registers itself via `chunk.Register`
on import, and each `gpu/*` backend registers itself via the matching seam
(`FlatI8.EnableGPU`, `encoder.RegisterBackend`) on import, so a backend
(e.g. goinfer's) plugs in without the core importing it. See § Quarantines and
[`docs/task-native-gpu.md`](task-native-gpu.md) for the backend-by-backend
detail (device substrate, per-seam kernels, parity gates).

## Retrieval zone

aikit serves two consumers on one version line. **ken** uses the retrieval
packages. **goinfer** uses `linalg` and the model-file readers, and
drives most releases. ken re-runs its parity and recall checks on every aikit
bump, so each release says whether it could reach ken at all: its CHANGELOG
section carries a line `RETRIEVAL: yes` or `RETRIEVAL: no`, computed by
`go run -C tools ./retrievalmark` from the files changed since the previous
tag, and the release gate refuses a release without it. On a `no` release a
retrieval-only consumer can skip those checks.

The zone is the part of the module a retrieval result or the retrieval API
depends on.

**In the zone whole.** A change to any non-test file in these packages is a
retrieval change:

| Package | ken imports it |
|---|---|
| `topk`, `fuse` | yes |
| `chunk`, `chunk/regex`, `chunk/markdown` | yes |
| `bm25`, `ann` | yes |
| `linalg/bitvec` | yes (`PackSignBitsRow`); `ann`'s binary prefilter |
| `encoder` | yes |
| `sparse` | no; retrieval API, reached through `encoder/splade` |
| `hybrid`, `late` | no; retrieval API that ken does not use today |

**In the zone in part.** ken imports `embed` and `linalg` directly, for a few
entry points, and the zone packages reach into both. A file in these packages
(and in `mmap`, `internal/accum` and `internal/cursor`, which only the
packages above reach) is in the zone if the zone reaches a declaration in it:

| Package | ken's entry points |
|---|---|
| `embed` | `embed.StaticModel`, `embed.Load`, `embed.LoadFromFS`, `embed.LoadMmap` (Model2Vec and its tokenizer) |
| `linalg` | `linalg.Workspace`, `linalg.QuantizeRowInt8` |

On 2026-12-09 that put 2 of `embed`'s 3 files in the zone and 154 of
`linalg`'s 169; `safetensors` and `tokenizer` are reached whole through `embed`,
and `gguf` is outside. `encoder` is why so much of `linalg` is in: it uses the
quantized matmuls, not only the dot kernels. `go run -C tools ./retrievalmark --files` prints the current split
with the reason for each file.

**Outside the zone.** `bench`, the examples, every test
file and fixture, the docs, and every nested module. `chunk/treesitter` is on
ken's search path, but it is a separate module with its own tags, so a root
release cannot change it.

**How a file is classified.** `tools/retrievalzone` parses every non-test Go
file in the module, whatever its build constraints, and walks names outward
from the zone packages and the entry points above. The walk over-approximates
on purpose: a reached file brings everything it declares, a reached type
brings all its methods, every `init` function and every package-level variable
initialized by a call is reached in each package the zone links, and a reached
assembly stub brings the `.s` file that implements it. A test deletes every
file the walk left out and type-checks the zone on each platform and build tag
the core is built for, so a name the walk missed fails to compile.

**How it fails safe.** There is no list of files, so a new file needs no
entry. A path no rule recognizes is in the zone, and so is every changed path
when a tree does not parse. A file is judged in the tree before the change and
the tree after, and either saying "zone" is enough. In `go.mod`, only a
change confined to the `toolchain` line (which a consumer's build does not
read) is outside. The gate accepts a recorded `yes` over a computed `no`, and
never the reverse.

**What keeps the lists honest.** The two tables above are checked against
`tools/retrievalzone` by its tests. Whether they still match ken is checked by
`go run -C tools ./retrievalmark --ken <ken checkout>`, which fails if ken
imports an aikit package, or uses an `embed` or `linalg` name, that the zone
does not list. Run it when ken's use of aikit changes; nothing runs it
automatically, because aikit's CI has no ken checkout.

## Repo ecosystem

aikit is the stable middle of a four-repo system:

```mermaid
graph LR
    ken["<b>ken</b><br/>code-search CLI / MCP server<br/><i>consumer; home of the ADRs</i>"]
    aikit["<b>aikit</b><br/>retrieval library<br/><i>this repo — semver, cgo-free</i>"]
    goinfer["<b>goinfer</b><br/>LLM decoder runtime<br/>Gemma/Qwen/Llama, tokenizers<br/><i>faster-moving</i>"]
    gpu["goinfer/backend/webgpu<br/>WebGPU backend (cgo)<br/><i>opt-in, -tags gpu</i>"]
    tack["<b>tack</b><br/>local coding agent<br/><i>built on ken and goinfer</i>"]
    ts["aikit/chunk/treesitter<br/><i>separate module, own tags</i>"]
    ken -->|"retrieval packages (§ Retrieval zone)"| aikit
    ken --> ts
    goinfer -->|"embed, linalg, mmap, encoder"| aikit
    tack -->|"chunk"| aikit
    tack --> ts
    ts -->|"chunk"| aikit
    gpu -.->|"RegisterBackend(#quot;webgpu#quot;)"| aikit
    gpu --- goinfer
```

aikit was extracted so the retrieval core could make a semver promise while
the LLM runtime keeps moving (the split is recorded in goinfer's
[`migration-plan.md`](https://github.com/townsendmerino/goinfer/blob/main/docs/migration-plan.md);
the motivating critique in
[`internal/archive/road-to-1.0-critique.md`](./internal/archive/road-to-1.0-critique.md)).
Dependencies point inward only: goinfer, ken and tack import aikit; aikit imports
none of them. What each one imports was read from its tree on 2026-11-10
(goinfer also imports `bench` in a release-gate tool).

## The Backend seam

The most consequential decision in the repo
([`encoder/backend.go`](../encoder/backend.go)): the encoder's forward pass
abstracts exactly one primitive — `MatmulBT` (`dst[M,N] = a[M,K]·b[N,K]ᵀ`,
the safetensors `[out,in]` weight layout, so no transpose copy). Norms,
RoPE, softmax, and elementwise ops always run on CPU; only the big weight
matmuls route through the `Backend` interface.

The default `"cpu"` backend (pure-Go SIMD) is compiled in. GPU is an
*inversion*: an external package calls `encoder.RegisterBackend(name, …)`
from its `init()`, and aikit gains GPU acceleration without the cgo
dependency ever entering its module graph. Two implementations exist: an
external one (`goinfer/backend/webgpu`, registers `"webgpu"`) and aikit's own native
ones (`gpu/enccuda`/`gpu/encmetal`, in this repo, register `"cuda"`/`"metal"`
— see § Quarantines). `NewBackend(name)` on a build that never imported a
registering package degrades to CPU with an explanatory error rather than
failing. `ann` has an analogous inversion of its own (`FlatI8.EnableGPU`)
that aikit's `gpu/anncuda` family also plugs into — same pattern, different
interface, because `ann`'s hot path isn't a single matmul the way `encoder`'s is.

**The in-repo backends are built against `aikit v1.75.0`** and register with the
v1 `ann` and `encoder` packages, so they do not accelerate `aikit/v2`.

Why only matmul for `encoder`: it's the hot path by a wide margin, and
keeping everything else on CPU avoids a host↔device round-trip per layer.

## Quarantines

Three kinds of dependency are deliberately kept out of the core module graph,
each by a different mechanism (CI enforces all three):

| Dependency | Why quarantined | Mechanism |
|---|---|---|
| `cogentcore/webgpu` (cgo) | would break the no-cgo promise | inverted behind `encoder.Backend`; lives in `goinfer/backend/webgpu`, not this repo |
| `gotreesitter` (pure Go, ~large embedded grammars; pre-1.0 upstream) | payload size + upstream churn risk | separate module `chunk/treesitter`, registers via `chunk.Register`; its own tag series (§ Nested modules) |
| CUDA/Metal bindings — aikit's own native GPU backends | their dependencies (`purego`, `gocudrv`) and device code stay out of the core graph | `gpu/*`: a shared device-substrate module (`gpu`) plus 4 one-backend-per-module leaves (`anncuda`/`annmetal` → `FlatI8.EnableGPU`; `enccuda`/`encmetal` → `encoder.RegisterBackend("cuda"/"metal", …)`, the same seam `goinfer/backend/webgpu` uses). The four tower backends (`qwencuda`/`qwenmetal`, `visioncuda`/`visionmetal` → `vision.RegisterResident`) moved to goinfer and were deleted from this tree on 2026-11-10; their tags still resolve; each on its own tag series, pinned to the frozen `gpu/v0.35.x` device module by `tools/gpupins` (§ Nested modules); full detail in [`docs/task-native-gpu.md`](task-native-gpu.md) |

## Nested modules and their versions

The repo holds one core module and a set of nested ones. **They are not
versioned in lockstep.** Each published nested module has its own tag series
(`<dir>/vX.Y.Z`) and gets a tag when its own code changes, not when the root
does. What its `go.mod` says about the root is a requirement, and it means
different things per module:

| Module | Published | What its `go.mod` requires of this repo | `replace` into the tree |
|---|---|---|---|
| `chunk/treesitter` (module path ends `/v2`) | yes | `aikit/v2 v2.0.0`, a **minimum**: it needs only the `chunk.Chunker` contract, which is Hard tier | no |
| `gpu` (device module) | yes, frozen on `gpu/v0.35.x`, fixes only | nothing | no |
| `gpu/anncuda`, `gpu/annmetal`, `gpu/enccuda`, `gpu/encmetal` | yes | `aikit v1.75.0` and `aikit/gpu v0.35.x`, a **freeze pin** held by `tools/gpupins` | yes |
| `benchmarks`, `examples/embedded-corpus`, `examples/gpu-ann`, `tools`, `tools/canary/vulnfixture` | **no: tree-only**, never tagged | a placeholder | yes, where it requires the root |

Deleted from the tree, tags still resolving: the four tower backends
(`gpu/qwencuda` and `gpu/qwenmetal`, last tags `v0.1.1`; `gpu/visioncuda` and
`gpu/visionmetal`, `v0.1.0`), removed 2026-11-10 after confirming no `go.mod` in
goinfer, ken or tack required them. `gpu/webgpu` was removed with them; it never
had a tag.

Three things follow, and each has a check.

**A consumer gets the newest of the versions in play, not the one the nested
module names.** A consumer that requires a newer `aikit/v2` than the chunker's
`go.mod` names builds the chunker against the newer one. Both ends therefore
matter: the required version (the oldest a consumer could get) and the tree (the
newest).

**A `replace` hides the required version from every in-tree build.** With the
replace in place, the gpu backends build, lint and test against the tree's
`aikit/gpu` rather than the required `v0.35.x`; their root `aikit` require
(v1.75.0) has no replace and is what they build against everywhere. So
CI has one job that takes the replaces away: `nested modules at their required
versions` runs `go run -C tools ./consumergate --head`, which copies each
published nested module out of the checkout, drops its replace directives, and
vets it with `GOWORK=off` against the proxy (and runs its tests, outside
`gpu/`, whose tests need a device and are hand-run). `chunk/treesitter`, which
has no replace and so is otherwise built only at its minimum, gets a second leg
there against the tree. The other legs already existed: `gpu mechanical gate`
builds the gpu modules against the tree, and `consumer-resolution` resolves and
builds each published *tag* from a scratch module, on every tag push and weekly.

**A tree-only module's require line is not a claim.** `benchmarks` and
`examples/embedded-corpus` build with a `replace` of the root into the tree, and
`examples/gpu-ann` requires backend versions `v0.0.0` that do not exist. They
are programs that live in the tree and are built there. They are listed as
`internal` in `tools/consumergate/classify.go`, which fails on any `go.mod` it
does not know, so a new module cannot be added without choosing a side. If one
of them is ever tagged, move it to `published` there and `--head` will hold it
to its require.

## Retrieval pipeline (how a consumer composes it)

The packages are independent; the canonical composition
([`examples/rag/`](../examples/rag)) is:

```mermaid
graph LR
    docs["documents"] --> chunk2["chunk"]
    chunk2 --> embed2["embed"]
    embed2 --> ann2["ann"]
    chunk2 --> bm252["bm25"]
    ann2 --> fuse2["fuse (RRF)"]
    bm252 --> fuse2
    fuse2 --> enc2["encoder rerank"]
    enc2 --> topk2["top-K results"]
```

Nothing in aikit requires this shape — each stage is independently usable,
and `fuse` works on any rankings with comparable keys.

The `ann2 --> fuse2 <-- bm252` piece — retrieve both signals, fuse.RRF them —
is the same four lines in every hybrid-search example (`examples/rag`,
`examples/colbert`). [`hybrid.Retriever`](../hybrid) is a thin, opt-in wrapper
around exactly that piece, for callers who'd rather not repeat it; it composes
already-built indices (doesn't build them, embed, tokenize, chunk, or rerank)
and stays out of the way of anyone who prefers to hand-wire `fuse.RRF`
directly, which every example here still does.

## Where the invariants live

The correctness-critical contracts are documented at the point of use; this
is the index:

| Invariant | Lives at |
|---|---|
| `ann` requires L2-normalized inputs; normalization happens at the `embed` boundary | [README carry-over invariants](../README.md#carry-over-invariants-read-these-once), `ann/flat.go` doc |
| `embed` accumulates in float64 (f32 silently breaks golden parity on longer inputs) | `embed/model.go` precision contract, `embed/pool.go` |
| `bm25` tokenizer and `encoder` weights are code-tuned (a hidden assumption for general NLP) | README carry-over invariants, `bm25/tokenize.go` |
| mmap-backed tensors must not outlive their `Close()` | `safetensors` mmap loader docs |
| Quant kernels trust block-size-aligned K (caller contract) | `linalg/quant.go` |
| Parallel matmuls are bit-identical at any width (column partition) | `linalg/linalg.go`, CHANGELOG 0.5.1 |
| Kernel dispatch / CPU feature detection map | [`internal/cpu-acceleration.md`](./internal/cpu-acceleration.md) |
| Serialized blob formats: HNSW reads v4 and v5, the saved BM25 index keeps reading version 1, and FlatI8 is rebuild-per-minor; an unread version is rejected with `ann.ErrFormat` / `bm25.ErrFormat` | [README versioning](../README.md#serialized-blob-formats), `ann/hnsw_persist.go` + `ann/flat_i8_persist.go` format-bump checklist |

## ADR index

Code comments cite ADRs by number (e.g. `bm25/tokenize.go`, `chunk/registry.go`,
`ann/flat.go`). **The ADR documents live in the ken repo** (aikit's packages
originated there; the records stayed with the project journal). The numbers
cited from aikit code, with the decision each is invoked for:

| ADR | Cited from | Invoked for |
|---|---|---|
| ADR-005 | `chunk/treesitter` | the swap-out path if `gotreesitter` breaks |
| ADR-006 | `bm25/tokenize.go` | code-tuned tokenization is intentional |
| ADR-008 | `bm25/tokenize.go` | verbatim parity as the tokenizer contract |
| ADR-010 | `chunk/*` | chunker registry + graceful-degradation behavior |
| ADR-012 | `ann/flat.go` | exact flat scan as the baseline ANN |
| ADR-025 | `ann/flat.go`, `bm25/tokenize.go`, `bm25/query.go` | K-sized stable sort for deterministic ties |
| ADR-027 / 028 | `bm25/tokenize.go` | byte-scanning tokenizer + buffer reuse |
| ADR-029 | `embed` race test | concurrent-encode safety contract |
| ADR-032 | `chunk/*` | public `Chunker` interface + registry as 1.0 surface |
| ADR-034 | `ann/flat.go`, `chunk`, `chunk/regex`, `bm25/tokenize.go`, `ci.yml` | packages moved from ken |

If ken's ADR directory is ever published or relocated, update this table to
deep-link; until then this index is the in-repo resolution for those
references.

## Numbered-citation index

Code comments also cite several OTHER numbering schemes — `audit #18`, `item
27`, `perf-campaign A5`, `lens doc §4.3`, `plan §6.2`, an `M8c` milestone
tag — each resolvable a different way. This table is the same treatment the
ADR index above gives ADR-NNN: what a style means and where (if anywhere) to
go look, so a citation doesn't require guessing. Every row below was verified
against the actual archive docs (grepped every citation site in the tree and
checked it resolves), not assumed from the style alone — see the two that
turned out NOT to be one doc each.

| Style | Example | Resolves to |
|---|---|---|
| `audit #N` | `audit #18` | `docs/internal/archive/AUDIT-2026-07-25.md`, finding `### N.` — in-repo, exact. Every cited number (3, 5–24) has a matching heading; verified 2026-08-15, no gaps. |
| `perf-campaign item N` (plain, unlettered) | `perf-campaign item 27` | `docs/internal/archive/perf-campaign-2026-07/perf-campaign-2026-07-28.md` — in-repo, exact, always this one doc. Items ≤26 have their own `### N ·` heading; higher ones (up to 44+) live as a numbered table row plus later numbered prose discussion ("Item 27 is DONE — …") rather than a heading — Ctrl+F "item N" finds both. Verified every cited number (0–44) resolves; none are missing. |
| `perf-campaign AN` (lettered) | `perf-campaign A5` | **A DIFFERENT DOC**: `docs/internal/archive/perf-campaign-2026-07/task-perf-handoff-linux.md`, `### AN ·` (A1–A6 exist; all six are cited from real code — ann/flat.go, ann/flat_i8.go, tokenizer/tokenize.go, fuse/rsf.go, fuse/fuse.go, bm25/query.go, sparse/sparse.go). This is the doc a reader following the plain `item N` row above will NOT find these in — the letter, not just the number, picks the file. |
| Other letter+number tags (`H2`, `H7`, `C5`, `F2`, `P1`, …) | `H2` (`safetensors/typed_accessors_test.go`) | **Not indexed here — a different citation family from perf-campaign's, scope not yet mapped.** These cluster in `embed`/`safetensors`/`gpu`/`linalg`, not the packages perf-campaign touched, so they're very likely a separate review's findings-lettering, not a perf-campaign phase. Needs its own grep-and-verify pass before a row can be added truthfully. |
| `lens doc §N.M` | `lens doc §4.3` | `docs/internal/archive/perf-campaign-2026-07/task-perf-lens-scans.md`'s own §-numbered sections — in-repo. |
| `plan §N.M`, milestone tags (`M0`…`M24`, `M8c`) | `plan §6.2` (`encoder/attention.go`) | A pre-1.0 CodeRankEmbed build plan from before aikit's split out of ken. **Not present in this repo, goinfer, or ken's tree as far as this index can confirm** — historical color surviving in the comment, not a document to go find. Don't spend time looking for a `plan.md`. Note: this style overlaps in SHAPE with `M8`/`M24` etc. seen elsewhere (`gpu/metal.go`, `encoder/forward_q8.go`) — those are the SAME milestone family (encoder/CodeRankEmbed build milestones), not a coincidence, but still unresolvable the same way. |
| `migration-plan §N` | `migration-plan §7/§9` (`tools/preflight/main.go`) | The aikit⇄goinfer module-split plan. Its stub, `docs/internal/archive/aikit-module-split-plan.md`, used to point at `goinfer/docs/migration-plan.md` — that file is gone now that the split it described is done (confirmed absent from goinfer's current tree, 2026-08-14). Historical only, same as the milestone tags above. |

Update this table when a new citation STYLE appears (a new archive doc, a new
tag family) — it tracks styles, not individual numbers, so it shouldn't need
touching every time a comment cites one more `item N`. If you add a row,
verify it the way the rows above were: grep every site, don't infer the
target doc from the style alone — the `AN` row above looks like it should
live next to the plain `item N` row and it does not.
