# Releasing

This repo ships **several independently-versioned Go modules**: the root, the `gpu` device
module, the gpu backends and `chunk/treesitter`. None is versioned in lockstep with another;
[`docs/architecture.md` § Nested modules](docs/architecture.md#nested-modules-and-their-versions)
lists each one, what its `go.mod` requires, and which CI job checks it. The root and `gpu` have
different release rituals. Read the one you're tagging.

## Root module — `github.com/townsendmerino/aikit` (tags `vX.Y.Z`)

Automated and CI-enforced. The steps are in the order they have to run: 2, 3 and 4 each produce a line
that the gate in step 5 requires. Every command is written with `GOWORK=off`; a development checkout has a
`go.work` (gitignored), and without the override `go run -C tools` cannot find the tools module.

1. **Write the release's CHANGELOG section.** Add `## [X.Y.Z] — <date>` under `## [Unreleased]` in
   `CHANGELOG.md`, add its `[X.Y.Z]:` compare link at the bottom, and point the `[Unreleased]:` link there at
   `vX.Y.Z`. Additive changes bump the **minor**; bug fixes the **patch**; a release with neither (mechanical
   rewrites, docs, tooling) is a patch. Leave this edit uncommitted until step 6: the next three steps add
   one line each to the section.

2. **Perf gate, on a real box (not a shared CI runner):**
   `GOWORK=off go run -C tools ./perfgate`
   **Paste two of its lines, as printed, into the section, each on a line of its own:** the line that
   starts `` `perfgate` VERDICT: `` and the line that starts `sensitivity:`, both near the end. The gate
   reads the first. After the second, add the machine it ran on. (Find them by how they start, not by
   position: when a tool exits non-zero, `go run` adds an `exit status N` line after its output.)
   **If the verdict is FAIL or INCONCLUSIVE, stop.** The gate would accept the line, because it checks that
   the question was asked, not the answer. INCONCLUSIVE usually means a shape crossed its floor once and did
   not reproduce: check that the box is quiet (nothing else running; on the shared reference box, a load
   average near zero for a couple of minutes) and run it again. A release goes out on a FAIL only with a
   `> **PERFGATE EXCEPTION: …**` blockquote in the section saying why.
   It builds the working tree and the previous tag into two benchmark binaries and runs them
   INTERLEAVED in one session — never a stored baseline, which measures the machine, not the
   change (session drift on the reference box was ~5%, larger than the 3% regression v1.17.0
   shipped). The per-shape floor is derived from a characterization pass and fixed before the
   first comparison sample; a shape slower than the previous tag by more than its floor is a
   FAIL. Read a green as "no regression above each shape's floor", NOT "no regression": the
   sensitivity line says how many shapes have a floor ≤ the 5% class the gate targets, and on a shape whose
   floor is wider the green is only evidence against a larger regression. A laptop resolves few of them
   (4 of 49 on an M1 Pro in the v1.76.1 dry run, against 11 of 47 on the reference box for v1.76.0), so
   measure on the reference box. `BenchmarkW8A8SpanShapes` samples both cache-resident and streamed B,
   because v1.17.0's regression was invisible at the one resident shape it was measured at. The
   `perf-smoke` CI job only executes the benchmarks (catches a panic/OOM); it does not judge timing.

   **A dirty tree.** Step 1 leaves `CHANGELOG.md` modified, and that is expected here: perfgate measures a
   tree that is dirty only in `CHANGELOG.md` (or in paths the go tool ignores) and its verdict is release
   evidence. Any other uncommitted change makes it stop before measuring, because the verdict would describe
   no commit. `--allow-dirty` measures anyway, for A/B work on a kernel, and marks the line
   `NOT RELEASE EVIDENCE`, which the gate refuses.

   > **ACCEPTANCE STATUS — MET, with a recorded follow-up (2026-08-14).** perfgate's
   > plumbing is verified (M1 Pro: working tree vs previous tag flat; a reconstructed
   > access-pattern regression drives every shape red). The amd64 acceptance ran on the
   > nobara box (pre-registered in
   > [`docs/internal/archive/perfgate-acceptance-preregistration.md`](docs/internal/archive/perfgate-acceptance-preregistration.md)):
   > at `K768_N200000` (the shape closest to aikit's own FlatI8 ANN-scan hot path), perfgate
   > correctly went RED at a floor tight enough to resolve the 5% class (Δ+2.15%, floor
   > ±2.00%) — **perfgate does catch the class it was built for, on the architecture where
   > the incident happened.** One named shape (`K3584_N18944`) came back flat despite
   > adequate floor sensitivity, conflicting with `linalg/quant.go`'s own +5% characterization
   > at that exact shape/box — recorded as an open, non-blocking follow-up in the result doc,
   > not grounds to withhold acceptance given the other shape already confirms the mechanism.
3. **Retrieval mark:**
   `GOWORK=off go run -C tools ./retrievalmark`
   **Paste the line that starts `RETRIEVAL:` (`RETRIEVAL: yes — …` or `RETRIEVAL: no — …`) into the
   section** on a line of its own. It says whether a file changed since the previous tag is in the retrieval zone
   ([`docs/architecture.md` § Retrieval zone](docs/architecture.md#retrieval-zone)), which is what tells ken
   whether it must re-run its parity and recall checks for this bump. The gate recomputes it and fails if the
   line is missing, or says `no` where the files say `yes`. You may record `yes` over a computed `no` (say why
   on the same line); never the reverse. If source changes after this step, run it again: the answer is about
   the files.

4. **Vulnerability statement, on Linux, with the pinned toolchain:**
   `GOWORK=off GOTOOLCHAIN=<the root go.mod's toolchain line> go run -C tools ./vulncheck`
   (today `GOTOOLCHAIN=go1.27.5`). **Paste the line that starts `STATEMENT:` (`STATEMENT: no reachable vulnerabilities
   in N/N modules at …`) into the section.** The tool refuses to run anywhere else and says why: off Linux the
   `*cuda` modules have no packages to scan, and on another Go the modules without their own `toolchain`
   line are judged against that Go's standard library. This is a deliverable, not hygiene: aikit's pitch is
   a static binary someone scps somewhere and runs offline, and a binary deployed that way cannot be patched
   in place by whoever is running it. "What is in it, and is any of it known-vulnerable" is part of the same
   claim as cgo-free and dependency-light. `govulncheck` is reachability-filtered, so a clean result is a
   statement about the binary rather than about the dependency list. If a release must ship without a clean
   statement, the section says so in a `> **VULNCHECK EXCEPTION: …**` blockquote, and the gate accepts that.

5. **The gate:**
   `GOWORK=off go run -C tools ./releasegate X.Y.Z`
   It must end `VERDICT: PASS — vX.Y.Z — 8/8 checks passed`. It checks the CHANGELOG section and compare
   link, `golangci-lint`, `apidiff` (no Hard-tier API breakage vs the previous tag), the cgo-free dependency
   invariant, the three lines from steps 2 to 4, and that **every exported symbol added since the previous
   tag, in any public package, is named in the release's CHANGELOG section** (a whole-word match; a new type
   covers its members; a name ending `ForTest` is exempt; anything else not worth a line goes in
   `tools/releasegate/api-waivers.txt` as `<package> <symbol> <reason>`, the reason mandatory). Run on
   v1.60.0 to v1.68.0 that last check flagged one real omission (v1.62.0's `VoxtralDefectCountForTest`, now
   exempt by name). A check that does not pass is listed by name with its reason just above the verdict.

6. **Commit the CHANGELOG, push, wait for root CI green, then push the tag `vX.Y.Z`.**
   `.github/workflows/release.yml` re-runs the gate on the tag and publishes the GitHub
   Release from the CHANGELOG section.

7. **No GPU backend step follows a root tag.** The four GPU backends that stay in aikit (`gpu/anncuda`,
   `gpu/annmetal`, `gpu/enccuda`, `gpu/encmetal`) no longer track the newest root tag (Track AX's AX5, owner
   decision SD2 of 2026-10-26): `gpupins` holds their `aikit/v2` require at the freeze tag v2.1.0, and
   fails if it moves, and their `aikit/gpu` require at the latest `gpu/v0.35.x` tag.

## GPU submodule — `github.com/townsendmerino/aikit/gpu` (tags `gpu/vX.Y.Z`)

> **Frozen on `gpu/v0.35.x` since 2026-10-26: fixes only.** The device code goinfer uses moved into goinfer
> (Track AX), and so did the four tower backends (`gpu/qwencuda`, `gpu/qwenmetal`, `gpu/visioncuda`,
> `gpu/visionmetal`); they and `gpu/webgpu` are retired here, get no further tags, and were deleted
> from the tree on 2026-11-10; their tags still resolve. A fix to the device module
> is tagged `gpu/v0.35.N` by the ritual below, then the four backends that stay follow with `gpupins --fix`.

**Root CI does NOT exercise this module.** It is a separate module (`gpu/go.mod`) and its
device tests need a real GPU, so they are hand-run — nothing in `go test ./...` at the
root touches `gpu/`, and no CI job runs it. A future edit to `gpu/metal.go` (or the CUDA
side) that removes or inverts a guard — for example the `setPreciseMath` fast-math
read-back that keeps a "precise" library from silently being fast-math — will **not** turn
anything red. The release ritual is the enforcement, so do not skip it:

> **Before cutting a `gpu/vX.Y.Z` tag, run the `gpu/` test suite by hand on a Mac with a
> GPU, and record the machine and macOS version in the tag message.** Root CI does not
> exercise this module.

Concretely:

0. **Before any of this: `go run -C tools ./preflight`.** It runs what CI's root-module job
   runs — gofmt, build, vet, golangci-lint, cgo-free build, tests — in about a minute,
   pinned GOWORK=off per check, and treats a MISSING linter (or one it cannot build) as
   INCONCLUSIVE rather than a silent skip. Install it as a pre-push hook so it is not a
   thing to remember — the hook is one line, orchestrate-one-command residue, not shell:
   ```
   printf '#!/bin/sh\nexec go run -C tools ./preflight\n' > .git/hooks/pre-push
   chmod +x .git/hooks/pre-push
   ```

   > Added 2026-08-12, after using CI as a first linter rather than a last check cost
   > three round trips in one evening — one of them a genuine `unused` finding that the
   > already-installed local linter reports in three seconds. Two of the other failures
   > that evening were the lint action failing to download its own binary from GitHub's
   > CDN (a 503, then a socket hang up), which is why CI now installs it through the Go
   > module proxy (`install-mode: goinstall`) instead.

0b. **Run the mechanical gate: `go run -C tools ./gpugate`.** Paste its `VERDICT:` line
   into the tag message. It needs NVRTC but **no GPU**, so it runs on any box; if the PTX
   group reports NVRTC unfindable, `pip install nvidia-cuda-nvrtc-cu12==12.9.86
   nvidia-cuda-runtime-cu12` or point `NVRTC_LIB` at an existing install. On darwin that
   group is n/a — NVIDIA ships no NVRTC for Apple Silicon — so a Mac's verdict covers the
   rest and says so.

   The `gpu-kernels` CI job runs the same kernel assertions on every push; the gate is
   still the enforcement point (CI is advisory here by choice — see the note at the end).
1. **Run the device half: `go run -C tools ./gpudevice`, on BOTH a Mac and an NVIDIA
   box.** Paste both `VERDICT:` lines into the tag message — this is the half the
   mechanical gate cannot do for you. It runs every gpu module's suite and reports
   each ok / n/a / FAIL; the `n/a` state (the `*metal` modules on Linux, the `*cuda` modules on
   darwin) is why **no single machine can cover them all** — a Mac's verdict and an NVIDIA
   box's are different halves, and a `gpu/vX.Y.Z` tag needs both.

   > It replaced `cd gpu && CGO_ENABLED=0 go test ./...`, whose `./...` stopped at module
   > boundaries and so tested one of the nine modules and silently skipped the other eight
   > (found 2026-08-12). The eight it missed are the same eight that had never been tagged
   > (below): both are what you get when a tree of sibling modules is treated as one.
2. Push as `townsendmerino` (a second account on this machine 403s on `townsendmerino`
   repos), and author commits as `townsendmerino@gmail.com`.

   > A bare `gh auth switch --user townsendmerino` is a **no-op whenever `GITHUB_TOKEN`
   > is set** — gh resolves that variable before `hosts.yml` and refuses to switch,
   > printing "The value of the GITHUB_TOKEN environment variable is being used for
   > authentication". Clear it for the switch only:
   > `env -u GITHUB_TOKEN -u GH_TOKEN gh auth switch --user townsendmerino`.
   > Note also that git reaches GitHub through `gh auth git-credential` (see
   > `~/.gitconfig`), so the identity is whatever gh resolves — `credential.helper
   > store` is not consulted for github.com, and the `x-access-token` username git
   > reports is how gh presents a token, not a second account.
3. Tag **annotated**, with the environment in the message, so the "tested on" record
   travels with the tag:
   ```
   git tag -a gpu/vX.Y.Z -m "gpu vX.Y.Z — <what changed>
   tested: <machine>, macOS <version>, gpu/ suite green"
   git push origin gpu/vX.Y.Z
   ```
   Bump the **patch** for a fix/hardening with no API change, the **minor** for new
   exported surface.
4. **After the push, verify from outside: `GOWORK=off go run -C tools ./consumergate --tag
   gpu/vX.Y.Z`.** The in-tree gates cannot see a broken `require` — the replaces mask it —
   so this is the only check that sees what a consumer sees. CI's `consumer-resolution` job
   runs the same thing on the pushed tag; run it locally if you want the answer before CI does.

A local `pre-push` hook that runs `go run -C tools ./gpudevice` when a `gpu/v*` tag is being
pushed would enforce this by construction and is welcome — but one machine can only ever
produce one of the two verdicts, so the checklist above is the portable minimum: it turns a habit into a step
someone can visibly fail to complete.

## Backend submodules — the eight that have never been tagged

> **Status, 2026-11-10: all eight have since been tagged** (`gpu/anncuda/v0.1.0`, `gpu/annmetal/v0.2.1`,
> `gpu/enccuda/v0.1.0`, `gpu/encmetal/v0.1.0`, and the four retired tower backends). The section is kept for
> what it found and for the tagging order below. The standing check for this class is now CI's
> `nested modules at their required versions` job (`consumergate --head`): it builds each published nested
> module on main with its replaces dropped, so code that has moved past its `require` goes red before a tag.

`gpu/anncuda`, `gpu/annmetal`, `gpu/enccuda`, `gpu/encmetal`, `gpu/qwencuda`,
`gpu/qwenmetal`, `gpu/visioncuda`, `gpu/visionmetal` are separate Go modules and **none
of them had ever carried a tag** when this was written (2026-08-12). Until 2026-08-12 nothing above said so, and the
consequence was invisible from inside the repo: everything here builds, because each of
them carries `replace` directives into the tree.

**A consumer sees something different, and it was verified rather than reasoned about.**
An external module importing `aikit/gpu/anncuda`:

1. **resolves the backend fine** — Go synthesizes a pseudo-version from the latest
   commit, so the absence of a tag is not itself the problem;
2. **then fails on its dependency**: `require github.com/townsendmerino/aikit/gpu v0.0.0`
   is a version that does not exist —
   `reading .../gpu/@v/v0.0.0.zip: 404 Not Found`.

The `replace` lines are NOT the fault. Go ignores replace directives from a dependency's
go.mod, which is correct and is what the 404 proves — the build tried to fetch
`gpu@v0.0.0` from the proxy rather than following the replace. Keeping them for local
development is fine.

A consumer *can* work around it, which is why this went unnoticed: adding an explicit
`require github.com/townsendmerino/aikit/gpu v0.27.0` makes MVS pick the higher version
and resolution succeeds. **It then fails to compile** —
`dev.SMCount undefined (type *gpu.Device has no field or method SMCount)` — because the
backend's code needs `gpu` surface newer than any tag. That is the real shape of the
problem: `v0.0.0` does not merely fail, it forces every consumer to guess a version, and
a wrong guess surfaces as a compile error inside someone else's dependency.

### Fixing it, in this order

Each layer's `require` must resolve before the layer above it can be tagged, so the
order is not optional:

1. **Root** — tag `vX.Y.Z`. Nothing here depends on the rest of the repo.
2. **`gpu`** — tag `gpu/vX.Y.Z`. Also depends on nothing in-repo (`gpu/go.mod` has no
   replaces).
3. **The four that stay** — run **`go run -C tools ./gpupins --fix`**. It reads the latest
   `gpu/v0.35.x` tag and sets `require github.com/townsendmerino/aikit/gpu <gpu tag>` in the four
   go.mod files (keeping the replaces; their root `aikit` require is not touched), so the version is
   derived from git rather than restated by hand (plus `examples/gpu-ann`, carried but not judged).
   Commit, then tag `gpu/anncuda/vX.Y.Z` and so on. `gpupins` (no `--fix`) is a CI
   gate on every push — the eight pinning a stale tag is the drift that shipped once (root at
   `v1.17.1`, backends still on `v1.17.0`); it is the HOME of the two-series fact, so if this
   bites a fifth time, read `tools/gpupins/main.go` first.

Step 3 cannot be done before steps 1 and 2, because the versions it names have to exist.
The window in between is not a regression: these modules do not resolve for consumers
today either.

Verify from outside afterwards, not from inside the repo — the replaces make an in-tree
check meaningless. That check is now a Go tool: **`GOWORK=off go run -C tools ./consumergate
--tag <tag>`** resolves and builds the tag's module from a scratch module with no replaces,
`GOWORK=off`, and the public proxy as the only source. The `consumer-resolution` CI job
(`.github/workflows/consumer.yml`) runs it on every release tag, and a weekly job runs the
whole published set at `@latest` — so the "does not resolve for consumers" class is a
standing watch, not a thing to remember on release day. A red run cannot unpublish an
immutable tag; it shortens detection to minutes, and the fix is a follow-up tag (above).

### How to tell whether a fix is already released

**Ask `git tag --contains <commit>`, per commit. Do not reason from "commits since
`<tag>`".** The second measures *distance* and says nothing about *release state* — a
commit can sit many commits back and still be unreleased, or be one commit back and
already tagged. Only containment answers the question:

```sh
git tag --list 'gpu/v*' --contains <commit> --sort=v:refname | head -1   # first tag shipping it
grep -rn 'aikit/gpu ' ../goinfer/*/go.mod                               # what consumers require
```

Those two lines together answer "is the consumer blocked?" — which is the only
question that justifies an out-of-cycle tag.

### Recorded non-decision: 2026-08-11, no tag cut

A `gpu/v0.28.0` was proposed to unblock goinfer's C-09 and M-11 audit findings. **It
was not cut, because the premise did not survive checking:**

| commit | first `gpu/` tag containing it |
|---|---|
| `cea19ab` C-09 `Encoder.Err()` | `gpu/v0.26.0` |
| `6bb28fc` C-09 latch at WaitDone/End | `gpu/v0.26.1` |
| `4642b7c` M-11 `MaxThreadgroupMemoryLength()` | `gpu/v0.27.0` — it *is* that tag |

goinfer's `cuda/go.mod` and `metal/go.mod` already require `v0.27.0`, so both findings
were shipped and pinned before the question was asked. Nothing was blocked.

What was actually unreleased: two new `_test.go` files and comment-only edits to three
`.cu` sources and one `.go` file — **the PTX byte-identical**, as the new
reproducibility test proves. No exported surface changed, so the rule above would have
made it a **patch (`v0.27.1`)**, not a minor.

It was declined even at patch level. A Go module tag is **immutable once the proxy
fetches it**, and this one would have announced a property no consumer receives: a
version whose only content is assurance machinery that runs in *this* repo. The three
gates and the first CI job ride along with the next release that has a substantive
reason of its own — likely **v1.0**, where "the GPU modules acquired their first gates
and their first CI" is a real line item rather than the whole changelog.

The general form: *a release needs a reason a consumer can receive.* Test coverage,
lint rules and CI are properties of the repository, not of the artifact.

### What protects `main`, and why the tag ritual is still the enforcement point

> **Corrected 2026-11-10.** This section used to say `main` has no branch protection. It does, and the
> text below describes it as read from GitHub that day (`gh api repos/townsendmerino/aikit/branches/main/protection`).

`main` is a protected branch. The jobs in `ci.yml` are **required status checks** (20 on 2026-11-10: the 18
from before, plus the two `nested modules at their required versions` jobs; the `tools module` job, added
later that day, makes 21), force pushes and branch deletion
are off, and **"Do not allow bypassing the above settings" is off** (`enforce_admins: false`).

What that means in practice:

- **A pull request cannot merge until the required checks pass.** That holds for anyone without admin rights.
- **A maintainer's direct push to `main` still goes through.** A direct push cannot carry passing checks for a
  commit that does not exist yet, so GitHub accepts it from an admin and prints
  `Bypassed rule violations for refs/heads/main: N of N required status checks are expected`. Both development
  boxes push straight to `main`, so for the day-to-day workflow the checks run *after* the push, not before it.
  Watch the run (`gh run watch`), and fix forward if it goes red.
- **So CI is still not what stops a bad release.** A red commit can sit on `main`. The tagging ritual above is
  the enforcement point for a release, because that is where the remaining risk is: a maintainer not looking at
  a check. Do not tag from a commit whose CI run on `main` is not green (step 6).

Turning on admin enforcement would make the checks binding on direct pushes too, which in practice means
PR-only merges. That is the switch to revisit when outside contributors become plausible.
