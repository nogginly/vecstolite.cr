# Scope

Outstanding work, tracked in two buckets. **Completed items are deleted, not
ticked** — this file is a worklist, not a changelog. It should grow through the
early phases and dissolve as the design settles.

- **MUST FIX** — blocks progress, or is cheap now and expensive later.
- **WILL FIX** — real, but deliberately not now.

Anything settled belongs in code comments or design documentation; anything
outstanding belongs here, because nobody greps a codebase for open questions.

---

## MUST FIX

**`allowed:` on `search` and `search_vector` (`DESIGN.md` §8).** The second
half of the extension work: a knowledge-graph layer must restrict a search to
entries it chooses — only entities, say. `Index::Strategy#search` already takes
`allowed : Set(Int64)?`, but HNSW applies it after the beam, so a selective set
returns nothing, and a caller that treats "no match" as "create" silently
duplicates data. The routing must therefore ship with the argument:

1. An exact scan over the allowed ids when `allowed.size <= flat_threshold`
   or `allowed.size / size < 0.05`; otherwise the index with `allowed`,
   oversampled as today. Thresholds settable at open.
2. A `Repository` read of the vectors for a set of ids, through `json_each`
   rather than a long `IN` list, excluding tombstones in SQL, and reusing one
   buffer (unlike `Index::Flat`, below).
3. Specs: routing picks the expected branch; the exact branch equals Flat
   restricted to the same live ids, tombstones in the set included; the
   post-filter branch, forced with `flat_threshold: 0`, meets a recall floor
   measured separately for 10% and 50% sets, with the guard against 1.0. The
   existing harness bypasses `Store`, so this needs a Store-level one.
4. Reword `DESIGN.md` §8 and §10, which say tombstones are excluded through
   `allowed`; the build drops them in `resolve` and will keep doing so.

**Release a tombstoned entry's key.** `Repository#tombstone` clears text, meta
and payload but not `key`, and `check_key_available` finds tombstoned rows, so
a deleted key cannot be added again until `compact!`. Any re-ingest under
deterministic keys hits this. Set `key = NULL` in both tombstone statements,
and say in the README that `get_by_key` on a deleted key returns `nil`. A
separate small PR.

---

## WILL FIX

**`upsert` (`DESIGN.md` §14, question 2 — deferred from 0.7.0).** A changed
text means a new vector and a new graph position, so the entry's id *must*
change — and an `upsert` that returns a different id than the entry had is a
trap for any caller holding the old one. Delete-then-add says the same thing
in two lines, with the new id impossible to miss. Adding it later is a new
method, not a breaking change; revisit if idempotent re-ingest (W2b) wants it.

**`compact!` does not shrink the file.** SQLite keeps freed pages for reuse
rather than returning them, so a store at 10,000 entries measured 41.2 MB
before compacting half its entries away and 40.9 MB after. The space is reused
by later inserts; only `VACUUM` returns it to the filesystem, and it rewrites
the whole file to do so. A `vacuum:` option on `compact!`, or a separate
`vacuum!`, would give callers the choice.

**Attribute the ingest slowdown.** Between two benchmark runs, inserts at
10,000 entries went from 1.52 ms to 3.73 ms with a memory cache, and rebuilds
slowed in step (`compact!` 13 s to 33 s); queries did not change. Two things
changed in between: every benchmark sentence gained a shared word and a unique
tag, and neighbour selection began keeping tied candidates. One A/B settles it
— `ingest --sizes 10000` with the tie comparison temporarily strict. If the
tie rule is the cause, it is a trade between duplicate recall (0.79 → 1.0) and
insert speed, to be documented as such. No schema involvement either way: a
changed rule applies to new inserts, and to a whole graph at its next
`compact!`.

**Footprint figures.** The suite now reports the store's own node-cache
accounting (`stats[:cache_bytes]`), after two attempts to measure the process
heap failed: its high-water mark never shrinks, and bytes in use went negative
under a conservative collector. Re-run `footprint` to replace the 3.3 KB per
node the README currently derives from the code.

**Metadata filtering (`DESIGN.md` §8).** The `Filter` AST over `json_extract`,
with selectivity routing between post-filtered HNSW and an exact scan over
matching rows. Deferred to after 0.7.0: it is net new capability rather than
core, and no current workload needs it. `meta` is already JSON and the
selectivity routing touches no schema, so nothing about deferring it is
expensive. W2b (chunked document knowledge) is the likely first consumer.

**int8 vector quantisation (`DESIGN.md` §5.3).** The `encoding` metadata key is
already written, so this needs no migration. A 768-dimension vector drops from
3 KB to 768 bytes: 4× less storage, 4× more nodes per byte of cache. The
largest single lever for W2a and W2b, whose constraint is memory per agent
instance. Costs some recall, which the §7 harness can quantify.

**Automatic compaction.** W2a accumulates tombstones with no natural
maintenance window, and `compact!` being invisible to callers now (stable ids)
makes triggering it automatically safe. Needs a threshold with a number behind
it — benchmark 6.

**Crash recovery validation.** The atomicity argument is structural: every
operation writes its graph metadata inside the transaction that writes the rows
it describes. No test exercises an actual mid-transaction failure, which would
need fault injection into the repository rather than a black-box spec.

**Readonly stores cannot rebuild.** Opening readonly with an unsaved graph, or
with a different index strategy, raises rather than serving reads. Building the
graph in memory without persisting it would work, and is the obvious fix if a
readonly consumer appears.

**Count index rebuilds.** A rollback after an index write rebuilds the index;
one without does not. Nothing exposes which happened, so the specs check that
the store is correct afterwards but not that a needless rebuild was avoided. A
`rebuilds` figure in `stats` would close that, and help benchmarks too.

**Suite runtime.** 28 seconds, dominated by the 500-entry volume specs and the
2,000-vector recall harness. Tag them, or shrink the corpora, if it starts
costing more than it catches.

**`StaticEmbedder#embed_all`.** Still one at a time. Cheap to batch through the
tokenizer and the embedding table, and worth doing when W2b's bursty document
ingest is real.

**`Index::Flat` allocates a vector per row.** Scanning 1,000 entries of 768
dimensions takes 6.72 ms, where the arithmetic alone — some 750k multiply-adds
— should take well under a millisecond. The cost is per-row: a SQLite fetch
plus `unpack_vector` building a fresh 3 KB slice that is discarded
immediately. A reusable buffer through `Repository#each_live_vector` would
likely take most of it back. Matters for the recall harness and for anyone
using Flat on a store of any size; does not affect HNSW, which reads a handful
of nodes per query.

**Drop the `simd` dependency.** Exactly one function is used — `dot`, at three
call sites (`vector_embedder.cr`, `index/strategy.cr`,
`embedder/static_embedder.cr`) — and only its scalar path, since CPU-specific
SIMD measured slower once Crystal 1.20 moved to an LLVM that auto-vectorises
scalar maths well. Upstream's scalar `dot`
(`spider-gazelle/simd`, `src/simd/scalar.cr:154`) is the naive bounds-checked
loop `acc += a[i] * b[i]`, with no fast-math or unrolling, so a local
`Vecstolite::Vec.dot` using `unsafe_fetch` should at worst match it.

Do it behind the existing `VECM` indirection, so switching back to hardware
SIMD stays a one-line change, and measure before removing the shard rather
than assuming: LLVM will only vectorise a float reduction if allowed to
reorder the additions, which strict IEEE semantics forbid. int8 quantisation
will need its own dot product regardless, and a small internal maths module
gives it somewhere to live.

**The hybrid storage engine (`DESIGN.md` §5.2).** Vectors and neighbours in an
append-only mmap'd side file, with SQLite keeping all truth about offsets.
Reachable because `Repository` owns every SQL statement. Only worth it if
benchmarks say so, and nothing currently says so.
