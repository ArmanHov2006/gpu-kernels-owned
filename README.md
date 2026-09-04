# gpu-kernels-owned

> **FROZEN 2026-09-01.** Paused deliberately, not abandoned.
>
> Five kernels were built, each verified against a CPU reference and reported as a
> number. The lane was stopped after checking what the roles being applied to
> actually ask for: the CUDA requirement turned out to be a *Bonus* line on a
> Machine Learning requisition, not a requirement on the Software Engineer roles
> in scope. Reopen condition: a posting actively being applied to lists CUDA as
> **required**. Nothing else.
>
> What was built: 1000/1000 verified on vector add - 38.3 GFLOP/s naive matmul -
> 2.28x at 2048^3 from coalescing alone - 2.6-3.1x again from tiling - a block
> reduction at 0.322 ms median, 208.5 GB/s, 65% of theoretical bandwidth.
>
> The more transferable result is not a kernel. It is the five specific ways a
> benchmark lies, all five of which were found in this repo's own harness and are
> written up per piece below.
>
> Pieces 8 (roofline) and 9 (softmax) were never started. The ledger below says so.

Five CUDA kernels, written from scratch, each measured rather than assumed.

The kernels are not the point. The point is the instrument: every kernel from piece 3 on is checked against a CPU reference and reported as a **number** — GFLOP/s and effective bandwidth — Piece 8 was to plot all of them against the hardware's roofline; it was never started. "It got faster" is not a result here. "Memory-bound, and now near the roof" is.

**Rules this repo is built under:** editor autocomplete and AI completion are pinned off in `.vscode/settings.json` -- but every piece in this repo was built in Colab, where that pin does not apply and the completion toggle could not be turned off. Piece 7 records the consequence: Colab's AI assist generated a kernel and its data setup unasked, and the cells were deleted rather than fixed. The gap was written down on 2026-08-21 and left open. **Corrected 2026-08-26 -- the rule is now vehicle-independent: kernel bodies are handwritten on paper first, then transcribed.** Paper has no autocomplete, so the rule holds whatever editor the work happens in. **Kernels are hand-typed; benchmark harnesses and prose are not.** From piece 5 on, authorship is stated per piece rather than claimed globally, because the earlier blanket claim was not survivable. A piece counts as owned only when it can be explained cold and rebuilt from blank -- piece 5's first cold gate failed 08-18 and is recorded below; the 08-22 re-gate is what carries the piece.

## Ledger

| # | Piece | Tier | Question it answers | Status |
|---|---|---|---|---|
| 1 | Hello, thread | — | Where does my code physically run? | ✅ |
| 2 | Vector add | — | How do I map N elements onto grid × block? | cold gate RED 2026-08-06; yellow 2026-08-20 (not cold — taken after a re-read); re-gated **green** 2026-08-20 with the page shut. **Owned.** |
| 3 | Naive matmul | — | What does one thread own? | ✅ |
| 4 | Coalescing | — | Why did swapping two loop indices make it several times faster? | cold gate **green** 2026-08-21 — thin: only two areas tested (the bracket, the L1/working-set number). Re-test owed on reuse asymmetry, the float64 accumulator finding, and the benchmark defects. |
| 5 | Tiled matmul | — | What is shared memory *for*? | cold gate RED 2026-08-18; re-gated yellow 2026-08-22, green same day after a break. **Owned.** |
| 6 | Reduction | 3 | How do threads cooperate when the answer is one number? | built and measured — 0.322 ms median (of 3 runs: 0.312/0.334/0.322), 208.5 GB/s, 65% of wire, 1.53x the 0.21ms bracket. Notebook now committed with real outputs. Gate not taken |
| 7 | Benchmark harness | — | How do I know a change actually helped? | built, sanity-checked against piece 4's `matmul1` at 512³ (2.923 ms cold, 1.702/1.699 ms warm vs 2.26 ms archived — explained by piece 4's own clock-ramp finding). Gate not taken |
| 8 | Roofline | — | Is this kernel memory- or compute-bound? | not started — split off from piece 7 on 2026-08-21, too much for one sitting |
| 9 | Softmax | — | Why is this the one every LLM person writes? | |
| ~~10~~ | ~~Fusion~~ | — | Cut 2026-08-17 to hold the 08-25 close. The bandwidth plot and writeup it carried moved to the chapter close. | — |

Nine pieces, not ten. Pieces 7 and 8 were merged and piece 10 was cut on 2026-08-17, against
a measured landing gap of 6 days and 9 days left. The scope bent so the date would not. Piece 7
and 8 were then split back apart on 2026-08-21 — the merge held on paper longer than it held in
practice; nothing else about the 08-25 close changed.

This table summarises; `grades.jsonl` decides. Every cold-gate verdict is written there, one
line per gate, by `.claude/routines/board/grade.py` — never edited by hand. When the table and
the JSONL disagree, the JSONL is the fact and the table is the thing that's wrong, not the other
way round.

## Piece 1 — Hello, thread

`hello.cu` · [`piece-01-hello-thread.ipynb`](piece-01-hello-thread.ipynb) · Colab T4, CUDA 12.8

Launched as `<<<2, 4>>>` — 2 blocks of 4 threads. Each thread computes its own index across the whole grid:

```cuda
int x = blockIdx.x * blockDim.x + threadIdx.x;
```

The three values are supplied per-thread by the hardware, so the single function body produces a different result in each of its 8 concurrent copies.

Output:

```
4 5 6 7 0 1 2 3
```

Every index 0–7, exactly once. The order is scrambled because blocks are scheduled independently and finish whenever they finish — block 1 beat block 0 here. Scrambled output is correct behaviour, not a bug.

**What nearly went wrong.** The first version declared `int x;` without assigning it. `nvcc` emitted `warning #549-D: variable "x" is used before its value is set` — a *warning*, not an error. It would have compiled, run, and printed eight plausible-looking numbers read out of whatever was left in the register. Nothing would have crashed.

That is the failure mode this whole repo is built against: GPU code returns garbage that looks like an answer. A compiler caught it this time. From piece 3 on, a CPU reference catches it instead.

---

## Piece 2 — Vector add

[`piece-02-vecadd.ipynb`](piece-02-vecadd.ipynb) · Colab T4, Numba CUDA

1000 elements, 256 threads per block, launched as 4 blocks — not 3. With 3 blocks there are only 768 workers, so elements 768–999 never get written. Nothing crashes and no error is raised; those elements simply keep whatever was already in that memory, and a check that only reads the first few looks perfect. Blocks come in fixed sizes and one cannot be split, so the only way to cover 1000 elements is to round up and accept the spares.

4 × 256 = 1024 workers for 1000 elements. Each worker reads its own global index, checks the guard, and does one add:

```python
@cuda.jit
def vecadd(a, b, out, n):
  i = cuda.grid(1)
  if i >= n:
    return
  out[i] = a[i] + b[i]
```

`cuda.grid(1)` is the whole mapping in one call — it returns `blockIdx.x * blockDim.x + threadIdx.x`, the worker's position across the entire grid rather than within its own block. The launch computes its block count with integer arithmetic, `blocks = (N + threads - 1) // threads`, which is ceiling division without a float in sight.

The guard is `i >= n`, and it retires the 24 spare workers at indices 1000–1023. Without it, thread 1000 writes `c[1000]` — one past the end of the array. That is either an illegal-address error, which is the lucky outcome because it tells you, or a silent write into whatever allocation sits next on the card. Writing the guard as `i > n` produces exactly the same bug: `1000 > 1000` is false, so thread 1000 slips through. `n` is a count, so the last valid index is `n - 1`.

**The check.** `np.array_equal(out, ref)` against a NumPy reference — all 1000 elements, not the first ten. Exact equality, `True`.

Zero is the right bar here, and it will not be at piece 3. `c[i] = a[i] + b[i]` is a *single* addition: one rounding, nothing accumulated, no order to choose. Both machines round identically, so the results match bit for bit. That is identical error, not absence of error — the sum may still be unrepresentable, but both sides are wrong the same way. Piece 3 sums K products per output element, so K roundings happen in an order each implementation picks for itself, and the difference is nonzero by construction.

**Copying, and the order it has to happen in.** Inputs cross to the device before the launch, the result comes back after. Printing the host array immediately after the launch prints zeros — the result is still sitting in device memory, and the launch is asynchronous so the kernel has not necessarily finished either. `copy_to_host()` is both the transfer and the wait.

**What nearly went wrong.** The launch cell printed a warning and the answer was still correct:

```
NumbaPerformanceWarning: Grid size 4 will likely result in
GPU under-utilization due to low occupancy.
```

Piece 1's near-miss was a *correctness* warning — an uninitialised variable that would have printed plausible garbage. This one is the other kind, and it is easier to ignore precisely because nothing is wrong with the output. A T4 has 40 SMs. This launch created 4 blocks, and a block never splits across SMs, so **36 of the 40 SMs had nothing to do.** The kernel was correct and the machine was 90% idle.

That gap is the entire subject of pieces 7 and 8. "It worked" and "it used the hardware" are different claims, and only one of them is a number.

**Why Numba and not CUDA C.** This piece was originally specified in CUDA C, and the C itself turned out to be the blocker — types in front of variables, manual `cudaMalloc`/`cudaMemcpy` bookkeeping, `printf` format strings — none of which is a GPU idea. Numba keeps every concept that matters identical: threads, blocks, grids, the global index, the guard, explicit device allocation, and copy-over/copy-back are all still here and still written by hand. What it removes is a language prerequisite that was costing time without teaching anything about the machine.

---

## Piece 3 — Naive matmul

[`piece-03-matmul.ipynb`](piece-03-matmul.ipynb) · Colab T4, Numba CUDA

One thread owns one cell of the output. To fill it, it walks a whole row of `A` and a whole column of `B`, multiplying pairs and accumulating — `K` multiply-adds per thread, where `K` is the shared edge that never appears in `C`'s shape:

```python
@cuda.jit
def matmul(A, B, C):
  col, row = cuda.grid(2)
  if row < C.shape[0] and col < C.shape[1]:
    total = 0.0
    for k in range(A.shape[1]):
      total += A[row, k] * B[k, col]
    C[row, col] = total
```

`cuda.grid(2)` returns `(x, y)` — x runs across, so it is the **column**. Unpacking it the other way round runs without error and, on a square matrix, still returns the *correct* answer — measured in piece 4, where the `row, col` kernel passes `allclose` and is simply 2.28x slower. This section originally claimed it produced a transposed result; that was asserted, not tested, and piece 4 disproved it. The real costs of the wrong unpacking are two: every access loses coalescing, and on a **non-square** `C` the grid stops covering the output — with `M=2048, N=1024` the launch spans only 1024 rows, so half of `C` is never written and nothing raises.

**Two roundings, two guards.** The launch rounds up on both axes, so there are two independent tails of spare threads — one down the right edge, one along the bottom, and neither guard covers the other's tail. Guarding only the rows lets a thread compute `row=1, col=6` on a six-column matrix and write to `C[1][6]`. A matrix in memory is one contiguous line, so that address is `1*6 + 6 = 12`, which is also `C[2][0]`. The write lands inside the allocation, corrupts the first element of the next row, and raises nothing.

**Correctness was checked at `M=5, N=6, K=4` with a 16×16 block, deliberately.** Those dimensions do not divide evenly, so both guards actually execute. At 512×512 everything divides exactly, **neither guard ever runs, and the kernel passes with both of them deleted** — a green check at a divisible size proves the arithmetic and nothing at all about the guards.

**The check, and why exact equality had to be abandoned.** Piece 2 used `np.array_equal` and was right to: one addition, one rounding, both machines round identically. Each cell here is a sum of `K = 512` products, accumulated in an order each implementation chooses for itself — this kernel keeps a single running total, while NumPy's BLAS splits the sum across several accumulators. A nonzero difference is guaranteed by construction, and **this kernel is the less accurate side, not the reference.**

So the bar is a bound rather than zero: one float32 operation carries relative error at most `ε ≈ 1.19e-7`, `K` of them accumulate at worst linearly, so a result is accepted when its maximum relative error stays below `K · ε`.

```
M = N = K = 512, block 16×16, grid 32×32

exact match     False        ← expected, not a failure
max abs diff    1.07e-04
max rel diff    7.99e-07     ← accepted
K * eps         6.10e-05     ← the bar; measured error is 76x under it
```

Worth noting the bound is worst-case. Observed error came in near `6.7ε` rather than `512ε`, because the roundings carry random signs and largely cancel; real accumulation tends to grow closer to `√K`. The bound held with room to spare, which is what a bound is for.

**The number.**

```
time            7.01 ms      (single run — see caveat)
GFLOP/s         38.3         2*M*N*K / seconds
bytes moved     1.07 GB      2*M*N*K*4, nothing reused
effective BW    153 GB/s
```

Arithmetic intensity is `2 flops / 8 bytes = 0.25 FLOP/byte` — every thread re-reads an entire row of `A` and an entire column of `B` straight from global memory, and nothing is shared with the threads beside it. That places this kernel far to the left on a roofline: a small fraction of the card's compute ceiling, but roughly half of its memory ceiling. **Memory-bound, and not narrowly.** Pieces 4 and 5 exist to move that dot, and this is the number they have to beat.

**Caveat, stated rather than buried:** 7.01 ms is one run, not a median of many, and the roof comparison is against published T4 figures rather than measured ones. Both get fixed by the harness in piece 7 and the roofline in piece 8; until then this number is provisional.

**What nearly went wrong.** The loop bound was first written as `range(len(row))`. `row` is a single integer — the answer to *where am I*, not *how big is the array* — so that is a `TypeError` at best and the wrong quantity in any case. The rule that came out of it: **inside a kernel, never derive a bound from an index.** Indices say where you are; `.shape` says how big the thing is. `K` is `A.shape[1]`, equivalently `B.shape[0]`, and the fact that those two are the same number is exactly what makes the multiplication legal.

---

## Piece 4 — Coalescing

[`piece-04-coalescing.ipynb`](piece-04-coalescing.ipynb) · Colab T4, Numba CUDA

Piece 3 was already coalesced — its kernel unpacks `col, row = cuda.grid(2)`, and its section above says why. So piece 4 is not a bug fix. **It is the control experiment for a claim piece 3 asserted and never measured:** that putting `x` on columns rather than rows is worth something, and specifically how much.

That means typing the wrong kernel on purpose. `matmul1` is `matmul` with exactly one line different:

```python
row, col = cuda.grid(2)     # matmul  — the uncoalesced control
col, row = cuda.grid(2)     # matmul1 — the coalesced version
```

Same arithmetic, same FLOP count, same result, verified identical against the NumPy reference.

**What the swap does to addresses.** A row-major array is one line of bytes, so `addr(X[i, j]) = (i · ncols + j) · 4`. The **last** index steps 4 bytes; the **first** index jumps a whole row — 8192 bytes at 2048 float32. Within a warp the only thing that varies across lanes is `x`, because `k` is identical in all 32 lanes at any instant. So the question is simply *which index slot did `x` land in.*

| | `A[row, k]` | `B[k, col]` | `C[row, col]` |
|---|---|---|---|
| `row, col` — `x` on **row** (first slot) | 8192 B — scattered | 0 B — broadcast | 8192 B — scattered |
| `col, row` — `x` on **col** (last slot) | 0 B — broadcast | 4 B — coalesced | 4 B — coalesced |

`A` is indexed `[row, k]` and `B` is `[k, col]` — `row` sits first, `col` sits last. All three accesses want `x` on `col`; putting it on `row` pays the row-jump twice.

Memory ships in **32-byte sectors** (8 floats), and the bill is per sector fetched, not per byte used. Counting sectors per warp per `k`, with a 16×16 block:

```
row, col :  A = 16 scattered  +  B = 1 broadcast   =  17 sectors
col, row :  A =  2 broadcast  +  B = 2 coalesced   =   4 sectors
```

**The number.**

```
2048³, block 16×16, median of 11 timed runs per kernel

matmul   (row, col)    0.1889 s     90.9 GFLOP/s
matmul1  (col, row)    0.0830 s    206.9 GFLOP/s
                                     2.28x
```

Both kernels warmed once before timing, each writing to its own device buffer, both verified against the reference. Reproduced across two independent runs — 2.29x then 2.28x.

Across sizes, same method:

```
size    base GF/s    coalesced GF/s    ratio
 256       38.8            94.3        2.43x
 512       43.9           118.9        2.71x
 768       96.4           261.5        2.71x
1024       95.2           258.9        2.72x
1536       82.7           252.5        3.05x
2048       90.9           206.9        2.28x
```

256 and 512 are launch-overhead dominated and prove nothing. The honest plateau is 768–1536, where the coalesced kernel holds 252–261 GF/s. At 2048 it falls to 207 — a bigger working set, less of it resident, which is the same effect the bracket below describes and exactly what piece 5 attacks.

**The prediction was 1.3x, and it was wrong. The interesting part is by how much and why.** Two models bracket it. Reuse across the `k` loop is only possible where stepping `k` stays inside a sector: in `A[row, k]`, `k` is the last index, so one fetch covers 8 consecutive `k`. In `B[k, col]`, `k` is the first index, so every step is a fresh sector and there is no reuse either way.

```
cache holds nothing:    17 / 4                      = 4.25x
cache holds everything: (16/8 + 1) / (2/8 + 2)      = 1.33x
measured                                              2.28x
```

2.28x sits between the brackets, nearer the no-reuse end, and there is a physical reason. Under `row, col`, a single 16×16 block has **16 different rows of `A` in flight at once** — each thread streaming its own row, 8 KB apiece, **128 KB of working set for `A` alone against a 64 KB L1**, with several blocks resident on the same SM competing for it. Sectors are evicted before all 8 `k`-steps consume them, so `A`'s effective divisor is somewhere between 1 and 8 rather than 8.

The bracket is the artifact worth keeping: two models computable in advance, a measurement that lands between them, and a reason for where it landed. That is more useful than a prediction that happened to be right.

**The float64 finding — a real bug, and not the bottleneck.** `inspect_types` showed the accumulator typed as float64, because `total = 0.0` in Python is a double and Numba took it at its word. On a T4, float64 throughput is a small fraction of float32. Changing it to `np.float32(0.0)` brought the PTX to `f64 ops: 0`, `f32 fma: 5`. Worth stating precisely: that fix was verified **structurally, in the PTX, not with a before-and-after benchmark** — its performance effect was never isolated. The finding is that the accumulator was wrong, not that fixing it explains the speed.

**What nearly went wrong — the benchmark, not the kernel.** The first version of the timing cell reported ~2.2x too, and was worthless. Three defects, each of which alone would have invalidated it:

- **No warm-up inside the size loop, and `matmul` was always launched first.** So the base kernel absorbed JIT and allocation cost at every size while the coalesced kernel always ran warm. That is not noise — it is a one-directional bias, and it pushes toward exactly the answer the experiment was hoping for.
- **One timed run per size.** The results wobbled non-monotonically, which is the shape of noise rather than an effect.
- **Both kernels writing the same buffer,** so the final `allclose` only ever graded the second one. A wrong kernel is often a fast kernel.

A fourth was worse than any of them: an early markdown cell reported *"Measured Result: 2.15x"*, a number that appeared nowhere in any output, alongside a decision rule attributed to a ledger that has never contained it. It was deleted rather than corrected.

**It also retires piece 3's number.** Piece 3 measured 38.3 GFLOP/s at 512³ from a single run and flagged it as provisional. The same coalesced kernel, at 512³, median of 11, runs at **118.9 GFLOP/s**. The caveat was right; it was provisional by roughly 3x. The two floating 2048³ figures for the uncoalesced kernel — 91.53 and 105.57, both single runs — are superseded by 90.9.

**The rule that came out of it:** a benchmark with no warm-up, no median, and a shared output buffer will still print a plausible number, and the number will be flattering. Piece 7's harness exists so this is not re-derived by hand every time.

---

## Piece 5 — Tiled matmul, shared memory

[`piece-05-tiling.ipynb`](piece-05-tiling.ipynb) · Colab T4, Numba CUDA · `TILE = 16`

Piece 4 fixed *how* bytes come off global memory. Piece 5 attacks *how many times you go back for them*. A block cooperatively loads a 16×16 tile of A and of B into shared memory, and then each of its 256 threads reads those 512 elements sixteen times before the tile is thrown away.

Per phase, one thread loads exactly two elements — one from A, one from B — no matter how large `K` is:

```python
sA[ty, tx] = A[by*TILE + ty,  p*TILE + tx]
sB[ty, tx] = B[p*TILE + ty,   bx*TILE + tx]
```

There are `ceil(K/TILE)` phases, marching along the shared dimension only. The block grid is `ceil(M/TILE) x ceil(N/TILE)`, which is a different count and easy to conflate with the phase count.

**The awkward size, and why it carries two independent guards.** Correctness is checked at `M,N,K = 75,50,30` against `A_cpu @ B_cpu`, with the bar at `K*eps` rather than equality. Two guards fire at different moments there, which is why that size was chosen: `M = 75` is not divisible by 16, so threads in the last row band have no row to read and load `0.0`; `K = 30` is not divisible by 16, so the final phase runs past the end of the shared dimension and those threads load `0.0` as well. An out-of-range thread cannot simply `return` — it still has to reach every `syncthreads` its block-mates reach — so it writes a zero, and zero contributes nothing to the dot product.

### The barriers are load-bearing, and it was measured rather than asserted

Two twin kernels were built, each identical to the working one with a single `cuda.syncthreads()` deleted. All three ran ten times at 1024³ against the same CPU reference, each run into its own fresh output buffer.

```
kernel                     max abs error over 10 runs
correct                    0.0005493164, ten times, identical
second barrier deleted     1.94  2.01  2.18  2.23  2.25  2.53  2.66  2.82 ...
first barrier deleted      10.40 10.44 10.47 10.79 10.96 11.00 11.02 ... 12.85
```

**The discriminator is determinism, not magnitude.** The correct kernel returns the same answer to the last bit every time, because GPU float arithmetic is deterministic for a fixed launch configuration. There is no such thing as GPU noise. Any variation across identical runs is a synchronisation defect, and the scatter is the whole proof.

The damage is not memory corruption — every value read is a valid float. It is **mispairing**. The inner loop accumulates `sA[ty, t] * sB[t, tx]`, and both factors are supposed to come from the same `k`. When a barrier is missing one of them is stale, so the thread multiplies `A[row, (p-1)*TILE + t]` by `B[p*TILE + t, col]` — two different `k`. That term is the same *size* as every other term, which is exactly why the total still looks like a plausible matrix.

The two defects differ in where they bite. Without the trailing barrier, a fast thread overwrites the tile while a slow thread is still reading it — damage at the **seam** between phases only. Without the leading barrier, threads read the tile before it is written — damage at the **start of every phase, including the first**. Both errors are maxima over 10⁶ entries, so comparing them means comparing tails: a 5× ratio in error corresponds to roughly **25× more mispaired terms** when the leading barrier goes.

**The number that should be frightening:** entries of C at this size are around 256, so an absolute error of 2.2 is **0.9% relative**. The kernel with a deleted barrier does not crash, does not produce NaN, and passes any test written with `rtol=1e-2`. Every single time.

### The number

Tiled against piece 4's coalesced kernel, both in the same session, on the same data, with identical launch geometry.

```
size    coalesced GF/s     tiled GF/s      ratio
        fwd     rev        fwd     rev     fwd    rev
 768   113.3   226.4      155.9   721.3    1.38   3.19
1024   183.3   187.5      535.5   577.5    2.92   3.08
1536   183.6   146.1      518.5   374.3    2.82   2.56
2048   187.9   148.4      514.0   382.7    2.74   2.58
```

**The honest headline is a range: 2.6–3.1×**, taken from the sizes where the two runs agree. It is a range rather than a number because of what the paired columns show, which is the more useful finding.

**The fifth benchmark defect.** Piece 4's writeup named four ways a benchmark lies. Here is a fifth, and it is larger than any of them. Running the size loop in reverse moved 768's tiled figure from **155.9 to 721.3 GFLOP/s — 4.6×, same kernel, same size, same data.** Warm-up was already per-kernel and inside the size loop, and that is not enough: GPU clocks ramp **once, globally**, under sustained load, so whichever size is measured first pays for the entire ramp. The fix is to run the whole size loop twice and discard the first pass. This table was produced before that fix, which is why it reports a range instead of pretending to a headline figure.

768 is a different regime rather than an outlier to explain away: A and B at 768³ total 4.7 MB against the T4's 4 MB L2, so that size sits close to L2-resident and is not measuring what the larger sizes measure.

**The bracket.** Traffic per output element falls by `TILE`, so at `TILE = 16` the ceiling is `0.25 x 16 = 4 FLOP/byte`, and `320 GB/s x 4 = 1280 GFLOP/s`. That predicts far more than 3×. Backing reuse out of the measured times instead — DRAM bytes cannot exceed `320 GB/s x time`, against `8.59 GB` of requests at 1024³:

```
coalesced  11.46 ms  ->  reuse >= 2.3x    the cache, unasked
tiled       3.72 ms  ->  reuse >= 7.2x    shared memory, deliberate
                          7.2 / 2.3 = 3.1x = the measured ratio
```

So the bracket is: if tiling achieved its full 16× against a cache already delivering 2.3×, the ratio would be **7.0×**; if tiling added nothing the cache had not already taken, **1.0×**. Measured **2.6–3.1×**, near the bottom of that bracket.

**Tiling achieved 7.2× of a theoretical 16× — under half.** Those reuse figures assume 100% of peak bandwidth, which no kernel reaches; at a realistic 75–85% achieved, true reuse is nearer 8.5–9.6×, still only 55–60% of ideal. The remainder is barrier and shared-memory cost that a bytes-moved model does not price. The lesson is piece 4's in a new costume: **the cache was already doing part of tiling's job for free, so tiling could only ever sell the difference.**

### What nearly went wrong

**The control and the treatment were briefly the same kernel.** The first version of the race driver called the broken kernel in both loops. It would have printed two scattered lists and confirmed itself. An experiment whose control equals its treatment always reproduces.

**The driver multiplied the previous run's data.** New host arrays were built at 1024 while the launches still referenced device arrays from the 75×50×30 run. Nothing connected them. That is piece 1's warning in a new costume — it produces numbers, and the numbers mean nothing.

**No prediction was pre-registered for any of the three experiments.** Two were run and read afterwards. The one prediction made out loud — that deleting the leading barrier would produce a *smaller* error than deleting the trailing one — was wrong by 5×, and that wrongness is what taught the seam-versus-every-phase distinction. The two unwritten predictions taught nothing.

### Authorship, stated plainly

The kernels in this piece — `matmul_shared` and both deliberately broken twins — were hand-typed with AI assistance off. **The benchmark harness and this README section were written by Claude.** The cold gate on this piece was attempted before any of the work above and **failed**: shared-memory scope and lifetime, barrier placement and the phase count were all unrecoverable with the notebook closed, and the phase count was conflated with the block count. By this repo's own definition that means piece 5 is **not yet owned**, and it is recorded as such rather than quietly ticked.

---

*Bandwidth plot and the chapter writeup land at the close.*
