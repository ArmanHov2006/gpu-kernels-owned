# gpu-kernels-owned

Ten CUDA kernels, written from scratch, each measured rather than assumed.

The kernels are not the point. The point is the instrument: every kernel from piece 3 on is checked against a CPU reference and reported as a **number** — GFLOP/s and effective bandwidth — and piece 8 plots all of them against the hardware's roofline. "It got faster" is not a result here. "Memory-bound, and now near the roof" is.

**Rules this repo is built under:** editor autocomplete and AI completion are off (pinned in `.vscode/settings.json`); every line is hand-typed; a piece counts as owned only when it can be explained cold and rebuilt from blank.

## Ledger

| # | Piece | Question it answers | Status |
|---|---|---|---|
| 1 | Hello, thread | Where does my code physically run? | ✅ |
| 2 | Vector add | How do I map N elements onto grid × block? | ✅ |
| 3 | Naive matmul | What does one thread own? | ✅ |
| 4 | Coalescing | Why did swapping two loop indices make it several times faster? | |
| 5 | Tiled matmul | What is shared memory *for*? | |
| 6 | Reduction | How do threads cooperate when the answer is one number? | |
| 7 | Benchmark harness | How do I know a change helped? | |
| 8 | Roofline | Is this kernel memory-bound or compute-bound? | |
| 9 | Softmax | Why is this the one every LLM person writes? | |
| 10 | Fusion | Why is one kernel faster than two correct kernels? | |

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

`cuda.grid(2)` returns `(x, y)` — x runs across, so it is the **column**. Unpacking it the other way round produces a transposed result that runs without error and looks entirely plausible.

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

*Writeup lands at piece 10, with the bandwidth plot.*
