# gpu-kernels-owned

Ten CUDA kernels, written from scratch, each measured rather than assumed.

The kernels are not the point. The point is the instrument: every kernel from piece 3 on is checked against a CPU reference and reported as a **number** — GFLOP/s and effective bandwidth — and piece 8 plots all of them against the hardware's roofline. "It got faster" is not a result here. "Memory-bound, and now near the roof" is.

**Rules this repo is built under:** editor autocomplete and AI completion are off (pinned in `.vscode/settings.json`); every line is hand-typed; a piece counts as owned only when it can be explained cold and rebuilt from blank.

## Ledger

| # | Piece | Question it answers | Status |
|---|---|---|---|
| 1 | Hello, thread | Where does my code physically run? | ✅ |
| 2 | Vector add | How do I map N elements onto grid × block? | |
| 3 | Naive matmul | What does one thread own? | |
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

*Writeup lands at piece 10, with the bandwidth plot.*
