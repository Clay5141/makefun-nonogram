# Nonogram Solver v2

A single-file, dependency-free nonogram solver written in TypeScript for
Node 22 (standard library only). One run reads every puzzle in an input
directory and writes a solution for each into the output directory, answering
all 10 instances of a set within the 60-second budget. The solver is fully
deterministic: no clock, no randomness, no network access, and every search
is bounded by fixed amounts of work, so repeated runs produce byte-identical
output.

## Usage

```sh
node main.ts <input-dir> <output-dir>
```

Each input file names its width and height, then lists the row clues followed
by the column clues. Each output file is the solved grid, `#` for filled and
`.` for empty, one row per line.

## Algorithm

The solver works in four stages, each feeding the next:

1. **Exact line solving.** Every row and column is solved exactly with a
   forward/backward dynamic program over its block clues. A cell is fixed
   only when every placement consistent with the line agrees on it; the
   process repeats until no line forces anything new. A line with no valid
   placement is a contradiction.
2. **Loopy belief propagation.** When exact propagation stalls, the solver
   runs belief propagation over the row/column factor graph. Each line's
   weighted DP yields per-cell marginals, and damped cavity messages pass
   between rows and columns until the beliefs settle.
3. **Batch decimation.** The most confident cells are fixed in batches,
   with exact line propagation re-run after each batch so a wrong fix is
   caught early. If a batch leads to a contradiction, the grid is restored
   to its pre-batch state and the solver retries with a smaller batch.
4. **Deterministic depth-first search.** Whatever residual grid remains is
   finished by DFS, trying cells in belief order (most confident first),
   with exact propagation at every node.

All budgets are work-based (BP steps, DFS nodes, line solves), never time-
based, so the solver behaves identically on any machine.

## Practice results

Scored with the kit's `grade-local` (`--driver process`), run twice with
identical results (`result_sha256` unchanged):

| Instance | Score |
| -------- | ----- |
| i001–i007, i009, i010 | 1,000,000 each |
| i008 | 0 |

**Total: 900,000 / 1,000,000.** Wall time was about 9 seconds of the
60-second budget, and the regrade was byte-for-byte identical.

The v1 solver (exact line solving + propagation + single-cell probing + DFS)
scored 600,000 and failed the whole 60–70-a-side tier. The v2 belief-
propagation and decimation stages solve 3 of that tier's 4 big puzzles.

**Known gap — i008.** On i008 the belief propagation converges to a wrong
fixed point: an early decimation batch fixes a cell incorrectly, and the
error is only detected later as a both-ways contradiction. Rescues tried so
far — smaller batches, more BP rounds, and row-spread batches — all still
fail i008.

## Note on the scored set

The scored set is drawn after entries close, so the practice numbers above
are a proxy, not a guarantee: they measure this solver against the practice
instances, and the real set may contain puzzles of a different shape or
difficulty.
