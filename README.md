# Nonogram solver

A single-file, dependency-free nonogram solver (`main.ts`, Node 22, stdlib
only). One run answers all 10 instances of a set within a single 60 s wall
budget, deterministically: no clock reads, no randomness, no network.

## Algorithm

1. **Exact line solving.** Each row/column is solved exactly with a
   forward/backward dynamic program over its block placements: a cell is
   fixed only when every placement consistent with the known cells agrees
   on it. This is the standard O(blocks x length) line solver.
2. **Propagation to a fixed point.** Dirty rows/columns are re-solved until
   nothing changes (or a contradiction appears).
3. **Probing.** Every unknown cell is tried both ways; a value that
   contradicts is ruled out, and cells both trials agree on are set. This
   collapses the medium puzzles (40–50 a side) from ~1,900 unknowns to a
   few dozen.
4. **Deterministic backtracking.** When propagation and probing stall,
   branch on the first ambiguous cell of the row/column with the fewest
   line placements (counted by a capped DP, never enumerated), try filled
   first, and propagate from only the changed row and column after each
   guess. The search is bounded by a fixed, size-scaled work budget (line
   solves and nodes) — never by the clock — so two executions write
   byte-identical output.
5. **Graceful fallback.** If a puzzle is too loose for search (probing
   leaves most cells unknown), the instance is still answered with a
   well-formed grid (partial propagation, unknowns empty), so the other
   instances still score.

Implementation notes: the DP tables inside the line solver are shared
scratch (proved identical to a fresh-allocation reference on 13,424 random
lines), while each propagation pass uses fresh line buffers — sharing those
proved to corrupt propagation, so they are allocated per call.

## Practice score

600,000 / 1,000,000 on the kit practice set: instances i001–i006 solved,
i007–i010 unsolved. Total runtime about 15 s on the build machine (budget
60 s). The four unsolved instances are the 60–70-a-side tier: their clues
are so loose (median line placements ~10^8–10^9) that line solving fixes
almost nothing and single-cell probing moves ~1 cell, so the search has no
purchase; simulated-annealing prototypes also plateau well above zero cost
on them. They are answered with well-formed grids and score 0.

The house baseline (line-guess 1.0.0, line solving plus at most 100 shallow
guesses) scores far below this on the same set.

## License

MIT — see `LICENSE`.
