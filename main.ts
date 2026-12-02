// Nonogram solver: exact line solving by forward/backward DP, propagation to a
// fixed point, probing (each unknown cell tried both ways), then deterministic
// depth-first search. Fully deterministic: no clock, no randomness, no
// environment reads; the search is bounded by a fixed amount of work (line
// solves / search nodes), never by wall time, so two runs write byte-identical
// output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Shared scratch buffers, reused by every line solve. Nothing here is
// re-entrant (line solving never calls itself), so sharing is safe and avoids
// allocating thousands of small typed arrays during probing and search.
const SC = {
  maxL: 0,
  maxK: 0,
  emptyBefore: new Int32Array(0),
  filledBefore: new Int32Array(0),
  fwd: new Uint8Array(0),
  bwd: new Uint8Array(0),
  canEmpty: new Uint8Array(0),
  fillMark: new Int32Array(0),
  rowBuf: new Int8Array(0),
  rowOut: new Int8Array(0),
  colBuf: new Int8Array(0),
  colOut: new Int8Array(0),
  cnt: new Int32Array(0),
  lineBuf: new Int8Array(0),
  outBuf: new Int8Array(0),
  dr: new Uint8Array(0),
  dc: new Uint8Array(0),
};
function ensureScratch(L, K) {
  if (L > SC.maxL || K > SC.maxK) {
    SC.maxL = Math.max(SC.maxL, L);
    SC.maxK = Math.max(SC.maxK, K);
    SC.emptyBefore = new Int32Array(SC.maxL + 1);
    SC.filledBefore = new Int32Array(SC.maxL + 1);
    SC.fwd = new Uint8Array((SC.maxK + 1) * (SC.maxL + 1));
    SC.bwd = new Uint8Array((SC.maxK + 1) * (SC.maxL + 2));
    SC.canEmpty = new Uint8Array(SC.maxL);
    SC.fillMark = new Int32Array(SC.maxL + 1);
    SC.rowBuf = new Int8Array(SC.maxL);
    SC.rowOut = new Int8Array(SC.maxL);
    SC.colBuf = new Int8Array(SC.maxL);
    SC.colOut = new Int8Array(SC.maxL);
    SC.cnt = new Int32Array((SC.maxK + 1) * (SC.maxL + 1));
    SC.lineBuf = new Int8Array(SC.maxL);
    SC.outBuf = new Int8Array(SC.maxL);
    SC.dr = new Uint8Array(SC.maxL);
    SC.dc = new Uint8Array(SC.maxL);
  }
}

// Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY per cell, `clue` the
// block lengths. Writes into `out` the value forced in every placement of the
// blocks that is consistent with `line`, or UNKNOWN where placements disagree.
// Returns false when no placement fits (contradiction).
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  const emptyBefore = SC.emptyBefore;
  const filledBefore = SC.filledBefore;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;

  // fwd[j * W1 + i]: blocks 0..j-1 fit inside [0, i). fwd[j][0] is never
  // written by the loop below, so it is set to 0 here (no blocks fit in zero
  // cells when blocks remain); the shared buffer may hold stale values.
  const W1 = L + 1;
  const fwd = SC.fwd;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j * W2 + i]: blocks j..k-1 fit inside [i, L). Note bwd[j][L] is never
  // written by the loop below, so it is set to 0 here (no blocks can fit in
  // zero cells when blocks remain); the shared buffer may hold stale values.
  const W2 = L + 2;
  const bwd = SC.bwd;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  // A cell can be empty when some split of the blocks leaves it out.
  const canEmpty = SC.canEmpty;
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // A cell can be filled when some block placement covers it; sweep the
  // feasible placements of every block with a difference array.
  const fillMark = SC.fillMark;
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0
        ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwd[k * W2 + e] === 1
        : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Propagate one puzzle's grid to a fixed point, solving only dirty lines.
// Mutates `grid`. Returns { status: 'solved' | 'stuck' | 'contradiction', work }
// where work counts the line solves spent; stops early once work exceeds
// `budget`, reporting 'stuck' (never a contradiction) so the caller treats a
// spent budget as "unknown", not as "no solution".
function lineSolve(puzzle, grid, budget, dirtyRows, dirtyCols) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  // Fresh line buffers per call (the DP tables inside solveLine stay shared):
  // reusing these across calls proved to corrupt propagation.
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, rows[y], rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, cols[x], colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  }
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

// Whether a fully assigned grid satisfies every clue.
function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  for (let y = 0; y < H; y++) {
    if (!clueEquals(lineClue(grid, y * W, W, 1), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    if (!clueEquals(lineClue(grid, x, H, W), cols[x])) return false;
  }
  return true;
}

function lineClue(grid, start, n, step) {
  const out = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (grid[start + i * step] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function clueEquals(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

// Count a line's placements consistent with its known cells, capped at
// cap + 1 (anything above the cap reports cap + 1, which is all the caller
// needs to rank lines). Counting, not enumerating: a DP over blocks.
function countPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  const emptyBefore = SC.emptyBefore;
  const filledBefore = SC.filledBefore;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const W = L + 1;
  const cnt = SC.cnt;
  for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    cnt[base] = 0; // no blocks fit in zero cells when blocks remain
    for (let i = 1; i <= L; i++) {
      let c = 0;
      if (line[i - 1] !== FILLED) c += cnt[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) c += cnt[s];
        else if (s >= 1 && line[s - 1] !== FILLED) c += cnt[prev + s - 1];
      }
      cnt[base + i] = c > cap ? cap + 1 : c;
    }
  }
  return cnt[k * W + L];
}

// Trial: set one cell on a copy, propagate from just that row and column.
function trial(puzzle, grid, cell, value, budget) {
  const { width: W, height: H } = puzzle;
  const g = grid.slice();
  g[cell] = value;
  ensureScratch(Math.max(W, H), 1);
  const dr = SC.dr;
  const dc = SC.dc;
  dr.fill(0, 0, H);
  dc.fill(0, 0, W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const r = lineSolve(puzzle, g, budget, dr, dc);
  return { grid: g, status: r.status, work: r.work };
}

// Probing: propagate, then for every unknown cell try both values. A value
// that contradicts is ruled out (the other is set); the cells both trials
// agree on are set too. Repeats until a full pass moves nothing. Bounded by
// a deterministic work budget, so it can never run away.
function probe(puzzle, grid, budget) {
  let work = 0;
  let r = lineSolve(puzzle, grid, budget);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(puzzle, grid, cell, FILLED, budget - work);
      work += a.work;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved', work };
      }
      if (work > budget) return { status: 'stuck', work };
      const b = trial(puzzle, grid, cell, EMPTY, budget - work);
      work += b.work;
      if (b.status === 'solved') {
        grid.set(b.grid);
        return { status: 'solved', work };
      }
      if (work > budget) return { status: 'stuck', work };
      if (a.status === 'contradiction' && b.status === 'contradiction') {
        return { status: 'contradiction', work };
      }
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          r = lineSolve(puzzle, grid, budget - work);
          work += r.work;
          if (r.status !== 'stuck') return { status: r.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  }
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

// The cell to branch on: the first ambiguous cell of the line (row or column)
// with the fewest placements above one, counting only lines with at most 20
// unknown cells (a line with more unknowns has far more placements than the
// cap, so it can never win). Falls back to the line with the fewest unknown
// cells when no line qualifies. Returns { cell, row, col }.
function chooseBranch(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const CAP = 32;
  ensureScratch(Math.max(W, H), 1);
  const lineBuf = SC.lineBuf;
  const outBuf = SC.outBuf;
  let bestCell = -1;
  let bestRow = -1;
  let bestCol = -1;
  let bestCount = Infinity;
  let fbCell = -1;
  let fbRow = -1;
  let fbCol = -1;
  let fbUnknown = Infinity;
  const consider = (get, n, clue, isRow, index) => {
    let unknowns = 0;
    let first = -1;
    for (let i = 0; i < n; i++) {
      lineBuf[i] = get(i);
      if (lineBuf[i] === UNKNOWN) {
        unknowns++;
        if (first < 0) first = i;
      }
    }
    if (unknowns === 0) return;
    if (unknowns < fbUnknown) {
      fbUnknown = unknowns;
      fbCell = isRow ? index * W + first : first * W + index;
      fbRow = isRow ? index : first;
      fbCol = isRow ? first : index;
    }
    if (unknowns > 20) return;
    const sub = lineBuf.subarray(0, n);
    const c = countPlacements(sub, clue, CAP);
    if (c <= 1 || c >= bestCount) return;
    if (!solveLine(sub, clue, outBuf)) return;
    for (let i = 0; i < n; i++) {
      if (outBuf[i] === UNKNOWN) {
        bestCount = c;
        bestCell = isRow ? index * W + i : i * W + index;
        bestRow = isRow ? index : i;
        bestCol = isRow ? i : index;
        return;
      }
    }
  };
  for (let y = 0; y < H; y++) {
    consider((x) => grid[y * W + x], W, rows[y], true, y);
  }
  for (let x = 0; x < W; x++) {
    consider((y) => grid[y * W + x], H, cols[x], false, x);
  }
  if (bestCell >= 0) return { cell: bestCell, row: bestRow, col: bestCol };
  if (fbCell >= 0) return { cell: fbCell, row: fbRow, col: fbCol };
  return null;
}

// Depth-first search for one solution. `budget` bounds the work (line solves)
// and `nodeBudget` the search nodes, both deterministic. Propagation at each
// node starts from only the row and column of the cell just set, so a node
// costs a fraction of a full propagation. Returns the solved grid, or null
// when a budget ran out (the caller then writes a well-formed best-effort
// grid) or no solution exists (cannot happen for drawn puzzles).
function search(puzzle, budget, nodeBudget, start) {
  const { width: W, height: H } = puzzle;
  let work = 0;
  let nodes = 0;
  let out = false;
  const visit = (grid, row, col) => {
    if (out) return null;
    if (++nodes > nodeBudget) {
      out = true;
      return null;
    }
    let r;
    if (row < 0) {
      r = lineSolve(puzzle, grid, budget - work);
    } else {
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[row] = 1;
      dc[col] = 1;
      r = lineSolve(puzzle, grid, budget - work, dr, dc);
    }
    work += r.work;
    if (work > budget) out = true;
    if (out || r.status === 'contradiction') return null;
    if (r.status === 'solved') return grid;
    const branch = chooseBranch(puzzle, grid);
    if (!branch) return null;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[branch.cell] = v;
      const found = visit(g, branch.row, branch.col);
      if (found) return found;
      if (out) return null;
    }
    return null;
  };
  return visit(start ? start.slice() : new Int8Array(W * H), -1, -1);
}

// Node budget per instance, scaled by size: large puzzles get fewer nodes
// because each node costs more work, small ones more.
function nodeBudgetFor(puzzle) {
  const n = puzzle.width * puzzle.height;
  if (n >= 3600) return 6000;
  if (n >= 1600) return 15000;
  return 40000;
}

// Work budget (line solves) per instance, scaled the same way.
function workBudgetFor(puzzle) {
  const n = puzzle.width * puzzle.height;
  if (n >= 3600) return 600000;
  if (n >= 1600) return 400000;
  return 300000;
}

// Probing work budget (line solves) per instance, scaled by size.
function probeBudgetFor(puzzle) {
  const n = puzzle.width * puzzle.height;
  if (n >= 3600) return 200000;
  if (n >= 1600) return 150000;
  return 100000;
}

function solvePuzzle(puzzle) {
  // 1. Propagate, then probe: on the medium puzzles probing collapses the
  //    remaining ambiguity to a handful of cells.
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const pr = probe(puzzle, grid, probeBudgetFor(puzzle));
  if (pr.status === 'solved') return grid;
  // 2. If probing left the grid almost empty, the puzzle is too loose for
  //    cell search to finish in budget; answer with the partial grid.
  let unknown = 0;
  for (const c of grid) if (c === UNKNOWN) unknown++;
  if (unknown > 1500) return grid;
  // 3. Otherwise depth-first search from the probed grid.
  const found = search(puzzle, workBudgetFor(puzzle), nodeBudgetFor(puzzle), grid);
  if (found) return found;
  return grid;
}

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const parseClue = (s) => {
    const t = s.trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  for (let y = 0; y < height; y++) rows.push(parseClue(lines[1 + y] ?? '0'));
  const cols = [];
  for (let x = 0; x < width; x++) cols.push(parseClue(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

function gridText(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  const out = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    out.push(s);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
