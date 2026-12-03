// Nonogram solver v2: exact line solving by forward/backward DP, loopy
// belief propagation over the row/column factors (weighted DP gives each
// line's per-cell marginals), batch decimation of the most confident cells,
// and a deterministic depth-first finisher for the residual. Fully
// deterministic: no clock, no randomness, no environment reads. Every
// search is bounded by fixed amounts of work (BP steps, DFS nodes, line
// solves), never by wall time, so two runs write byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const parseClue = (s) => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  for (let y = 0; y < height; y++) rows.push(parseClue(lines[1 + y]));
  const cols = [];
  for (let x = 0; x < width; x++) cols.push(parseClue(lines[1 + height + x]));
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

// Whether a fully assigned grid satisfies every clue.
function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  for (let y = 0; y < H; y++) {
    if (!clueEquals(lineBlocks(grid, y * W, W, 1), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    if (!clueEquals(lineBlocks(grid, x, H, W), cols[x])) return false;
  }
  return true;
}

function lineBlocks(grid, start, n, step) {
  const out = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (grid[start + i * step] === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function clueEquals(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

// Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY per cell, `clue`
// the block lengths. Writes into `out` the value forced in every placement
// consistent with `line`, or UNKNOWN where placements disagree. Returns
// false when no placement fits (contradiction).
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const ePre = new Int32Array(L + 1);
  const fPre = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    ePre[i + 1] = ePre[i] + (line[i] === EMPTY ? 1 : 0);
    fPre[i + 1] = fPre[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => ePre[b] - ePre[a] === 0;
  const noFilled = (a, b) => fPre[b] - fPre[a] === 0;
  // fwd[j][i]: blocks 0..j-1 fit inside [0, i).
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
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
        ok = j === 1
          ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  // bwd[j][i]: blocks j..k-1 fit inside [i, L).
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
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
        ok = j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  // A cell can be empty when some split of the blocks leaves it out.
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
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
  const mark = new Int32Array(L + 1);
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
      mark[s]++;
      mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Shared deterministic work meter: counts every exact line solve across
// the whole run, so all budgets are work-based, never clock-based.
const METER = { solves: 0 };

// Propagate one puzzle's grid to a fixed point, solving only dirty lines.
// Mutates `grid`. Returns 'solved', 'stuck' or 'contradiction'. When
// `dirtyRows`/`dirtyCols` are given, only those lines are solved at first;
// the loop still runs to a fixed point from there.
function propagate(puzzle, grid, dirtyRows, dirtyCols) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let round = 0; round < 200; round++) {
    let more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        // A line can become full by the perpendicular direction's solves,
        // so a full line must still be checked against its clue: skipping
        // it would miss the contradiction and poison everything downstream.
        if (!clueEquals(lineBlocks(grid, y * W, W, 1), rows[y])) {
          return 'contradiction';
        }
        continue;
      }
      METER.solves++;
      if (!solveLine(rowBuf, rows[y], rowOut)) return 'contradiction';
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
      if (unknown === 0) {
        // Same check as for rows: a column completed by row solves must
        // still be verified against its clue.
        if (!clueEquals(lineBlocks(grid, x, H, W), cols[x])) {
          return 'contradiction';
        }
        continue;
      }
      METER.solves++;
      if (!solveLine(colBuf, cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
    if (!more) break;
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return 'stuck';
  }
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

// Count a line's placements consistent with its known cells, capped at
// cap + 1 (anything above the cap reports cap + 1). Counting, not
// enumerating: a DP over blocks.
function countPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const ePre = new Int32Array(L + 1);
  const fPre = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    ePre[i + 1] = ePre[i] + (line[i] === EMPTY ? 1 : 0);
    fPre[i + 1] = fPre[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => ePre[b] - ePre[a] === 0;
  const noFilled = (a, b) => fPre[b] - fPre[a] === 0;
  const W = L + 1;
  const cnt = new Float64Array((k + 1) * W);
  for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    cnt[base] = 0;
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

// The cell to branch on in the finisher: the first ambiguous cell of the
// line (row or column) with the fewest placements above one, counting only
// lines with at most 20 unknown cells. Falls back to the line with the
// fewest unknown cells when no line qualifies. Returns a cell index, or -1.
function chooseBranchCell(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const CAP = 64;
  const lineBuf = new Int8Array(Math.max(W, H));
  const outBuf = new Int8Array(Math.max(W, H));
  let bestCell = -1;
  let bestCount = Infinity;
  let fbCell = -1;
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
    }
    if (unknowns > 20) return;
    const c = countPlacements(lineBuf.subarray(0, n), clue, CAP);
    if (c <= 1 || c >= bestCount) return;
    if (!solveLine(lineBuf.subarray(0, n), clue, outBuf.subarray(0, n))) return;
    for (let i = 0; i < n; i++) {
      if (outBuf[i] === UNKNOWN) {
        bestCount = c;
        bestCell = isRow ? index * W + i : i * W + index;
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
  return bestCell >= 0 ? bestCell : fbCell;
}

// Depth-first finisher for the residual grid. `beliefs` (optional) orders
// the two values at each branch: the believed value first. `work` carries
// the shared deterministic budgets (nodes, line solves) so the finisher
// can never run away; it returns the solved grid or null.
function dfsFinish(puzzle, startGrid, beliefs, work) {
  const { width: W, height: H } = puzzle;
  let nodes = 0;
  let out = false;
  const visit = (grid, row, col, depth) => {
    if (out || depth > 600) return null;
    if (++nodes > work.nodeBudget) { out = true; return null; }
    let status;
    if (row < 0) {
      status = propagate(puzzle, grid);
    } else {
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[row] = 1;
      dc[col] = 1;
      status = propagate(puzzle, grid, dr, dc);
    }
    if (METER.solves > work.solveCap) out = true;
    if (out || status === 'contradiction') return null;
    if (status === 'solved') return grid;
    const cell = chooseBranchCell(puzzle, grid);
    if (cell < 0) return null;
    const first = beliefs && beliefs[cell] < 0.5 ? EMPTY : FILLED;
    const order = first === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const v of order) {
      const g = grid.slice();
      g[cell] = v;
      const found = visit(g, (cell / W) | 0, cell % W, depth + 1);
      if (found) return found;
      if (out) return null;
    }
    return null;
  };
  const found = visit(startGrid.slice(), -1, -1, 0);
  work.nodesUsed += nodes;
  return found;
}

// Weighted line marginals for belief propagation. `w[i]` is the incoming
// weight that cell i is filled (the other direction's message); a weight of
// exactly 0 or 1 means the cell is fixed. Returns, per cell, the factor's
// message that the cell is filled, with the cell's own incoming weight
// divided out (the cavity message), or null when no placement is
// consistent with the fixed cells. Soft weights are clamped to
// [0.001, 0.999] so a confident belief can never become an exact 0/1 hard
// constraint, and block products use a zero-count prefix so a fixed-empty
// cell cannot turn later products into 0/0 = NaN.
function lineMarginals(w, clue) {
  const L = w.length;
  const k = clue.length;
  const w1 = new Float64Array(L);
  const w0 = new Float64Array(L);
  for (let i = 0; i < L; i++) {
    const v = w[i];
    if (v === 0) { w1[i] = 0; w0[i] = 1; }
    else if (v === 1) { w1[i] = 1; w0[i] = 0; }
    else {
      const c = Math.min(0.999, Math.max(0.001, v));
      w1[i] = c;
      w0[i] = 1 - c;
    }
  }
  const pref = new Float64Array(L + 1);
  const zc = new Int32Array(L + 1);
  pref[0] = 1;
  for (let i = 0; i < L; i++) {
    pref[i + 1] = pref[i] * (w1[i] === 0 ? 1 : w1[i]);
    zc[i + 1] = zc[i] + (w1[i] === 0 ? 1 : 0);
  }
  const blockProd = (s, e) => (zc[e] - zc[s] > 0 ? 0 : pref[e] / pref[s]);
  // fwd[j][i]: total weight of placing blocks 0..j-1 inside [0, i).
  const W1 = L + 1;
  const fwd = new Float64Array((k + 1) * W1);
  fwd[0] = 1;
  for (let i = 1; i <= L; i++) fwd[i] = fwd[i - 1] * w0[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = fwd[base + i - 1] * w0[i - 1];
      const s = i - len;
      if (s >= 0) {
        const left = j === 1
          ? fwd[s]
          : s >= 1 ? fwd[prev + s - 1] * w0[s - 1] : 0;
        v += left * blockProd(s, i);
      }
      fwd[base + i] = v;
    }
  }
  const Z = fwd[k * W1 + L];
  if (!(Z > 0)) return null;
  // bwd[j][i]: total weight of placing blocks j..k-1 inside [i, L).
  const W2 = L + 2;
  const bwd = new Float64Array((k + 1) * W2);
  for (let i = L; i >= 0; i--) {
    bwd[k * W2 + i] = i === L ? 1 : bwd[k * W2 + i + 1] * w0[i];
  }
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = bwd[base + i + 1] * w0[i];
      const e = i + len;
      if (e <= L) {
        const right = j === k - 1
          ? bwd[k * W2 + e]
          : e < L ? w0[e] * bwd[next + e + 1] : 0;
        v += blockProd(i, e) * right;
      }
      bwd[base + i] = v;
    }
  }
  // Filled weight per cell: sum over every feasible placement of a block
  // covering the cell, accumulated with a difference array.
  const out = new Float64Array(L);
  const diff = new Float64Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const left = j === 0
        ? fwd[s]
        : s >= 1 ? fwd[j * W1 + s - 1] * w0[s - 1] : 0;
      if (left === 0) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwd[k * W2 + e]
        : e < L ? w0[e] * bwd[(j + 1) * W2 + e + 1] : 0;
      const pw = left * blockProd(s, e) * right;
      if (pw > 0) { diff[s] += pw; diff[e] -= pw; }
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    const pFill = run / Z;
    let pe = 0;
    for (let j = 0; j <= k; j++) pe += fwd[j * W1 + c] * bwd[j * W2 + c + 1];
    const pEmpty = (w0[c] * pe) / Z;
    let m1;
    if (w1[c] === 0) m1 = 0;
    else if (w0[c] === 0) m1 = 1;
    else {
      const a = pFill / w1[c];
      const b = pEmpty / w0[c];
      const s = a + b;
      m1 = s > 0 ? a / s : 0.5;
    }
    out[c] = m1;
  }
  return out;
}

// Belief propagation + batch decimation. Messages bR (from rows) and bC
// (from columns) start neutral; each round recomputes every line's cavity
// marginals from the other direction's messages (Jacobi schedule, damped
// 1/2) and clamps them soft. Then the most confident unknown cells are
// fixed in one batch -- but only cells whose belief clears a confidence
// threshold, so a late, low-confidence batch cannot poison the grid --
// and the grid is exactly propagated. A batch that contradicts is retried
// halved, then as a single flipped cell; anything worse restores the grid
// to before the batch and reports 'failed' so the caller can finish with
// search instead. Returns { status, beliefs } with status 'solved',
// 'stalled' (nothing confident enough left), 'failed' or 'steps-out'.
function bpDecimate(puzzle, grid, opts, work) {
  const { width: W, height: H } = puzzle;
  const N = W * H;
  const bR = new Float64Array(N).fill(0.5);
  const bC = new Float64Array(N).fill(0.5);
  const syncFixed = () => {
    for (let i = 0; i < N; i++) {
      if (grid[i] === FILLED) { bR[i] = 1; bC[i] = 1; }
      else if (grid[i] === EMPTY) { bR[i] = 0; bC[i] = 0; }
    }
  };
  const rowW = new Float64Array(W);
  const colW = new Float64Array(H);
  const nR = new Float64Array(N);
  const nC = new Float64Array(N);
  let rounds = opts.roundsFirst;
  for (let step = 0; step < opts.maxSteps; step++) {
    if (work.bpSteps >= work.bpStepCap) return { status: 'steps-out', beliefs: null };
    work.bpSteps++;
    syncFixed();
    let bad = false;
    for (let it = 0; it < rounds && !bad; it++) {
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) rowW[x] = bC[y * W + x];
        const m = lineMarginals(rowW, puzzle.rows[y]);
        if (!m) { bad = true; break; }
        for (let x = 0; x < W; x++) nR[y * W + x] = m[x];
      }
      if (bad) break;
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) colW[y] = bR[y * W + x];
        const m = lineMarginals(colW, puzzle.cols[x]);
        if (!m) { bad = true; break; }
        for (let y = 0; y < H; y++) nC[y * W + x] = m[y];
      }
      if (bad) break;
      for (let i = 0; i < N; i++) {
        if (grid[i] === UNKNOWN) {
          bR[i] = Math.min(0.999, Math.max(0.001, 0.5 * bR[i] + 0.5 * nR[i]));
          bC[i] = Math.min(0.999, Math.max(0.001, 0.5 * bC[i] + 0.5 * nC[i]));
        }
      }
    }
    if (bad) return { status: 'failed', beliefs: null };
    rounds = opts.roundsWarm;
    // Beliefs and the confidence-ranked candidate list.
    const beliefs = new Float64Array(N);
    const cands = [];
    let unk = 0;
    for (let i = 0; i < N; i++) {
      if (grid[i] !== UNKNOWN) continue;
      unk++;
      const a = bR[i] * bC[i];
      const b = (1 - bR[i]) * (1 - bC[i]);
      const p = a + b > 0 ? a / (a + b) : 0.5;
      beliefs[i] = p;
      const cf = Math.abs(p - 0.5);
      if (cf >= opts.threshold) cands.push([cf, i, p]);
    }
    if (unk === 0) {
      return { status: verify(puzzle, grid) ? 'solved' : 'failed', beliefs };
    }
    if (cands.length === 0) return { status: 'stalled', beliefs };
    cands.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    const saved = grid.slice();
    let q = Math.min(opts.batch, cands.length);
    let ok = false;
    while (q >= 1 && !ok) {
      grid.set(saved);
      for (let t = 0; t < q; t++) {
        const [, i, p] = cands[t];
        grid[i] = p >= 0.5 ? FILLED : EMPTY;
      }
      const s = propagate(puzzle, grid);
      if (s === 'solved') return { status: 'solved', beliefs };
      if (s === 'stuck') { ok = true; break; }
      q = (q / 2) | 0;
    }
    if (!ok) {
      // Even the single most confident cell contradicts: try it flipped.
      // If that contradicts too, an earlier batch was wrong; restore and
      // let the caller finish with search from the pre-batch grid.
      grid.set(saved);
      const [, i, p] = cands[0];
      grid[i] = p >= 0.5 ? EMPTY : FILLED;
      const s = propagate(puzzle, grid);
      if (s === 'solved') return { status: 'solved', beliefs };
      if (s === 'stuck') continue;
      grid.set(saved);
      return { status: 'failed', beliefs };
    }
  }
  return { status: 'steps-out', beliefs: null };
}

// Work budgets per puzzle, scaled by size. Big puzzles get more BP steps
// but fewer DFS nodes, since each node costs more work there.
function budgetsFor(puzzle) {
  const n = puzzle.width * puzzle.height;
  if (n >= 3600) return { maxSteps: 80, batch: 25, threshold: 0.15, nodeBudget: 1500 };
  if (n >= 1600) return { maxSteps: 60, batch: 25, threshold: 0.15, nodeBudget: 4000 };
  return { maxSteps: 40, batch: 25, threshold: 0.15, nodeBudget: 20000 };
}

function solvePuzzle(puzzle, work) {
  const N = puzzle.width * puzzle.height;
  const grid = new Int8Array(N);
  const st = propagate(puzzle, grid);
  if (st === 'solved') return grid;
  const b = budgetsFor(puzzle);
  let bp = bpDecimate(puzzle, grid, {
    maxSteps: b.maxSteps,
    batch: b.batch,
    threshold: b.threshold,
    roundsFirst: 12,
    roundsWarm: 4,
  }, work);
  if (bp.status === 'solved') return grid;
  if (bp.status === 'failed' && work.bpSteps < work.bpStepCap) {
    // A failed decimation means one earlier batch held a wrong cell and
    // the grid is globally unsatisfiable, so no finisher can rescue it.
    // Restart from scratch with smaller, more cautious batches: the fresh
    // trajectory usually dodges the single wrong cell that poisoned the
    // first attempt. Bounded by the shared BP step cap.
    grid.fill(UNKNOWN);
    propagate(puzzle, grid);
    bp = bpDecimate(puzzle, grid, {
      maxSteps: b.maxSteps,
      batch: 8,
      threshold: 0.10,
      roundsFirst: 12,
      roundsWarm: 4,
    }, work);
    if (bp.status === 'solved') return grid;
  }
  // Finish the residual with depth-first search, guided by the last
  // beliefs when there are any. A decimation failure leaves the grid
  // restored to its pre-batch state, so search starts from a consistent
  // grid either way.
  let unknown = 0;
  for (const c of grid) if (c === UNKNOWN) unknown++;
  if (unknown > 0 && work.nodesUsed < work.nodeCap) {
    work.nodeBudget = b.nodeBudget;
    work.solveCap = METER.solves + 400000;
    const found = dfsFinish(puzzle, grid, bp.beliefs, work);
    if (found) return found;
  }
  return grid;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const work = { bpSteps: 0, bpStepCap: 400, nodesUsed: 0, nodeCap: 20000 };
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle, work);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
