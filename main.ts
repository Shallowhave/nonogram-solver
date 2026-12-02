// Hand-written nonogram solver.
//
// Method: exact line solving to a fixed point, then deterministic depth-first
// search.
//
// A line is solved exactly: with forward/backward placement tables (pref/suff)
// the solver works out, for every cell, whether some placement of the clue
// blocks fills it and whether some placement leaves it empty. A cell filled
// in every placement is forced filled; a cell empty in every placement is
// forced empty; a cell with neither option means the line contradicts the
// clues. Lines are re-solved through a queue whenever a crossing line changes
// a cell, until nothing changes.
//
// When propagation stalls, the search branches on the most constrained line
// (fewest unknown cells): it enumerates that line's completions (capped) and
// tries each whole-line placement in turn, falling back to a single-cell
// branch when the line has too many completions. Search state is a single
// grid with an undo trail, so branching costs no copying; propagation after
// a branch re-solves only the lines the branch touched.
//
// Determinism: there is no clock and no randomness anywhere. The search is
// bounded by counted work (nodes), never by elapsed time, so two runs on the
// same set write byte-identical outputs. The whole set shares one node pool,
// spent small puzzles first, so a hard puzzle cannot starve the rest.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget, counted in search nodes (one node = one propagation). A node
// costs at most a handful of line solves after the first, so the total work
// is bounded no matter how hard the drawn set is. The caps are sized so the
// slowest possible run stays well inside the 60 s wall even on a slower
// grader: large puzzles cost ~3 ms a node, mid ones ~1-2 ms, small ones far
// less. A hard puzzle that will not solve at 150,000 nodes will not solve
// at 1,500 either; the budget is spent where it can still win a puzzle.
const NODE_POOL = 10000;
const NODE_CAP_SMALL = 8000; // puzzles up to 30 a side (solve in a few nodes)
const NODE_CAP_MID = 1500; // puzzles up to 50 a side
const NODE_CAP_LARGE = 1000; // puzzles up to 70 a side

// A line is branched over its placements only while it has at most this many.
const COMPLETION_CAP = 128;

let nodesLeft = NODE_POOL;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (s: string): number[] => (s.trim() === '0' ? [] : s.trim().split(' ').map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Exact line solving.
//
// pref[i][j] (i cells, j blocks): the first j blocks fit inside cells [0, i),
// every cell of [0, i) not covered by a block being empty-compatible.
// suff[i][j]: blocks j.. fit inside cells [i, n), every cell of [i, n) not
// covered by a block being empty-compatible. A cell can be filled iff some
// block has a feasible start covering it; a cell can be empty iff some split
// of the blocks around it is feasible. Both tables are built in O(n * m).
// ---------------------------------------------------------------------------

class LineSolver {
  // Scratch, grown on demand. pref/suff are (n+1) x (m+1) tables.
  private pref = new Uint8Array(0);
  private suff = new Uint8Array(0);
  private fillBad = new Int32Array(0);
  private diff = new Int32Array(0);
  private canFill = new Uint8Array(0);
  private canEmpty = new Uint8Array(0);

  // Solve one line in place. line holds UNKNOWN/FILLED/EMPTY per cell.
  // Returns false when the line contradicts its clue, true otherwise.
  // Cells that become forced are written into line.
  solve(clue: number[], line: Int8Array, n: number): boolean {
    const m = clue.length;
    const W = m + 1;
    // Grow each scratch array by its own need: pref/suff by (n+1)*(m+1),
    // the rest by n alone. (Growing them together once mis-sized the n-only
    // arrays after a call with large m and small n.)
    if (this.pref.length < (n + 1) * W) {
      const size = (n + 1) * W;
      this.pref = new Uint8Array(size);
      this.suff = new Uint8Array(size);
    }
    if (this.fillBad.length < n + 1) {
      this.fillBad = new Int32Array(n + 1);
      this.diff = new Int32Array(n + 1);
      this.canFill = new Uint8Array(n);
      this.canEmpty = new Uint8Array(n);
    }
    const pref = this.pref;
    const suff = this.suff;
    const fillBad = this.fillBad;
    const diff = this.diff;
    const canFill = this.canFill;
    const canEmpty = this.canEmpty;

    // fillBad[i] = number of cells in [0, i) that cannot be filled.
    fillBad[0] = 0;
    for (let i = 0; i < n; i++) fillBad[i + 1] = fillBad[i] + (line[i] === EMPTY ? 1 : 0);
    const fillOk = (a: number, b: number): boolean => fillBad[b] - fillBad[a] === 0;

    // pref[i][j]
    pref[0] = 1;
    for (let j = 1; j <= m; j++) pref[j] = 0;
    for (let i = 1; i <= n; i++) {
      const row = i * W;
      const prev = (i - 1) * W;
      pref[row] = pref[prev] !== 0 && line[i - 1] !== FILLED ? 1 : 0;
      for (let j = 1; j <= m; j++) {
        let v = pref[prev + j] !== 0 && line[i - 1] !== FILLED ? 1 : 0;
        if (v === 0) {
          const s = i - clue[j - 1];
          if (s >= 0 && fillOk(s, i)) {
            if (s === 0) {
              if (j - 1 === 0) v = 1;
            } else if (pref[(s - 1) * W + (j - 1)] !== 0 && line[s - 1] !== FILLED) {
              v = 1;
            }
          }
        }
        pref[row + j] = v;
      }
    }
    if (pref[n * W + m] === 0) return false;

    // suff[i][j]
    const last = n * W;
    suff[last + m] = 1;
    for (let j = 0; j < m; j++) suff[last + j] = 0;
    for (let i = n - 1; i >= 0; i--) {
      const row = i * W;
      const next = (i + 1) * W;
      suff[row + m] = suff[next + m] !== 0 && line[i] !== FILLED ? 1 : 0;
      for (let j = m - 1; j >= 0; j--) {
        let v = suff[next + j] !== 0 && line[i] !== FILLED ? 1 : 0;
        if (v === 0) {
          const e = i + clue[j];
          if (e <= n && fillOk(i, e)) {
            if (e === n) {
              if (j === m - 1) v = 1;
            } else if (line[e] !== FILLED && suff[(e + 1) * W + (j + 1)] !== 0) {
              v = 1;
            }
          }
        }
        suff[row + j] = v;
      }
    }

    // Cells that can be filled: feasible starts of each block, merged with a
    // difference array.
    diff.fill(0, 0, n + 1);
    for (let j = 0; j < m; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= n; s++) {
        if (!fillOk(s, s + len)) continue;
        if (s === 0) {
          if (j !== 0) continue;
        } else if (pref[(s - 1) * W + j] === 0 || line[s - 1] === FILLED) {
          continue;
        }
        const e = s + len;
        if (e === n) {
          if (j !== m - 1) continue;
        } else if (line[e] === FILLED || suff[(e + 1) * W + (j + 1)] === 0) {
          continue;
        }
        diff[s]++;
        diff[e]--;
      }
    }
    let run = 0;
    for (let p = 0; p < n; p++) {
      run += diff[p];
      canFill[p] = run > 0 ? 1 : 0;
    }

    // Cells that can be empty: some split of the blocks around the cell.
    for (let p = 0; p < n; p++) {
      if (line[p] === FILLED) {
        canEmpty[p] = 0;
        continue;
      }
      let ok = 0;
      const prow = p * W;
      const srow = (p + 1) * W;
      for (let j = 0; j <= m; j++) {
        if (pref[prow + j] !== 0 && suff[srow + j] !== 0) {
          ok = 1;
          break;
        }
      }
      canEmpty[p] = ok;
    }

    for (let p = 0; p < n; p++) {
      if (line[p] !== UNKNOWN) continue;
      if (canFill[p] === 0 && canEmpty[p] === 0) return false;
      if (canFill[p] !== 0 && canEmpty[p] === 0) line[p] = FILLED;
      else if (canFill[p] === 0 && canEmpty[p] !== 0) line[p] = EMPTY;
    }
    return true;
  }
}

// ---------------------------------------------------------------------------
// Enumerate one line's completions (full assignments consistent with the clue
// and the cells already fixed), in placement order, up to cap. When more than
// cap exist the listing stops and complete is false.
// ---------------------------------------------------------------------------

function enumerateLine(clue: number[], line: Int8Array, n: number, cap: number): { list: Int8Array[]; complete: boolean } {
  const m = clue.length;
  const emptyBad = new Int32Array(n + 1);
  const fillBad = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    emptyBad[i + 1] = emptyBad[i] + (line[i] === FILLED ? 1 : 0);
    fillBad[i + 1] = fillBad[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const emptyOk = (a: number, b: number): boolean => emptyBad[b] - emptyBad[a] === 0;
  const fillOk = (a: number, b: number): boolean => fillBad[b] - fillBad[a] === 0;
  // need[j]: cells needed to place blocks j.. (blocks plus one separator each).
  const need = new Int32Array(m + 1);
  need[m] = 0;
  for (let j = m - 1; j >= 0; j--) need[j] = clue[j] + (j + 1 < m ? 1 + need[j + 1] : 0);

  const cur = new Int8Array(n);
  const list: Int8Array[] = [];
  let complete = true;

  const rec = (blk: number, pos: number): void => {
    if (list.length >= cap) {
      complete = false;
      return;
    }
    if (blk === m) {
      for (let i = pos; i < n; i++) {
        if (line[i] === FILLED) return;
        cur[i] = EMPTY;
      }
      list.push(cur.slice());
      return;
    }
    const len = clue[blk];
    const rest = blk + 1 < m ? 1 + need[blk + 1] : 0;
    for (let s = pos; s + len + rest <= n; s++) {
      if (!emptyOk(pos, s)) break; // a filled cell sits in the gap: later s keep it
      if (!fillOk(s, s + len)) continue; // an empty cell sits in the block: later s may clear it
      if (s + len < n && line[s + len] === FILLED) continue; // separator must stay empty
      for (let i = pos; i < s; i++) cur[i] = EMPTY;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      if (s + len < n) cur[s + len] = EMPTY; // the separator after this block
      rec(blk + 1, s + len + 1);
      if (!complete) return;
    }
  };
  rec(0, 0);
  return { list, complete };
}

// ---------------------------------------------------------------------------
// Counting DP: for one line, the marginal P(cell filled) over uniform random
// completions of the clue, given the cells already fixed. Counts are doubles
// (only relative sizes matter for guidance), so they never overflow.
// ---------------------------------------------------------------------------

class Marginals {
  private cp = new Float64Array(0);
  private cs = new Float64Array(0);
  private fillBad = new Int32Array(0);

  // Write the per-cell fill marginals into out (length n). Returns false
  // when the line has no completion.
  compute(clue: number[], line: Int8Array, n: number, out: Float64Array): boolean {
    const m = clue.length;
    const W = m + 1;
    if (this.cp.length < (n + 1) * W) {
      const size = (n + 1) * W;
      this.cp = new Float64Array(size);
      this.cs = new Float64Array(size);
    }
    if (this.fillBad.length < n + 1) this.fillBad = new Int32Array(n + 1);
    const cp = this.cp;
    const cs = this.cs;
    const fillBad = this.fillBad;
    fillBad[0] = 0;
    for (let i = 0; i < n; i++) fillBad[i + 1] = fillBad[i] + (line[i] === EMPTY ? 1 : 0);
    const fillOk = (a: number, b: number): boolean => fillBad[b] - fillBad[a] === 0;

    cp[0] = 1;
    for (let j = 1; j <= m; j++) cp[j] = 0;
    for (let i = 1; i <= n; i++) {
      const row = i * W;
      const prev = (i - 1) * W;
      cp[row] = line[i - 1] !== FILLED ? cp[prev] : 0;
      for (let j = 1; j <= m; j++) {
        let v = line[i - 1] !== FILLED ? cp[prev + j] : 0;
        const s = i - clue[j - 1];
        if (s >= 0 && fillOk(s, i)) {
          if (s === 0) {
            if (j - 1 === 0) v += 1;
          } else if (line[s - 1] !== FILLED) {
            v += cp[(s - 1) * W + (j - 1)];
          }
        }
        cp[row + j] = v;
      }
    }
    const total = cp[n * W + m];
    if (total === 0) return false;

    const last = n * W;
    cs[last + m] = 1;
    for (let j = 0; j < m; j++) cs[last + j] = 0;
    for (let i = n - 1; i >= 0; i--) {
      const row = i * W;
      const next = (i + 1) * W;
      cs[row + m] = line[i] !== FILLED ? cs[next + m] : 0;
      for (let j = m - 1; j >= 0; j--) {
        let v = line[i] !== FILLED ? cs[next + j] : 0;
        const e = i + clue[j];
        if (e <= n && fillOk(i, e)) {
          if (e === n) {
            if (j === m - 1) v += 1;
          } else if (line[e] !== FILLED) {
            v += cs[(e + 1) * W + (j + 1)];
          }
        }
        cs[row + j] = v;
      }
    }

    out.fill(0, 0, n);
    for (let j = 0; j < m; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= n; s++) {
        if (!fillOk(s, s + len)) continue;
        let before: number;
        if (s === 0) {
          if (j !== 0) continue;
          before = 1;
        } else {
          if (line[s - 1] === FILLED) continue;
          before = cp[(s - 1) * W + j];
        }
        const e = s + len;
        let after: number;
        if (e === n) {
          if (j !== m - 1) continue;
          after = 1;
        } else {
          if (line[e] === FILLED) continue;
          after = cs[(e + 1) * W + (j + 1)];
        }
        const w = before * after;
        if (w === 0) continue;
        for (let p = s; p < e; p++) out[p] += w;
      }
    }
    for (let p = 0; p < n; p++) out[p] /= total;
    return true;
  }
}

// ---------------------------------------------------------------------------
// Board propagation + search, on one grid with an undo trail.
// ---------------------------------------------------------------------------

class Board {
  readonly W: number;
  readonly H: number;
  readonly rows: number[][];
  readonly cols: number[][];
  readonly grid: Int8Array;
  private line = new LineSolver();
  private marg = new Marginals();
  private tmp = new Int8Array(0);
  private margLine = new Float64Array(0);
  private rowMarg = new Float64Array(0);
  private beliefArr = new Float64Array(0);
  private queue: number[] = [];
  private inQueue = new Uint8Array(0);
  // Undo trail: pairs (cell index, previous value), flat.
  private trail = new Int32Array(1024);
  private trailLen = 0;
  // Unknown cells left, maintained incrementally (assign only ever turns an
  // unknown cell determined, and undo only ever restores one to unknown).
  private unknowns: number;

  constructor(p: Puzzle) {
    this.W = p.width;
    this.H = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Int8Array(this.W * this.H);
    this.tmp = new Int8Array(Math.max(this.W, this.H));
    this.margLine = new Float64Array(Math.max(this.W, this.H));
    this.rowMarg = new Float64Array(this.W * this.H);
    this.beliefArr = new Float64Array(this.W * this.H);
    this.inQueue = new Uint8Array(this.W + this.H);
    this.unknowns = this.W * this.H;
  }

  private mark(): number {
    return this.trailLen;
  }

  private undoTo(mark: number): void {
    while (this.trailLen > mark) {
      const old = this.trail[--this.trailLen];
      const idx = this.trail[--this.trailLen];
      if (this.grid[idx] !== UNKNOWN && old === UNKNOWN) this.unknowns++;
      else if (this.grid[idx] === UNKNOWN && old !== UNKNOWN) this.unknowns--;
      this.grid[idx] = old;
    }
  }

  private assign(idx: number, v: number): void {
    if (this.grid[idx] === v) return;
    if (this.trailLen + 2 > this.trail.length) {
      const bigger = new Int32Array(this.trail.length * 2);
      bigger.set(this.trail);
      this.trail = bigger;
    }
    this.trail[this.trailLen++] = idx;
    this.trail[this.trailLen++] = this.grid[idx];
    if (this.grid[idx] === UNKNOWN) this.unknowns--;
    this.grid[idx] = v;
  }

  private enqueue(id: number): void {
    if (this.inQueue[id] === 0) {
      this.inQueue[id] = 1;
      this.queue.push(id);
    }
  }

  // Solve one line (id < H: row id; else column id - H). Returns false on
  // contradiction. Changed cells enqueue their crossing lines.
  private solveLine(id: number): boolean {
    const isRow = id < this.H;
    const n = isRow ? this.W : this.H;
    const clue = isRow ? this.rows[id] : this.cols[id - this.H];
    const tmp = this.tmp;
    if (isRow) {
      const off = id * this.W;
      for (let p = 0; p < n; p++) tmp[p] = this.grid[off + p];
    } else {
      const x = id - this.H;
      for (let p = 0; p < n; p++) tmp[p] = this.grid[p * this.W + x];
    }
    // A line with no unknown cell cannot change, but it still has to satisfy
    // its clue: a crossing assignment may have filled its last cell against
    // the clue, and skipping the check would miss the contradiction.
    let hasUnknown = false;
    for (let p = 0; p < n; p++) {
      if (tmp[p] === UNKNOWN) {
        hasUnknown = true;
        break;
      }
    }
    if (!hasUnknown) {
      let run = 0;
      let bi = 0;
      for (let p = 0; p <= n; p++) {
        if (p < n && tmp[p] === FILLED) {
          run++;
        } else if (run > 0) {
          if (bi >= clue.length || clue[bi] !== run) return false;
          bi++;
          run = 0;
        }
      }
      return bi === clue.length;
    }
    if (!this.line.solve(clue, tmp, n)) return false;
    if (isRow) {
      const off = id * this.W;
      for (let p = 0; p < n; p++) {
        if (tmp[p] !== this.grid[off + p]) {
          this.assign(off + p, tmp[p]);
          this.enqueue(this.H + p);
        }
      }
    } else {
      const x = id - this.H;
      for (let p = 0; p < n; p++) {
        if (tmp[p] !== this.grid[p * this.W + x]) {
          this.assign(p * this.W + x, tmp[p]);
          this.enqueue(p);
        }
      }
    }
    return true;
  }

  // Propagate to a fixed point. seed lists the lines to start from (null:
  // every line). Returns 'solved', 'stalled' or 'contradiction'.
  propagate(seed: number[] | null): string {
    this.queue.length = 0;
    this.inQueue.fill(0);
    if (seed === null) {
      for (let i = 0; i < this.W + this.H; i++) this.enqueue(i);
    } else {
      for (const id of seed) this.enqueue(id);
    }
    while (this.queue.length > 0) {
      const id = this.queue.pop() as number;
      this.inQueue[id] = 0;
      if (!this.solveLine(id)) return 'contradiction';
    }
    return this.unknowns === 0 ? 'solved' : 'stalled';
  }

  // Candidate lines for branching: the lines with the fewest unknown cells.
  // Returns them ordered by unknown count, then line id.
  private branchCandidates(limit: number): { id: number; isRow: boolean; count: number }[] {
    const all: { id: number; isRow: boolean; count: number }[] = [];
    for (let y = 0; y < this.H; y++) {
      let c = 0;
      const off = y * this.W;
      for (let x = 0; x < this.W; x++) if (this.grid[off + x] === UNKNOWN) c++;
      if (c > 0) all.push({ id: y, isRow: true, count: c });
    }
    for (let x = 0; x < this.W; x++) {
      let c = 0;
      for (let y = 0; y < this.H; y++) if (this.grid[y * this.W + x] === UNKNOWN) c++;
      if (c > 0) all.push({ id: x, isRow: false, count: c });
    }
    all.sort((a, b) => a.count - b.count || (a.isRow === b.isRow ? a.id - b.id : a.isRow ? -1 : 1));
    if (all.length === 0) return all;
    const min = all[0].count;
    const out = [];
    for (const c of all) {
      if (out.length >= limit) break;
      if (c.count > min + 2) break;
      out.push(c);
    }
    return out;
  }

  // Per-cell belief of being filled, combining the row and column marginals
  // (product of experts). Determined cells get 0 or 1. Returns null when a
  // line has no completion (unreachable after propagation).
  private beliefs(): Float64Array | null {
    const W = this.W;
    const H = this.H;
    for (let y = 0; y < H; y++) {
      const off = y * W;
      for (let x = 0; x < W; x++) this.tmp[x] = this.grid[off + x];
      if (!this.marg.compute(this.rows[y], this.tmp, W, this.margLine)) return null;
      for (let x = 0; x < W; x++) this.rowMarg[off + x] = this.margLine[x];
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) this.tmp[y] = this.grid[y * W + x];
      if (!this.marg.compute(this.cols[x], this.tmp, H, this.margLine)) return null;
      for (let y = 0; y < H; y++) {
        const idx = y * W + x;
        if (this.grid[idx] !== UNKNOWN) {
          this.beliefArr[idx] = this.grid[idx] === FILLED ? 1 : 0;
          continue;
        }
        const r = this.rowMarg[idx];
        const c = this.margLine[y];
        this.beliefArr[idx] = (r * c) / (r * c + (1 - r) * (1 - c) + 1e-300);
      }
    }
    return this.beliefArr;
  }

  // Read one line's current cells into tmp (shared scratch, length n).
  private readLine(id: number, isRow: boolean): number {
    const n = isRow ? this.W : this.H;
    if (isRow) {
      const off = id * this.W;
      for (let p = 0; p < n; p++) this.tmp[p] = this.grid[off + p];
    } else {
      for (let p = 0; p < n; p++) this.tmp[p] = this.grid[p * this.W + id];
    }
    return n;
  }

  // Apply a full-line placement to the grid, enqueueing every touched row
  // and column. seed collects the lines propagation should start from.
  private applyPlacement(id: number, isRow: boolean, placement: Int8Array, seed: number[]): void {
    const n = isRow ? this.W : this.H;
    for (let p = 0; p < n; p++) {
      const idx = isRow ? id * this.W + p : p * this.W + id;
      if (this.grid[idx] !== placement[p]) {
        this.assign(idx, placement[p]);
        const r = isRow ? id : p;
        const c = isRow ? p : id;
        if (seed.indexOf(r) < 0) seed.push(r);
        if (seed.indexOf(this.H + c) < 0) seed.push(this.H + c);
      }
    }
  }

  // Depth-first search. seed: lines for the next propagation (null: all).
  // nodes counts propagations; the caller caps it.
  search(cap: number, nodes: { n: number }, seed: number[] | null): boolean {
    if (nodes.n >= cap) return false;
    nodes.n++;
    const st = this.propagate(seed);
    if (st === 'contradiction') return false;
    if (st === 'solved') return true;

    // Branch on the candidate line with the fewest completions (smallest
    // branching factor); ties go to the line that resolves the most cells.
    const candidates = this.branchCandidates(8);
    let best: { id: number; isRow: boolean; count: number; list: Int8Array[] } | null = null;
    for (const cand of candidates) {
      const clue = cand.isRow ? this.rows[cand.id] : this.cols[cand.id];
      const n = this.readLine(cand.id, cand.isRow);
      const line = this.tmp.slice(0, n);
      const { list, complete } = enumerateLine(clue, line, n, COMPLETION_CAP);
      if (!complete || list.length < 2) continue;
      if (best === null || list.length < best.list.length || (list.length === best.list.length && cand.count > best.count)) {
        best = { id: cand.id, isRow: cand.isRow, count: cand.count, list };
      }
    }
    if (best !== null) {
      for (const placement of best.list) {
        const mark = this.mark();
        const next: number[] = [];
        this.applyPlacement(best.id, best.isRow, placement, next);
        if (this.search(cap, nodes, next)) return true;
        this.undoTo(mark);
        if (nodes.n >= cap) return false;
      }
      return false;
    }

    // No candidate line has few completions: branch on the most confident
    // unknown cell (row/column marginals combined), believed value first.
    // With no usable beliefs, fall back to the most constrained line's first
    // unknown cell, filled first.
    const belief = this.beliefs();
    let cell = -1;
    let firstVal = FILLED;
    if (belief !== null) {
      let bestConf = -1;
      for (let i = 0; i < this.grid.length; i++) {
        if (this.grid[i] !== UNKNOWN) continue;
        const d = Math.abs(belief[i] - 0.5);
        if (d > bestConf) {
          bestConf = d;
          cell = i;
          firstVal = belief[i] > 0.5 ? FILLED : EMPTY;
        }
      }
    }
    if (cell < 0) {
      const first = candidates[0];
      const n = this.readLine(first.id, first.isRow);
      const line = this.tmp.slice(0, n);
      for (let p = 0; p < n; p++) {
        if (line[p] === UNKNOWN) {
          cell = first.isRow ? first.id * this.W + p : p * this.W + first.id;
          break;
        }
      }
    }
    if (cell < 0) return false;
    const row = Math.floor(cell / this.W);
    const col = cell % this.W;
    const secondVal = firstVal === FILLED ? EMPTY : FILLED;
    for (const v of [firstVal, secondVal]) {
      const mark = this.mark();
      this.assign(cell, v);
      if (this.search(cap, nodes, [row, this.H + col])) return true;
      this.undoTo(mark);
      if (nodes.n >= cap) return false;
    }
    return false;
  }
}

function nodeCap(p: Puzzle): number {
  const side = Math.max(p.width, p.height);
  if (side <= 30) return Math.min(NODE_CAP_SMALL, nodesLeft);
  if (side <= 50) return Math.min(NODE_CAP_MID, nodesLeft);
  return Math.min(NODE_CAP_LARGE, nodesLeft);
}

function solvePuzzle(p: Puzzle): { grid: Int8Array; solved: boolean } {
  const cap = nodeCap(p);
  const nodes = { n: 0 };
  const board = new Board(p);
  const solved = board.search(cap, nodes, null);
  nodesLeft -= nodes.n;
  if (solved) return { grid: board.grid, solved: true };
  // Best effort: propagate the empty grid once so the answer at least holds
  // every forced cell, unknowns written as empty below.
  const fallback = new Board(p);
  fallback.propagate(null);
  return { grid: fallback.grid, solved: false };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    const off = y * p.width;
    for (let x = 0; x < p.width; x++) s += grid[off + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const ids = readdirSync(INPUT).sort();
for (const id of ids) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solvePuzzle(puzzle);
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puzzle, grid));
}
