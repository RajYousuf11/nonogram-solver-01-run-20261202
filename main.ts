// Nonogram solver: exact line solving by dynamic programming, constraint
// propagation to a fixed point, probing (trial propagation: set one cell,
// propagate, and keep the value the other choice contradicts), and
// backtracking search on single cells when probing stalls. Deterministic
// throughout: fixed iteration orders, no clock reads, no randomness, so two
// runs on the same set agree byte for byte. Every puzzle of a set is
// answered, even if search gives up on one: the fallback grid is still
// written in the required format.
//
// A cell is UNKNOWN (0), FILLED (1) or EMPTY (2). A line (one row or one
// column) is solved exactly: with its clue blocks, prefix/suffix dynamic
// programs over the cells decide, for every cell, whether some placement
// consistent with the cells already known fills it and whether some such
// placement leaves it empty. A cell forced one way is deduced; a line with
// no consistent placement is a contradiction.
//
// Why probing: the generator keeps only puzzles line solving alone cannot
// finish, and on the larger tiers line solving leaves most cells unknown
// (the clues are many small blocks with slack, so each line alone has
// thousands to billions of placements). Branching on line placements is
// hopeless there, so the search probes single cells and branches on them,
// letting propagation do the work. This is the pbnsolve shape: line
// solving, probing, backtracking.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Placement counts are capped here: only the ordering matters for picking
// the most constrained line, and counts past the cap are all "very many".
const PLACEMENT_CAP = 64;
// Deterministic work budgets (never wall time, so the run is reproducible).
// Search nodes (branch points) and probe trials (single-cell trials) are
// counted separately, with a per-puzzle cap so one hard puzzle cannot eat
// the whole run's budget, and a global cap bounding the whole set. When a
// puzzle's cap is hit its search stops and the fallback grid is written;
// when the global cap is hit later puzzles still get plain propagation.
const NODE_BUDGET = 3000;
const PROBE_BUDGET = 120000;
const PER_PUZZLE_NODE_CAP = 300;
const PER_PUZZLE_PROBE_CAP = 12000;

// ---------------------------------------------------------------------------
// Line solving
//
// All scratch arrays are module-level and reused, which keeps the hot loop
// allocation-free. A line solve is always finished before any other begins,
// so reuse is safe. Sizes cover the largest lines the generator draws
// (70 cells, at most 35 blocks).
// ---------------------------------------------------------------------------

const MAX_N = 80;
const MAX_M = 40;
const STRIDE = MAX_M + 1;

// pref[i * STRIDE + j]: the first j blocks fit in cells [0, i).
const pref = new Uint8Array((MAX_N + 1) * STRIDE);
// suff[i * STRIDE + j]: blocks j..m-1 fit in cells [i, n).
const suff = new Uint8Array((MAX_N + 1) * STRIDE);
// cnt[i * STRIDE + j]: placements of the first j blocks in [0, i), capped.
const cnt = new Int32Array((MAX_N + 1) * STRIDE);
// Prefix sums of known cells, for O(1) compatibility checks.
const filledBefore = new Int32Array(MAX_N + 1);
const emptyBefore = new Int32Array(MAX_N + 1);
// Cells of the line that this solve newly decided, as indices.
const changedCells = new Int32Array(MAX_N);
// Difference array for the cells some feasible block placement covers.
const coverDiff = new Int32Array(MAX_N + 1);
const canFillCell = new Uint8Array(MAX_N);
const canEmptyCell = new Uint8Array(MAX_N);

function at(table: Uint8Array | Int32Array, i: number, j: number): number {
  return table[i * STRIDE + j]!;
}

function setAt(table: Uint8Array | Int32Array, i: number, j: number, v: number): void {
  table[i * STRIDE + j] = v;
}

/**
 * Solve one line in place. `known` holds the line's cells (UNKNOWN/FILLED/
 * EMPTY) and is updated with every forced cell. Returns the number of cells
 * newly decided, or -1 when no placement of the clue is consistent with the
 * known cells. `placementsOut` (a one-element array) receives the number of
 * consistent placements, capped at PLACEMENT_CAP + 1.
 */
function solveLine(
  n: number,
  blocks: number[],
  known: Int8Array,
  placementsOut: Int32Array,
): number {
  const m = blocks.length;

  // Prefix sums: filledBefore[i] counts known-filled cells in [0, i), and
  // emptyBefore[i] counts known-empty cells in [0, i).
  filledBefore[0] = 0;
  emptyBefore[0] = 0;
  for (let i = 0; i < n; i++) {
    filledBefore[i + 1] = filledBefore[i] + (known[i] === FILLED ? 1 : 0);
    emptyBefore[i + 1] = emptyBefore[i] + (known[i] === EMPTY ? 1 : 0);
  }

  // Prefix feasibility: first j blocks fit in cells [0, i).
  setAt(pref, 0, 0, 1);
  for (let j = 1; j <= m; j++) setAt(pref, 0, j, 0);
  for (let i = 1; i <= n; i++) {
    setAt(pref, i, 0, known[i - 1] !== FILLED ? at(pref, i - 1, 0) : 0);
    for (let j = 1; j <= m; j++) {
      let ok = 0;
      // Cell i-1 empty: the first j blocks fit in [0, i-1).
      if (known[i - 1] !== FILLED && at(pref, i - 1, j)) ok = 1;
      // Block j-1 ends exactly at i-1.
      if (!ok) {
        const len = blocks[j - 1]!;
        const s = i - len;
        if (
          s >= 0 &&
          emptyBefore[i]! - emptyBefore[s]! === 0 &&
          (s === 0 || known[s - 1] !== FILLED)
        ) {
          if (s === 0 ? j - 1 === 0 : at(pref, s - 1, j - 1)) ok = 1;
        }
      }
      setAt(pref, i, j, ok);
    }
  }

  // Suffix feasibility: blocks j..m-1 fit in cells [i, n).
  setAt(suff, n, m, 1);
  for (let j = 0; j < m; j++) setAt(suff, n, j, 0);
  for (let i = n - 1; i >= 0; i--) {
    setAt(suff, i, m, known[i] !== FILLED ? at(suff, i + 1, m) : 0);
    for (let j = m - 1; j >= 0; j--) {
      let ok = 0;
      // Cell i empty: blocks j.. fit in [i+1, n).
      if (known[i] !== FILLED && at(suff, i + 1, j)) ok = 1;
      // Block j starts exactly at i.
      if (!ok) {
        const len = blocks[j]!;
        const e = i + len;
        if (
          e <= n &&
          emptyBefore[e]! - emptyBefore[i]! === 0 &&
          (e === n || known[e] !== FILLED)
        ) {
          if (e === n ? j + 1 === m : at(suff, e + 1, j + 1)) ok = 1;
        }
      }
      setAt(suff, i, j, ok);
    }
  }

  if (!at(pref, n, m)) {
    placementsOut[0] = 0;
    return -1;
  }

  // Placement count, capped so the search heuristic stays cheap.
  const cap = PLACEMENT_CAP + 1;
  setAt(cnt, 0, 0, 1);
  for (let j = 1; j <= m; j++) setAt(cnt, 0, j, 0);
  for (let i = 1; i <= n; i++) {
    setAt(cnt, i, 0, known[i - 1] !== FILLED ? at(cnt, i - 1, 0) : 0);
    for (let j = 1; j <= m; j++) {
      let total = known[i - 1] !== FILLED ? at(cnt, i - 1, j) : 0;
      const len = blocks[j - 1]!;
      const s = i - len;
      if (
        s >= 0 &&
        emptyBefore[i]! - emptyBefore[s]! === 0 &&
        (s === 0 || known[s - 1] !== FILLED)
      ) {
        total += s === 0 ? (j - 1 === 0 ? 1 : 0) : at(cnt, s - 1, j - 1);
      }
      setAt(cnt, i, j, total > cap ? cap : total);
    }
  }
  placementsOut[0] = at(cnt, n, m);

  // Which cells can be filled: a cell is fillable when some feasible start
  // of some block covers it. Feasible starts are enumerated once, in
  // O(blocks * cells), and accumulated through a difference array.
  for (let i = 0; i <= n; i++) coverDiff[i] = 0;
  for (let j = 0; j < m; j++) {
    const len = blocks[j]!;
    for (let s = 0; s + len <= n; s++) {
      if (emptyBefore[s + len]! - emptyBefore[s]! !== 0) continue;
      const leftOk = s === 0 ? j === 0 : known[s - 1] !== FILLED && at(pref, s - 1, j);
      if (!leftOk) continue;
      const e = s + len;
      const rightOk = e === n ? j + 1 === m : known[e] !== FILLED && at(suff, e + 1, j + 1);
      if (!rightOk) continue;
      coverDiff[s]!++;
      coverDiff[e]!--;
    }
  }
  let running = 0;
  for (let c = 0; c < n; c++) {
    running += coverDiff[c]!;
    canFillCell[c] = running > 0 ? 1 : 0;
  }
  // Which cells can be empty: some split of the blocks around the cell.
  for (let c = 0; c < n; c++) {
    let possible = 0;
    if (known[c] !== FILLED) {
      for (let j = 0; j <= m; j++) {
        if (at(pref, c, j) && at(suff, c + 1, j)) {
          possible = 1;
          break;
        }
      }
    }
    canEmptyCell[c] = possible;
  }

  // Consistency of known cells, then deductions for unknown ones.
  let changed = 0;
  for (let c = 0; c < n; c++) {
    const knownCell = known[c]!;
    if (knownCell === FILLED) {
      if (!canFillCell[c]) return -1;
    } else if (knownCell === EMPTY) {
      if (!canEmptyCell[c]) return -1;
    } else {
      if (!canFillCell[c] && !canEmptyCell[c]) return -1;
      if (!canFillCell[c]) {
        known[c] = EMPTY;
        changedCells[changed++] = c;
      } else if (!canEmptyCell[c]) {
        known[c] = FILLED;
        changedCells[changed++] = c;
      }
    }
  }
  return changed;
}

/** Count the consistent placements of one line (capped), without deducing. */
function countPlacements(n: number, blocks: number[], known: Int8Array): number {
  const out = new Int32Array(1);
  const snapshot = known.slice();
  const result = solveLine(n, blocks, known, out);
  // Restore: solveLine may have deduced cells; the count must not disturb
  // the caller's grid.
  known.set(snapshot);
  return result < 0 ? 0 : out[0]!;
}

// ---------------------------------------------------------------------------
// Whole-puzzle propagation and probing
// ---------------------------------------------------------------------------

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

const lineScratch = new Int8Array(MAX_N);
const placeOut = new Int32Array(1);

// Reused propagation queue: stacks of row/column indices plus a generation
// stamp per line, so starting a propagation never allocates or clears.
const rowStack: number[] = [];
const colStack: number[] = [];
const rowMark = new Int32Array(MAX_N);
const colMark = new Int32Array(MAX_N);
let markGen = 0;
// Lines that gained a deduction during the last propagation, for the
// prober's dirty tracking.
const touchedRows: number[] = [];
const touchedCols: number[] = [];
const touchedRowMark = new Int32Array(MAX_N);
const touchedColMark = new Int32Array(MAX_N);
let touchedGen = 0;

type PropStatus = 'solved' | 'stuck' | 'contradiction';

/**
 * Propagate line solving to a fixed point, starting from the given seed
 * lines only (every other line is already at a fixed point). Mutates `grid`
 * in place. On return, touchedRows/touchedCols (with touchedGen) list the
 * lines that gained a deduction.
 */
function propagateFrom(
  puzzle: Puzzle,
  grid: Int8Array,
  seedRows: number[],
  seedCols: number[],
): PropStatus {
  const { width, height, rows, cols } = puzzle;
  markGen++;
  touchedGen++;
  rowStack.length = 0;
  colStack.length = 0;
  touchedRows.length = 0;
  touchedCols.length = 0;
  for (const r of seedRows) {
    if (rowMark[r] !== markGen) {
      rowMark[r] = markGen;
      rowStack.push(r);
    }
  }
  for (const c of seedCols) {
    if (colMark[c] !== markGen) {
      colMark[c] = markGen;
      colStack.push(c);
    }
  }

  while (rowStack.length > 0 || colStack.length > 0) {
    while (rowStack.length > 0) {
      const r = rowStack.pop()!;
      const line = grid.subarray(r * width, (r + 1) * width);
      const changed = solveLine(width, rows[r]!, line, placeOut);
      if (changed < 0) return 'contradiction';
      if (changed > 0 && touchedRowMark[r] !== touchedGen) {
        touchedRowMark[r] = touchedGen;
        touchedRows.push(r);
      }
      for (let k = 0; k < changed; k++) {
        const c = changedCells[k]!;
        if (colMark[c] !== markGen) {
          colMark[c] = markGen;
          colStack.push(c);
        }
      }
    }
    while (colStack.length > 0) {
      const c = colStack.pop()!;
      for (let r = 0; r < height; r++) lineScratch[r] = grid[r * width + c]!;
      const changed = solveLine(height, cols[c]!, lineScratch, placeOut);
      if (changed < 0) return 'contradiction';
      if (changed > 0 && touchedColMark[c] !== touchedGen) {
        touchedColMark[c] = touchedGen;
        touchedCols.push(c);
      }
      for (let k = 0; k < changed; k++) {
        const r = changedCells[k]!;
        grid[r * width + c] = lineScratch[r]!;
        if (rowMark[r] !== markGen) {
          rowMark[r] = markGen;
          rowStack.push(r);
        }
      }
    }
  }

  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return 'stuck';
  }
  return 'solved';
}

interface SearchState {
  nodes: number;
  probes: number;
  aborted: boolean;
  puzzleNodes: number;
  puzzleProbes: number;
  puzzleAborted: boolean;
}

/**
 * Probe every unknown cell that needs it: set the cell to one value,
 * propagate, and if that contradicts, the cell must hold the other value.
 * `dirty` marks cells whose probe may have changed (1 = probe again). The
 * grid must already be at a propagation fixed point except for the seed
 * lines, which are propagated first. Mutates `grid` and `dirty` in place.
 * A probe that solves the puzzle adopts the trial grid at once.
 */
function probe(
  puzzle: Puzzle,
  grid: Int8Array,
  dirty: Uint8Array,
  state: SearchState,
  seedRows: number[],
  seedCols: number[],
): PropStatus {
  const { width, height } = puzzle;
  const allRows: number[] = [];
  for (let r = 0; r < height; r++) allRows.push(r);
  const allCols: number[] = [];
  for (let c = 0; c < width; c++) allCols.push(c);
  let status = propagateFrom(puzzle, grid, seedRows, seedCols);
  if (status !== 'stuck') return status;

  for (;;) {
    let progress = false;
    for (let idx = 0; idx < grid.length; idx++) {
      if (grid[idx] !== UNKNOWN || !dirty[idx]) continue;
      dirty[idx] = 0;
      const r = Math.floor(idx / width);
      const c = idx % width;
      for (const value of [FILLED, EMPTY]) {
        if (state.probes >= PROBE_BUDGET) {
          state.aborted = true;
          return 'stuck';
        }
        if (state.puzzleProbes >= PER_PUZZLE_PROBE_CAP) {
          state.puzzleAborted = true;
          return 'stuck';
        }
        state.probes++;
        state.puzzleProbes++;
        const trial = grid.slice();
        trial[idx] = value;
        const trialStatus = propagateFrom(puzzle, trial, [r], [c]);
        if (trialStatus === 'contradiction') {
          const other = value === FILLED ? EMPTY : FILLED;
          grid[idx] = other;
          const applied = propagateFrom(puzzle, grid, [r], [c]);
          if (applied === 'contradiction') return 'contradiction';
          if (applied === 'solved') return 'solved';
          // Cells in lines the cascade touched may probe differently now.
          for (const tr of touchedRows) {
            for (let cc = 0; cc < width; cc++) dirty[tr * width + cc] = 1;
          }
          for (const tc of touchedCols) {
            for (let rr = 0; rr < height; rr++) dirty[rr * width + tc] = 1;
          }
          progress = true;
          break;
        }
        if (trialStatus === 'solved') {
          grid.set(trial);
          return 'solved';
        }
      }
      if (state.aborted || state.puzzleAborted) return 'stuck';
    }
    if (!progress) {
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN) return 'stuck';
      }
      return 'solved';
    }
  }
}

function search(
  puzzle: Puzzle,
  grid: Int8Array,
  dirty: Uint8Array,
  state: SearchState,
  seedRows: number[],
  seedCols: number[],
): boolean {
  state.nodes++;
  state.puzzleNodes++;
  if (
    state.nodes > NODE_BUDGET ||
    state.puzzleNodes > PER_PUZZLE_NODE_CAP ||
    state.aborted ||
    state.puzzleAborted
  ) {
    if (state.nodes > NODE_BUDGET) state.aborted = true;
    else state.puzzleAborted = true;
    return false;
  }
  const status = probe(puzzle, grid, dirty, state, seedRows, seedCols);
  if (status === 'solved') return true;
  if (status === 'contradiction' || state.aborted || state.puzzleAborted) return false;

  const { width, height, rows, cols } = puzzle;

  // Branch on the first unknown cell of the most constrained line: the
  // line with the fewest consistent placements. Rows are scanned before
  // columns and a strict improvement keeps the first, so the choice is
  // deterministic.
  let bestIsRow = true;
  let bestIndex = -1;
  let bestCount = PLACEMENT_CAP + 1;
  for (let r = 0; r < height; r++) {
    const line = grid.subarray(r * width, (r + 1) * width);
    let hasUnknown = false;
    for (let c = 0; c < width; c++) {
      if (line[c] === UNKNOWN) {
        hasUnknown = true;
        break;
      }
    }
    if (!hasUnknown) continue;
    const count = countPlacements(width, rows[r]!, line);
    if (count > 1 && count < bestCount) {
      bestCount = count;
      bestIsRow = true;
      bestIndex = r;
      if (count === 2) break;
    }
  }
  if (bestCount > 2) {
    for (let c = 0; c < width; c++) {
      for (let r = 0; r < height; r++) lineScratch[r] = grid[r * width + c]!;
      let hasUnknown = false;
      for (let r = 0; r < height; r++) {
        if (lineScratch[r] === UNKNOWN) {
          hasUnknown = true;
          break;
        }
      }
      if (!hasUnknown) continue;
      const count = countPlacements(height, cols[c]!, lineScratch);
      if (count > 1 && count < bestCount) {
        bestCount = count;
        bestIsRow = false;
        bestIndex = c;
        if (count === 2) break;
      }
    }
  }

  let cell = -1;
  if (bestIndex >= 0) {
    if (bestIsRow) {
      const r = bestIndex;
      for (let c = 0; c < width; c++) {
        if (grid[r * width + c] === UNKNOWN) {
          cell = r * width + c;
          break;
        }
      }
    } else {
      const c = bestIndex;
      for (let r = 0; r < height; r++) {
        if (grid[r * width + c] === UNKNOWN) {
          cell = r * width + c;
          break;
        }
      }
    }
  }
  if (cell < 0) {
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) {
        cell = i;
        break;
      }
    }
  }
  if (cell < 0) return true;

  const r = Math.floor(cell / width);
  const c = cell % width;
  for (const value of [FILLED, EMPTY]) {
    const next = grid.slice();
    const nextDirty = dirty.slice();
    next[cell] = value;
    // The branch changes this cell's row and column: re-probe their cells.
    for (let cc = 0; cc < width; cc++) nextDirty[r * width + cc] = 1;
    for (let rr = 0; rr < height; rr++) nextDirty[rr * width + c] = 1;
    if (search(puzzle, next, nextDirty, state, [r], [c])) {
      grid.set(next);
      return true;
    }
    if (state.aborted || state.puzzleAborted) return false;
  }
  return false;
}

function solvePuzzle(
  puzzle: Puzzle,
  state: SearchState,
): { grid: Int8Array; solved: boolean; nodes: number; probes: number } {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const dirty = new Uint8Array(puzzle.width * puzzle.height).fill(1);
  const allRows: number[] = [];
  for (let r = 0; r < puzzle.height; r++) allRows.push(r);
  const allCols: number[] = [];
  for (let c = 0; c < puzzle.width; c++) allCols.push(c);
  const beforeNodes = state.nodes;
  const beforeProbes = state.probes;
  state.puzzleNodes = 0;
  state.puzzleProbes = 0;
  state.puzzleAborted = false;
  // The global budget may already be spent: still propagate, so the puzzle
  // gets line solving's deductions instead of an empty grid.
  const solved = state.aborted
    ? propagateFrom(puzzle, grid, allRows, allCols) === 'solved'
    : search(puzzle, grid, dirty, state, allRows, allCols);
  return { grid, solved, nodes: state.nodes - beforeNodes, probes: state.probes - beforeProbes };
}

// ---------------------------------------------------------------------------
// Input / output
// ---------------------------------------------------------------------------

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').filter((line) => line.length > 0);
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (line: string): number[] => {
    const trimmed = line.trim();
    if (trimmed === '0') return [];
    return trimmed.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let r = 0; r < height!; r++) rows.push(clue(lines[1 + r]!));
  const cols: number[][] = [];
  for (let c = 0; c < width!; c++) cols.push(clue(lines[1 + height! + c]!));
  return { width: width!, height: height!, rows, cols };
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  const state: SearchState = {
    nodes: 0,
    probes: 0,
    aborted: false,
    puzzleNodes: 0,
    puzzleProbes: 0,
    puzzleAborted: false,
  };
  for (const id of ids) {
    const puzzle = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    const { grid } = solvePuzzle(puzzle, state);
    const outLines: string[] = [];
    for (let r = 0; r < puzzle.height; r++) {
      let line = '';
      for (let c = 0; c < puzzle.width; c++) {
        line += grid[r * puzzle.width + c] === FILLED ? '#' : '.';
      }
      outLines.push(line);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), outLines.join('\n') + '\n');
  }
}

main();
