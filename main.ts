// SPDX-License-Identifier: MIT
// Clean-room Sliding-Window (0..4 post-move) 6-frame symmetry-reduced Kociemba two-phase solver
// with full 8-corner (CP x Twist) + orthogonal 3-axis (UD/RL/FB) admissibility pruning.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// 1. Cube Model & Notation (U, R, F, D, L, B; half-turn metric)
// ---------------------------------------------------------------------------
const MOVE_NAMES = [
  'U', 'U2', "U'", 'R', 'R2', "R'", 'F', 'F2', "F'",
  'D', 'D2', "D'", 'L', 'L2', "L'", 'B', 'B2', "B'",
];

const CORNER_FACELET: readonly (readonly number[])[] = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET: readonly (readonly number[])[] = [
  [5, 10], [7, 19], [3, 37], [1, 46],
  [32, 16], [28, 25], [30, 43], [34, 52],
  [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

interface Cubie {
  cp: Uint8Array;
  co: Uint8Array;
  ep: Uint8Array;
  eo: Uint8Array;
}

const BASIC_MOVES: readonly { cp: number[]; co: number[]; ep: number[]; eo: number[] }[] = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];

const S_URF3 = { cp: [0, 4, 5, 1, 3, 7, 6, 2], co: [1, 2, 1, 2, 2, 1, 2, 1], ep: [1, 8, 5, 9, 3, 11, 7, 10, 0, 4, 6, 2], eo: [1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1] };
const S_F2   = { cp: [5, 4, 7, 6, 1, 0, 3, 2], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [6, 5, 4, 7, 2, 1, 0, 3, 9, 8, 11, 10], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
const S_U4   = { cp: [3, 0, 1, 2, 7, 4, 5, 6], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10], eo: [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1] };
const M_CP   = [1, 0, 3, 2, 5, 4, 7, 6];
const M_EP   = [2, 1, 0, 3, 6, 5, 4, 7, 9, 8, 11, 10];

const P2_TO_P1 = new Uint8Array([0, 1, 2, 4, 7, 9, 10, 11, 13, 16]);
const NON_G1_MOVES = new Uint8Array([3, 5, 6, 8, 12, 14, 15, 17]);
const P1_TO_P2 = new Int8Array(18).fill(-1);
for (let i = 0; i < 10; i++) P1_TO_P2[P2_TO_P1[i]] = i;
const P2_FACE = new Uint8Array(10);
for (let i = 0; i < 10; i++) P2_FACE[i] = (P2_TO_P1[i] / 3) | 0;
const IS_G1_MOVE = new Uint8Array(18);
for (let i = 0; i < 10; i++) IS_G1_MOVE[P2_TO_P1[i]] = 1;
const INV_MOVE = new Uint8Array(18);
for (let f = 0; f < 6; f++) {
  INV_MOVE[f * 3 + 0] = f * 3 + 2;
  INV_MOVE[f * 3 + 1] = f * 3 + 1;
  INV_MOVE[f * 3 + 2] = f * 3 + 0;
}

function makeCubie(o?: { cp: ArrayLike<number>; co: ArrayLike<number>; ep: ArrayLike<number>; eo: ArrayLike<number> }): Cubie {
  if (!o) {
    return {
      cp: new Uint8Array([0, 1, 2, 3, 4, 5, 6, 7]),
      co: new Uint8Array(8),
      ep: new Uint8Array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
      eo: new Uint8Array(12),
    };
  }
  return {
    cp: Uint8Array.from(o.cp),
    co: Uint8Array.from(o.co),
    ep: Uint8Array.from(o.ep),
    eo: Uint8Array.from(o.eo),
  };
}

function mulCubie(a: Cubie, b: Cubie): Cubie {
  const cp = new Uint8Array(8), co = new Uint8Array(8);
  for (let i = 0; i < 8; i++) {
    const f = b.cp[i];
    cp[i] = a.cp[f];
    co[i] = (a.co[f] + b.co[i]) % 3;
  }
  const ep = new Uint8Array(12), eo = new Uint8Array(12);
  for (let i = 0; i < 12; i++) {
    const f = b.ep[i];
    ep[i] = a.ep[f];
    eo[i] = (a.eo[f] + b.eo[i]) & 1;
  }
  return { cp, co, ep, eo };
}

function mulCubieInto(a: Cubie, b: Cubie, dst: Cubie): void {
  const acp = a.cp, aco = a.co, bcp = b.cp, bco = b.co, dcp = dst.cp, dco = dst.co;
  for (let i = 0; i < 8; i++) {
    const f = bcp[i];
    dcp[i] = acp[f];
    let o = aco[f] + bco[i];
    if (o >= 3) o -= 3;
    dco[i] = o;
  }
  const aep = a.ep, aeo = a.eo, bep = b.ep, beo = b.eo, dep = dst.ep, deo = dst.eo;
  for (let i = 0; i < 12; i++) {
    const f = bep[i];
    dep[i] = aep[f];
    deo[i] = aeo[f] ^ beo[i];
  }
}

function invCubie(a: Cubie): Cubie {
  const cp = new Uint8Array(8), co = new Uint8Array(8);
  for (let i = 0; i < 8; i++) {
    const p = a.cp[i];
    cp[p] = i;
    co[p] = (3 - a.co[i]) % 3;
  }
  const ep = new Uint8Array(12), eo = new Uint8Array(12);
  for (let i = 0; i < 12; i++) {
    const p = a.ep[i];
    ep[p] = i;
    eo[p] = a.eo[i];
  }
  return { cp, co, ep, eo };
}

function mirrorCubie(a: Cubie): Cubie {
  const cp = new Uint8Array(8), co = new Uint8Array(8);
  for (let i = 0; i < 8; i++) {
    const src = M_CP[i];
    cp[i] = M_CP[a.cp[src]];
    co[i] = (3 - a.co[src]) % 3;
  }
  const ep = new Uint8Array(12), eo = new Uint8Array(12);
  for (let i = 0; i < 12; i++) {
    const src = M_EP[i];
    ep[i] = M_EP[a.ep[src]];
    eo[i] = a.eo[src];
  }
  return { cp, co, ep, eo };
}

function cubieEquals(a: Cubie, b: Cubie): boolean {
  for (let i = 0; i < 8; i++) if (a.cp[i] !== b.cp[i] || a.co[i] !== b.co[i]) return false;
  for (let i = 0; i < 12; i++) if (a.ep[i] !== b.ep[i] || a.eo[i] !== b.eo[i]) return false;
  return true;
}

function isSolvedCubie(a: Cubie): boolean {
  for (let i = 0; i < 8; i++) if (a.cp[i] !== i || a.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (a.ep[i] !== i || a.eo[i] !== 0) return false;
  return true;
}

function parseFacelets(s: string): Cubie {
  const c = makeCubie();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    const key = s[CORNER_FACELET[i][ori]] + s[CORNER_FACELET[i][(ori + 1) % 3]] + s[CORNER_FACELET[i][(ori + 2) % 3]];
    c.cp[i] = CORNER_COLOR.indexOf(key);
    c.co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.indexOf(a + b);
    let o = 0;
    if (j < 0) {
      j = EDGE_COLOR.indexOf(b + a);
      o = 1;
    }
    c.ep[i] = j;
    c.eo[i] = o;
  }
  return c;
}

function simplifyMoves(moves: number[]): number[] {
  const out = moves.slice();
  let changed = true;
  while (changed) {
    changed = false;
    for (let i = 0; i + 1 < out.length; i++) {
      const f1 = (out[i] / 3) | 0;
      const f2 = (out[i + 1] / 3) | 0;
      if (f1 === f2) {
        const p = ((out[i] % 3) + 1 + (out[i + 1] % 3) + 1) % 4;
        if (p === 0) out.splice(i, 2);
        else out.splice(i, 2, f1 * 3 + (p - 1));
        changed = true;
        break;
      }
      if (f1 === f2 + 3) {
        const tmp = out[i];
        out[i] = out[i + 1];
        out[i + 1] = tmp;
        changed = true;
        break;
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// 2. Combinatorics & Zero-Allocation Coordinate Encodings
// ---------------------------------------------------------------------------
const C_NK = new Int32Array(13 * 13);
for (let n = 0; n <= 12; n++) {
  C_NK[n * 13] = 1;
  for (let k = 1; k <= n; k++) C_NK[n * 13 + k] = C_NK[(n - 1) * 13 + k - 1] + C_NK[(n - 1) * 13 + k];
}

const _digits8 = new Uint8Array(8);
const _avail8 = new Uint8Array(8);
const _p4Buf = new Uint8Array(4);
const _slots4 = new Uint8Array(4);

function encodePerm8(p: Uint8Array): number {
  let code = 0;
  for (let i = 0; i < 8; i++) {
    let cnt = 0;
    const v = p[i];
    for (let j = i + 1; j < 8; j++) if (p[j] < v) cnt++;
    code = code * (8 - i) + cnt;
  }
  return code;
}

function decodePerm8(code: number, out: Uint8Array): void {
  let x = code;
  for (let i = 7; i >= 0; i--) {
    const base = 8 - i;
    _digits8[i] = x % base;
    x = (x / base) | 0;
  }
  for (let i = 0; i < 8; i++) _avail8[i] = i;
  let len = 8;
  for (let i = 0; i < 8; i++) {
    const idx = _digits8[i];
    out[i] = _avail8[idx];
    len--;
    for (let j = idx; j < len; j++) _avail8[j] = _avail8[j + 1];
  }
}

function encodePerm4(p: Uint8Array): number {
  let c0 = 0, c1 = 0, c2 = 0;
  const p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
  if (p1 < p0) c0++; if (p2 < p0) c0++; if (p3 < p0) c0++;
  if (p2 < p1) c1++; if (p3 < p1) c1++;
  if (p3 < p2) c2++;
  return ((c0 * 3 + c1) * 2) + c2;
}

function decodePerm4(code: number, out: Uint8Array): void {
  const d0 = (code / 6) | 0;
  const r0 = code - d0 * 6;
  const d1 = r0 >> 1;
  const d2 = r0 & 1;
  let a0 = 0, a1 = 1, a2 = 2, a3 = 3;
  if (d0 === 0) { out[0] = a0; a0 = a1; a1 = a2; a2 = a3; }
  else if (d0 === 1) { out[0] = a1; a1 = a2; a2 = a3; }
  else if (d0 === 2) { out[0] = a2; a2 = a3; }
  else { out[0] = a3; }
  if (d1 === 0) { out[1] = a0; a0 = a1; a1 = a2; }
  else if (d1 === 1) { out[1] = a1; a1 = a2; }
  else { out[1] = a2; }
  if (d2 === 0) { out[2] = a0; out[3] = a1; }
  else { out[2] = a1; out[3] = a0; }
}

function encodeSliceOnly(ep: Uint8Array): number {
  let comb = 0, k = 1;
  for (let i = 0; i < 12; i++) {
    if (ep[i] >= 8) {
      comb += C_NK[i * 13 + k];
      k++;
    }
  }
  return 494 - comb;
}

function encodeEdge4(ep: Uint8Array, lo: number, invertComb: boolean): number {
  let comb = 0, k = 1;
  const hi = lo + 4;
  for (let i = 0; i < 12; i++) {
    const e = ep[i];
    if (e >= lo && e < hi) {
      comb += C_NK[i * 13 + k];
      _p4Buf[k - 1] = e - lo;
      k++;
    }
  }
  if (invertComb) comb = 494 - comb;
  return comb * 24 + encodePerm4(_p4Buf);
}

function decodeEdge4(idx: number, lo: number, invertComb: boolean, ep: Uint8Array): void {
  let comb = (idx / 24) | 0;
  const perm = idx - comb * 24;
  if (invertComb) comb = 494 - comb;
  decodePerm4(perm, _p4Buf);
  let k = 4;
  for (let i = 11; i >= 0 && k > 0; i--) {
    const c = C_NK[i * 13 + k];
    if (comb >= c) {
      comb -= c;
      _slots4[k - 1] = i;
      k--;
    }
  }
  ep.fill(255);
  for (let j = 0; j < 4; j++) ep[_slots4[j]] = lo + _p4Buf[j];
}

function getTwist(co: Uint8Array): number {
  return (((((co[0] * 3 + co[1]) * 3 + co[2]) * 3 + co[3]) * 3 + co[4]) * 3 + co[5]) * 3 + co[6];
}

function setTwist(co: Uint8Array, t: number): void {
  let sum = 0;
  for (let i = 6; i >= 0; i--) {
    const v = t % 3;
    co[i] = v;
    sum += v;
    t = (t / 3) | 0;
  }
  co[7] = (3 - (sum % 3)) % 3;
}

function getFlip(eo: Uint8Array): number {
  let f = 0;
  for (let i = 0; i < 11; i++) f = (f << 1) | eo[i];
  return f;
}

function setFlip(eo: Uint8Array, f: number): void {
  let par = 0;
  for (let i = 10; i >= 0; i--) {
    const v = f & 1;
    eo[i] = v;
    par ^= v;
    f >>= 1;
  }
  eo[11] = par;
}

// ---------------------------------------------------------------------------
// 3. Global Tables (Move Tables, Symmetries, Pruning Tables)
// ---------------------------------------------------------------------------
const N_TWIST = 2187;
const N_FLIP = 2048;
const N_SLICE = 495;
const N_SLICE_SORTED = 11880;
const N_CP = 40320;
const N_UDEP = 40320;
const N_SP = 24;
const N_FS_SYM = 64430;
const N_CP_SYM = 2768;

const P1_CAP = 9;
const P2_CAP = 11;
const CORNER_CAP = 10;

const moveCubies: Cubie[] = new Array(18);
for (let f = 0; f < 6; f++) {
  const b = makeCubie(BASIC_MOVES[f]);
  moveCubies[f * 3 + 0] = b;
  moveCubies[f * 3 + 1] = mulCubie(b, b);
  moveCubies[f * 3 + 2] = mulCubie(moveCubies[f * 3 + 1], b);
}

const axisRot: Cubie[] = [makeCubie(), makeCubie(S_URF3), mulCubie(makeCubie(S_URF3), makeCubie(S_URF3))];
const axisRotInv: Cubie[] = [invCubie(axisRot[0]), invCubie(axisRot[1]), invCubie(axisRot[2])];
const axisUnmapMove = new Uint8Array(3 * 18);
const axisMapMove = new Uint8Array(3 * 18);
for (let ax = 0; ax < 3; ax++) {
  for (let m = 0; m < 18; m++) {
    const orig = mulCubie(mulCubie(axisRot[ax], moveCubies[m]), axisRotInv[ax]);
    for (let k = 0; k < 18; k++) if (cubieEquals(orig, moveCubies[k])) { axisUnmapMove[ax * 18 + m] = k; break; }
    const mapped = mulCubie(mulCubie(axisRotInv[ax], moveCubies[m]), axisRot[ax]);
    for (let k = 0; k < 18; k++) if (cubieEquals(mapped, moveCubies[k])) { axisMapMove[ax * 18 + m] = k; break; }
  }
}
const rotMove1 = axisMapMove.subarray(18, 36);
const rotMove2 = axisMapMove.subarray(36, 54);

const symRot: Cubie[] = new Array(16);
const symRotInv: Cubie[] = new Array(16);
const symMirror = new Uint8Array(16);
{
  const cF2 = makeCubie(S_F2);
  const cU4 = makeCubie(S_U4);
  let idx = 0;
  for (let f2 = 0; f2 < 2; f2++) {
    for (let u4 = 0; u4 < 4; u4++) {
      let r = makeCubie();
      if (f2) r = mulCubie(r, cF2);
      for (let k = 0; k < u4; k++) r = mulCubie(r, cU4);
      const rInv = invCubie(r);
      for (let lr2 = 0; lr2 < 2; lr2++) {
        symRot[idx] = r;
        symRotInv[idx] = rInv;
        symMirror[idx] = lr2;
        idx++;
      }
    }
  }
}

function conjugateD4h(c: Cubie, s: number): Cubie {
  let x = mulCubie(mulCubie(symRotInv[s], c), symRot[s]);
  if (symMirror[s]) x = mirrorCubie(x);
  return x;
}

const symMult = new Uint8Array(16 * 16);
const symMoveT = new Uint8Array(16 * 18);
const p2SymMoveT = new Uint8Array(16 * 10);
const invS = new Uint8Array(16);
{
  let probe = makeCubie();
  for (const m of [0, 3, 6, 9, 12, 15, 1, 4, 7]) probe = mulCubie(probe, moveCubies[m]);
  const conjProbes: Cubie[] = new Array(16);
  for (let s = 0; s < 16; s++) conjProbes[s] = conjugateD4h(probe, s);
  for (let a = 0; a < 16; a++) {
    for (let b = 0; b < 16; b++) {
      const ab = conjugateD4h(conjProbes[a], b);
      for (let c = 0; c < 16; c++) {
        if (cubieEquals(ab, conjProbes[c])) { symMult[a * 16 + b] = c; break; }
      }
    }
  }
  for (let a = 0; a < 16; a++) for (let b = 0; b < 16; b++) if (symMult[a * 16 + b] === 0) invS[a] = b;
  for (let s = 0; s < 16; s++) {
    for (let m = 0; m < 18; m++) {
      const cm = conjugateD4h(moveCubies[m], s);
      for (let k = 0; k < 18; k++) {
        if (cubieEquals(cm, moveCubies[k])) { symMoveT[s * 18 + m] = k; break; }
      }
    }
    for (let m2 = 0; m2 < 10; m2++) {
      p2SymMoveT[s * 10 + m2] = P1_TO_P2[symMoveT[s * 18 + P2_TO_P1[m2]]];
    }
  }
}

// --- Move & Conjugation Tables ---
const twistMove = new Uint16Array(N_TWIST * 18);
const twistConj = new Uint16Array(N_TWIST * 16);
const flipMove = new Uint16Array(N_FLIP * 18);
const sliceMove = new Uint16Array(N_SLICE * 18);
const sliceSortedMove = new Uint16Array(N_SLICE_SORTED * 18);
const u4Move = new Uint16Array(N_SLICE_SORTED * 18);
const d4Move = new Uint16Array(N_SLICE_SORTED * 18);
const cpMove = new Uint16Array(N_CP * 18);
const udepMove = new Uint16Array(N_UDEP * 10);
const slicePermMove = new Uint8Array(N_SP * 10);
const slicePermConj = new Uint8Array(N_SP * 16);

const cpConj = new Uint16Array(N_CP * 16);
const udepConj = new Uint16Array(N_UDEP * 16);
const mergeU4D4 = new Uint16Array(1680 * 24);

{
  const co0 = new Uint8Array(8), co1 = new Uint8Array(8), co2 = new Uint8Array(8);
  const cpSymR = new Uint8Array(16 * 8);
  for (let s = 0; s < 16; s++) {
    const mir = symMirror[s];
    for (let i = 0; i < 8; i++) cpSymR[s * 8 + i] = symRot[s].cp[mir ? M_CP[i] : i];
  }
  for (let t = 0; t < N_TWIST; t++) {
    setTwist(co0, t);
    for (let f = 0; f < 6; f++) {
      const bcp = BASIC_MOVES[f].cp, bco = BASIC_MOVES[f].co;
      for (let i = 0; i < 8; i++) co1[i] = (co0[bcp[i]] + bco[i]) % 3;
      twistMove[t * 18 + f * 3 + 0] = getTwist(co1);
      for (let i = 0; i < 8; i++) co2[i] = (co1[bcp[i]] + bco[i]) % 3;
      twistMove[t * 18 + f * 3 + 1] = getTwist(co2);
      for (let i = 0; i < 8; i++) co1[i] = (co2[bcp[i]] + bco[i]) % 3;
      twistMove[t * 18 + f * 3 + 2] = getTwist(co1);
    }
    for (let s = 0; s < 16; s++) {
      const off = s * 8;
      if (symMirror[s]) {
        for (let i = 0; i < 7; i++) { const v = co0[cpSymR[off + i]]; co1[i] = v === 0 ? 0 : 3 - v; }
      } else {
        for (let i = 0; i < 7; i++) co1[i] = co0[cpSymR[off + i]];
      }
      twistConj[t * 16 + s] = getTwist(co1);
    }
  }
}

{
  const eo0 = new Uint8Array(12), eo1 = new Uint8Array(12), eo2 = new Uint8Array(12);
  for (let fl = 0; fl < N_FLIP; fl++) {
    setFlip(eo0, fl);
    for (let f = 0; f < 6; f++) {
      const bep = BASIC_MOVES[f].ep, beo = BASIC_MOVES[f].eo;
      for (let i = 0; i < 12; i++) eo1[i] = (eo0[bep[i]] + beo[i]) & 1;
      flipMove[fl * 18 + f * 3 + 0] = getFlip(eo1);
      for (let i = 0; i < 12; i++) eo2[i] = (eo1[bep[i]] + beo[i]) & 1;
      flipMove[fl * 18 + f * 3 + 1] = getFlip(eo2);
      for (let i = 0; i < 12; i++) eo1[i] = (eo2[bep[i]] + beo[i]) & 1;
      flipMove[fl * 18 + f * 3 + 2] = getFlip(eo1);
    }
  }
}

{
  const ep0 = new Uint8Array(12), ep1 = new Uint8Array(12), ep2 = new Uint8Array(12);
  const basicEP = BASIC_MOVES.map((m) => m.ep);
  const fillTable = (lo: number, invertComb: boolean, out: Uint16Array) => {
    for (let idx = 0; idx < N_SLICE_SORTED; idx++) {
      decodeEdge4(idx, lo, invertComb, ep0);
      const base = idx * 18;
      for (let f = 0; f < 6; f++) {
        const bep = basicEP[f];
        for (let i = 0; i < 12; i++) ep1[i] = ep0[bep[i]];
        out[base + f * 3 + 0] = encodeEdge4(ep1, lo, invertComb);
        for (let i = 0; i < 12; i++) ep2[i] = ep1[bep[i]];
        out[base + f * 3 + 1] = encodeEdge4(ep2, lo, invertComb);
        for (let i = 0; i < 12; i++) ep1[i] = ep2[bep[i]];
        out[base + f * 3 + 2] = encodeEdge4(ep1, lo, invertComb);
      }
    }
  };
  fillTable(8, true, sliceSortedMove);
  fillTable(0, false, u4Move);
  fillTable(4, false, d4Move);

  for (let sl = 0; sl < N_SLICE; sl++) {
    const src = (sl * 24) * 18;
    const dst = sl * 18;
    for (let m = 0; m < 18; m++) sliceMove[dst + m] = (sliceSortedMove[src + m] / 24) | 0;
  }
  for (let sp = 0; sp < N_SP; sp++) {
    for (let m2 = 0; m2 < 10; m2++) slicePermMove[sp * 10 + m2] = sliceSortedMove[sp * 18 + P2_TO_P1[m2]];
  }
  const c = makeCubie();
  for (let sp = 0; sp < N_SP; sp++) {
    decodeEdge4(sp, 8, true, c.ep);
    for (let i = 0; i < 8; i++) c.ep[i] = i;
    for (let s = 0; s < 16; s++) {
      const cs = conjugateD4h(c, s);
      slicePermConj[sp * 16 + s] = encodeEdge4(cs.ep, 8, true);
    }
  }
}

{
  const uSlots = new Uint8Array(4), dSlots = new Uint8Array(4);
  const pU = new Uint8Array(4), pD = new Uint8Array(4), ep8 = new Uint8Array(8);
  const isU = new Uint8Array(8);
  for (let uComb = 0; uComb < 70; uComb++) {
    isU.fill(0);
    let rem = uComb, k = 4;
    for (let i = 7; i >= 0 && k > 0; i--) {
      const c = C_NK[i * 13 + k];
      if (rem >= c) { rem -= c; uSlots[k - 1] = i; isU[i] = 1; k--; }
    }
    let di = 0;
    for (let i = 0; i < 8; i++) if (!isU[i]) dSlots[di++] = i;
    for (let uPerm = 0; uPerm < 24; uPerm++) {
      decodePerm4(uPerm, pU);
      const u4Base = (uComb * 24 + uPerm) * 24;
      for (let j = 0; j < 4; j++) ep8[uSlots[j]] = pU[j];
      for (let dPerm = 0; dPerm < 24; dPerm++) {
        decodePerm4(dPerm, pD);
        for (let j = 0; j < 4; j++) ep8[dSlots[j]] = 4 + pD[j];
        mergeU4D4[u4Base + dPerm] = encodePerm8(ep8);
      }
    }
  }
}

{
  const cpSymL = new Uint8Array(16 * 8), cpSymR = new Uint8Array(16 * 8);
  const udSymL = new Uint8Array(16 * 8), udSymR = new Uint8Array(16 * 8);
  for (let s = 0; s < 16; s++) {
    const mir = symMirror[s];
    for (let i = 0; i < 8; i++) {
      cpSymR[s * 8 + i] = symRot[s].cp[mir ? M_CP[i] : i];
      cpSymL[s * 8 + i] = mir ? M_CP[symRotInv[s].cp[i]] : symRotInv[s].cp[i];
      udSymR[s * 8 + i] = symRot[s].ep[mir ? M_EP[i] : i];
      udSymL[s * 8 + i] = mir ? M_EP[symRotInv[s].ep[i]] : symRotInv[s].ep[i];
    }
  }
  const p = new Uint8Array(8), tmp1 = new Uint8Array(8), tmp2 = new Uint8Array(8);
  const basicCP = BASIC_MOVES.map((m) => m.cp);
  const p2EP = Array.from(P2_TO_P1, (m) => moveCubies[m].ep);

  for (let code = 0; code < N_CP; code++) {
    decodePerm8(code, p);
    const cpBase = code * 18;
    for (let f = 0; f < 6; f++) {
      const bm = basicCP[f];
      for (let i = 0; i < 8; i++) tmp1[i] = p[bm[i]];
      cpMove[cpBase + f * 3 + 0] = encodePerm8(tmp1);
      for (let i = 0; i < 8; i++) tmp2[i] = tmp1[bm[i]];
      cpMove[cpBase + f * 3 + 1] = encodePerm8(tmp2);
      for (let i = 0; i < 8; i++) tmp1[i] = tmp2[bm[i]];
      cpMove[cpBase + f * 3 + 2] = encodePerm8(tmp1);
    }
    const uBase = code * 10;
    for (let m2 = 0; m2 < 10; m2++) {
      const mep = p2EP[m2];
      for (let i = 0; i < 8; i++) tmp1[i] = p[mep[i]];
      udepMove[uBase + m2] = encodePerm8(tmp1);
    }
    const cBase = code << 4;
    for (let s = 0; s < 16; s++) {
      const off = s * 8;
      for (let i = 0; i < 8; i++) tmp1[i] = cpSymL[off + p[cpSymR[off + i]]];
      cpConj[cBase + s] = encodePerm8(tmp1);
      for (let i = 0; i < 8; i++) tmp1[i] = udSymL[off + p[udSymR[off + i]]];
      udepConj[cBase + s] = encodePerm8(tmp1);
    }
  }
}

// --- FlipSlice Symmetry Reduction (64,430 classes) ---
const flipSliceRawToSym = new Int32Array(N_SLICE * N_FLIP);
const flipSliceSymMove = new Int32Array(N_FS_SYM * 18);
const flipSliceSelfSym = new Uint16Array(N_FS_SYM);

{
  const sliceConj = new Uint16Array(N_SLICE * 16);
  const sliceMask11 = new Uint16Array(N_SLICE);
  const flipConjNoSlice = new Uint16Array(N_FLIP * 16);
  const epSymR = new Uint8Array(16 * 12);
  for (let s = 0; s < 16; s++) {
    const mir = symMirror[s];
    for (let i = 0; i < 12; i++) epSymR[s * 12 + i] = symRot[s].ep[mir ? M_EP[i] : i];
  }

  const ep = new Uint8Array(12);
  for (let sl = 0; sl < N_SLICE; sl++) {
    decodeEdge4(sl * 24, 8, true, ep);
    let mask = 0;
    for (let i = 0; i < 11; i++) if (ep[i] >= 8 && ep[i] < 12) mask |= 1 << (10 - i);
    sliceMask11[sl] = mask;
    for (let s = 0; s < 16; s++) {
      let comb = 0, k = 1;
      const off = s * 12;
      for (let i = 0; i < 12; i++) {
        const e = ep[epSymR[off + i]];
        if (e >= 8 && e < 12) { comb += C_NK[i * 13 + k]; k++; }
      }
      sliceConj[sl * 16 + s] = 494 - comb;
    }
  }

  const eo = new Uint8Array(12);
  for (let fl = 0; fl < N_FLIP; fl++) {
    let par = 0;
    for (let i = 0; i < 11; i++) {
      const bit = (fl >> (10 - i)) & 1;
      eo[i] = bit;
      par ^= bit;
    }
    eo[11] = par;
    for (let s = 0; s < 16; s++) {
      const off = s * 12;
      let nf = 0;
      for (let i = 0; i < 11; i++) nf = (nf << 1) | eo[epSymR[off + i]];
      flipConjNoSlice[fl * 16 + s] = nf;
    }
  }

  flipSliceRawToSym.fill(-1);
  const symToRaw = new Int32Array(N_FS_SYM);
  let classCount = 0;
  for (let sl = 0; sl < N_SLICE; sl++) {
    const slBase = sl << 11;
    for (let fl = 0; fl < N_FLIP; fl++) {
      const raw = slBase | fl;
      if (flipSliceRawToSym[raw] !== -1) continue;
      const cls = classCount++;
      symToRaw[cls] = raw;
      let selfMask = 0;
      for (let s = 0; s < 16; s++) {
        const nsl = sliceConj[(sl << 4) | s];
        let nfl = flipConjNoSlice[(fl << 4) | s];
        if ((s & 2) !== 0) nfl ^= sliceMask11[nsl] ^ 7;
        const y = (nsl << 11) | nfl;
        if (y === raw) selfMask |= 1 << s;
        if (flipSliceRawToSym[y] === -1) flipSliceRawToSym[y] = (cls << 4) | invS[s];
      }
      flipSliceSelfSym[cls] = selfMask;
    }
  }
  for (let cls = 0; cls < N_FS_SYM; cls++) {
    const raw = symToRaw[cls];
    const slMBase = (raw >>> 11) * 18;
    const flMBase = (raw & 2047) * 18;
    const dstBase = cls * 18;
    for (let m = 0; m < 18; m++) {
      flipSliceSymMove[dstBase + m] = flipSliceRawToSym[(sliceMove[slMBase + m] << 11) | flipMove[flMBase + m]];
    }
  }
}

// --- CP Symmetry Reduction (2,768 classes) ---
const cpRawToSym = new Int32Array(N_CP);
const cpSymMove18 = new Int32Array(N_CP_SYM * 18);
const cpSymMove10 = new Int32Array(N_CP_SYM * 10);
const cpSelfSym = new Uint16Array(N_CP_SYM);

{
  cpRawToSym.fill(-1);
  const symToRaw = new Uint16Array(N_CP_SYM);
  let classCount = 0;
  for (let cp = 0; cp < N_CP; cp++) {
    if (cpRawToSym[cp] !== -1) continue;
    const cls = classCount++;
    symToRaw[cls] = cp;
    let selfMask = 0;
    const base = cp << 4;
    for (let s = 0; s < 16; s++) {
      const y = cpConj[base + s];
      if (y === cp) selfMask |= 1 << s;
      if (cpRawToSym[y] === -1) cpRawToSym[y] = (cls << 4) | invS[s];
    }
    cpSelfSym[cls] = selfMask;
  }
  for (let cls = 0; cls < N_CP_SYM; cls++) {
    const srcBase = symToRaw[cls] * 18;
    const dst18 = cls * 18;
    for (let m = 0; m < 18; m++) cpSymMove18[dst18 + m] = cpRawToSym[cpMove[srcBase + m]];
    const dst10 = cls * 10;
    for (let m2 = 0; m2 < 10; m2++) cpSymMove10[dst10 + m2] = cpSymMove18[dst18 + P2_TO_P1[m2]];
  }
}

// ---------------------------------------------------------------------------
// 4. Pruning Tables
// ---------------------------------------------------------------------------
// 4a. L1/L2 cache filter: flipSlicePrun (64 KB)
const flipSlicePrun = new Uint8Array(N_FS_SYM);
flipSlicePrun.fill(255);
{
  const q = new Int32Array(N_FS_SYM);
  let head = 0, tail = 0;
  flipSlicePrun[0] = 0;
  q[tail++] = 0;
  while (head < tail) {
    const fs = q[head++];
    const nd = flipSlicePrun[fs] + 1;
    const base = fs * 18;
    for (let m = 0; m < 18; m++) {
      const nfs = flipSliceSymMove[base + m] >>> 4;
      if (flipSlicePrun[nfs] === 255) {
        flipSlicePrun[nfs] = nd;
        q[tail++] = nfs;
      }
    }
  }
}

// 4b. Full 8-Corner Pruning Table: CPSym (2,768) x Twist (2,187), 4-bit packed (3.0 MB)
const cornerPrun = new Uint8Array(((N_CP_SYM * N_TWIST) + 1) >>> 1);
cornerPrun.fill((CORNER_CAP << 4) | CORNER_CAP);

function setCornerPrun(idx: number, val: number): void {
  const bIdx = idx >>> 1;
  if ((idx & 1) === 0) cornerPrun[bIdx] = (cornerPrun[bIdx] & 0xf0) | val;
  else cornerPrun[bIdx] = (cornerPrun[bIdx] & 0x0f) | (val << 4);
}

{
  setCornerPrun(0, 0);
  let frontier = new Int32Array([0]);
  for (let d = 0; d < 7; d++) {
    const nd = d + 1;
    const keepNext = d < 6;
    let nextBuf = keepNext ? new Int32Array(Math.min(frontier.length * 14 + 64, 240000)) : new Int32Array(0);
    let nextLen = 0;
    for (let i = 0; i < frontier.length; i++) {
      const st = frontier[i];
      const c = (st / N_TWIST) | 0;
      const tw = st - c * N_TWIST;
      const cBase = c * 18;
      const twBase = tw * 18;
      for (let m = 0; m < 18; m++) {
        const e = cpSymMove18[cBase + m];
        const nc = e >>> 4;
        const ds = e & 15;
        const ntw = twistConj[(twistMove[twBase + m] << 4) | ds];
        const nidx = nc * N_TWIST + ntw;
        const nbIdx = nidx >>> 1;
        const nb = cornerPrun[nbIdx];
        if (((nb >>> ((nidx & 1) << 2)) & 15) === CORNER_CAP) {
          if ((nidx & 1) === 0) cornerPrun[nbIdx] = (nb & 0xf0) | nd;
          else cornerPrun[nbIdx] = (nb & 0x0f) | (nd << 4);
          if (keepNext) {
            if (nextLen === nextBuf.length) { const g = new Int32Array(nextBuf.length * 2); g.set(nextBuf); nextBuf = g; }
            nextBuf[nextLen++] = nidx;
          }
          const self = cpSelfSym[nc];
          if (self !== 1) {
            const ncBase = nc * N_TWIST;
            const ntwBase = ntw << 4;
            for (let s = 1; s < 16; s++) {
              if ((self & (1 << s)) !== 0) {
                const si = ncBase + twistConj[ntwBase + s];
                if (((cornerPrun[si >>> 1] >>> ((si & 1) << 2)) & 15) === CORNER_CAP) {
                  setCornerPrun(si, nd);
                  if (keepNext) {
                    if (nextLen === nextBuf.length) { const g = new Int32Array(nextBuf.length * 2); g.set(nextBuf); nextBuf = g; }
                    nextBuf[nextLen++] = si;
                  }
                }
              }
            }
          }
        }
      }
    }
    frontier = keepNext ? nextBuf.subarray(0, nextLen) : new Int32Array(0);
  }
  const ncBaseArr = new Int32Array(18);
  const dsArr = new Uint8Array(18);
  const ncSelfArr = new Uint16Array(18);
  for (let c = 0; c < N_CP_SYM; c++) {
    const cMoveBase = c * 18;
    for (let m = 0; m < 18; m++) {
      const e = cpSymMove18[cMoveBase + m];
      const nc = e >>> 4;
      ncBaseArr[m] = nc * N_TWIST;
      dsArr[m] = e & 15;
      ncSelfArr[m] = cpSelfSym[nc];
    }
    const baseIdx = c * N_TWIST;
    for (let tw = 0; tw < N_TWIST; tw++) {
      const idx = baseIdx + tw;
      if (((cornerPrun[idx >>> 1] >>> ((idx & 1) << 2)) & 15) !== 7) continue;
      const twBase = tw * 18;
      for (let m = 0; m < 18; m++) {
        const ntw = twistConj[(twistMove[twBase + m] << 4) | dsArr[m]];
        const nidx = ncBaseArr[m] + ntw;
        const nbIdx = nidx >>> 1;
        const nb = cornerPrun[nbIdx];
        if (((nb >>> ((nidx & 1) << 2)) & 15) === CORNER_CAP) {
          if ((nidx & 1) === 0) cornerPrun[nbIdx] = (nb & 0xf0) | 8;
          else cornerPrun[nbIdx] = (nb & 0x0f) | (8 << 4);
          const self = ncSelfArr[m];
          if (self !== 1) {
            const ntwBase = ntw << 4;
            const nBase = ncBaseArr[m];
            for (let s = 1; s < 16; s++) {
              if ((self & (1 << s)) !== 0) {
                const si = nBase + twistConj[ntwBase + s];
                if (((cornerPrun[si >>> 1] >>> ((si & 1) << 2)) & 15) === CORNER_CAP) setCornerPrun(si, 8);
              }
            }
          }
        }
      }
    }
  }
  for (let c = 0; c < N_CP_SYM; c++) {
    const cMoveBase = c * 18;
    for (let m = 0; m < 18; m++) {
      const e = cpSymMove18[cMoveBase + m];
      ncBaseArr[m] = (e >>> 4) * N_TWIST;
      dsArr[m] = e & 15;
    }
    const baseIdx = c * N_TWIST;
    for (let tw = 0; tw < N_TWIST; tw++) {
      const idx = baseIdx + tw;
      const bIdx = idx >>> 1;
      const b = cornerPrun[bIdx];
      if (((b >>> ((idx & 1) << 2)) & 15) !== CORNER_CAP) continue;
      const twBase = tw * 18;
      for (let m = 0; m < 18; m++) {
        const nidx = ncBaseArr[m] + twistConj[(twistMove[twBase + m] << 4) | dsArr[m]];
        if (((cornerPrun[nidx >>> 1] >>> ((nidx & 1) << 2)) & 15) === 8) {
          if ((idx & 1) === 0) cornerPrun[bIdx] = (b & 0xf0) | 9;
          else cornerPrun[bIdx] = (b & 0x0f) | (9 << 4);
          break;
        }
      }
    }
  }
}

// 4c. Phase 1 Pruning Table: FlipSliceSym (64,430) x Twist (2,187), 4-bit packed (~70.5 MB)
const p1Prun = new Uint8Array(((N_FS_SYM * N_TWIST) + 1) >>> 1);
p1Prun.fill((P1_CAP << 4) | P1_CAP);

function setP1Prun(idx: number, val: number): void {
  const byteIdx = idx >>> 1;
  if ((idx & 1) === 0) p1Prun[byteIdx] = (p1Prun[byteIdx] & 0xf0) | val;
  else p1Prun[byteIdx] = (p1Prun[byteIdx] & 0x0f) | (val << 4);
}

{
  setP1Prun(0, 0);
  let frontier = new Int32Array([0]);
  for (let d = 0; d < 7; d++) {
    const nd = d + 1;
    const keepNext = d < 6;
    let nextBuf = keepNext ? new Int32Array(Math.min(frontier.length * 15 + 64, 520000)) : new Int32Array(0);
    let nextLen = 0;
    for (let i = 0; i < frontier.length; i++) {
      const state = frontier[i];
      const fs = (state / N_TWIST) | 0;
      const tw = state - fs * N_TWIST;
      const fsBase = fs * 18;
      const twBase = tw * 18;
      for (let m = 0; m < 18; m++) {
        const entry = flipSliceSymMove[fsBase + m];
        const nfs = entry >>> 4;
        const ds = entry & 15;
        const ntw = twistConj[(twistMove[twBase + m] << 4) | ds];
        const nidx = nfs * N_TWIST + ntw;
        const byteIdx = nidx >>> 1;
        const b = p1Prun[byteIdx];
        if (((b >>> ((nidx & 1) << 2)) & 15) === P1_CAP) {
          if ((nidx & 1) === 0) p1Prun[byteIdx] = (b & 0xf0) | nd;
          else p1Prun[byteIdx] = (b & 0x0f) | (nd << 4);
          if (keepNext) {
            if (nextLen === nextBuf.length) { const g = new Int32Array(nextBuf.length * 2); g.set(nextBuf); nextBuf = g; }
            nextBuf[nextLen++] = nidx;
          }
          const self = flipSliceSelfSym[nfs];
          if (self !== 1) {
            const nfsBase = nfs * N_TWIST;
            const ntwBase = ntw << 4;
            for (let s = 1; s < 16; s++) {
              if ((self & (1 << s)) !== 0) {
                const symIdx = nfsBase + twistConj[ntwBase + s];
                if (((p1Prun[symIdx >>> 1] >>> ((symIdx & 1) << 2)) & 15) === P1_CAP) {
                  setP1Prun(symIdx, nd);
                  if (keepNext) {
                    if (nextLen === nextBuf.length) { const g = new Int32Array(nextBuf.length * 2); g.set(nextBuf); nextBuf = g; }
                    nextBuf[nextLen++] = symIdx;
                  }
                }
              }
            }
          }
        }
      }
    }
    frontier = keepNext ? nextBuf.subarray(0, nextLen) : new Int32Array(0);
  }
  const nfsBaseArr = new Int32Array(18);
  const dsArr = new Uint8Array(18);
  const nfsSelfArr = new Uint16Array(18);
  for (let fs = 0; fs < N_FS_SYM; fs++) {
    const fsMoveBase = fs * 18;
    for (let m = 0; m < 18; m++) {
      const e = flipSliceSymMove[fsMoveBase + m];
      const nfs = e >>> 4;
      nfsBaseArr[m] = nfs * N_TWIST;
      dsArr[m] = e & 15;
      nfsSelfArr[m] = flipSliceSelfSym[nfs];
    }
    const baseIdx = fs * N_TWIST;
    for (let tw = 0; tw < N_TWIST; tw++) {
      const idx = baseIdx + tw;
      if (((p1Prun[idx >>> 1] >>> ((idx & 1) << 2)) & 15) !== 7) continue;
      const twBase = tw * 18;
      for (let m = 0; m < 18; m++) {
        const ntw = twistConj[(twistMove[twBase + m] << 4) | dsArr[m]];
        const nidx = nfsBaseArr[m] + ntw;
        const nbIdx = nidx >>> 1;
        const nb = p1Prun[nbIdx];
        if (((nb >>> ((nidx & 1) << 2)) & 15) === P1_CAP) {
          if ((nidx & 1) === 0) p1Prun[nbIdx] = (nb & 0xf0) | 8;
          else p1Prun[nbIdx] = (nb & 0x0f) | (8 << 4);
          const self = nfsSelfArr[m];
          if (self !== 1) {
            const ntwBase = ntw << 4;
            const nBase = nfsBaseArr[m];
            for (let s = 1; s < 16; s++) {
              if ((self & (1 << s)) !== 0) {
                const si = nBase + twistConj[ntwBase + s];
                if (((p1Prun[si >>> 1] >>> ((si & 1) << 2)) & 15) === P1_CAP) setP1Prun(si, 8);
              }
            }
          }
        }
      }
    }
  }
}

// 4d. Small Exact Phase 2 Tables: CPSliceSymPrun (66 KB) & UDEPSlicePrun (968 KB)
const cpSliceSymPrun = new Uint8Array(N_CP_SYM * N_SP);
cpSliceSymPrun.fill(255);
{
  const q = new Int32Array(N_CP_SYM * N_SP);
  let head = 0, tail = 0;
  cpSliceSymPrun[0] = 0;
  q[tail++] = 0;
  while (head < tail) {
    const st = q[head++];
    const nd = cpSliceSymPrun[st] + 1;
    const c = (st / N_SP) | 0;
    const sp = st - c * N_SP;
    const cBase = c * 10;
    const spBase = sp * 10;
    for (let m2 = 0; m2 < 10; m2++) {
      const e = cpSymMove10[cBase + m2];
      const nc = e >>> 4;
      const ds = e & 15;
      const nsp = slicePermConj[(slicePermMove[spBase + m2] << 4) | ds];
      const nst = nc * N_SP + nsp;
      if (cpSliceSymPrun[nst] === 255) {
        cpSliceSymPrun[nst] = nd;
        q[tail++] = nst;
        const self = cpSelfSym[nc];
        if (self !== 1) {
          const ncBase = nc * N_SP;
          const nspBase = nsp << 4;
          for (let s = 1; s < 16; s++) {
            if ((self & (1 << s)) !== 0) {
              const sst = ncBase + slicePermConj[nspBase + s];
              if (cpSliceSymPrun[sst] === 255) {
                cpSliceSymPrun[sst] = nd;
                q[tail++] = sst;
              }
            }
          }
        }
      }
    }
  }
}

const udepSlicePrun = new Uint8Array(N_UDEP * N_SP);
udepSlicePrun.fill(255);
{
  const q = new Int32Array(N_UDEP * N_SP);
  let head = 0, tail = 0;
  udepSlicePrun[0] = 0;
  q[tail++] = 0;
  while (head < tail) {
    const st = q[head++];
    const nd = udepSlicePrun[st] + 1;
    const u = (st / N_SP) | 0;
    const sp = st - u * N_SP;
    const uBase = u * 10;
    const spBase = sp * 10;
    for (let m2 = 0; m2 < 10; m2++) {
      const nst = udepMove[uBase + m2] * N_SP + slicePermMove[spBase + m2];
      if (udepSlicePrun[nst] === 255) {
        udepSlicePrun[nst] = nd;
        q[tail++] = nst;
      }
    }
  }
}

// 4e. Large Phase 2 Pruning Table: CPSym (2,768) x UDEP (40,320), 4-bit packed (~55.8 MB), exact 0..10, cap 11
const p2Prun = new Uint8Array(((N_CP_SYM * N_UDEP) + 1) >>> 1);
p2Prun.fill((P2_CAP << 4) | P2_CAP);

function setP2Prun(idx: number, val: number): void {
  const byteIdx = idx >>> 1;
  if ((idx & 1) === 0) p2Prun[byteIdx] = (p2Prun[byteIdx] & 0xf0) | val;
  else p2Prun[byteIdx] = (p2Prun[byteIdx] & 0x0f) | (val << 4);
}

{
  setP2Prun(0, 0);
  let frontier = new Int32Array([0]);
  for (let d = 0; d < P2_CAP - 1; d++) {
    const nd = d + 1;
    const keepNext = d < P2_CAP - 2;
    let nextBuf = keepNext ? new Int32Array(Math.min(frontier.length * 7 + 64, 1800000)) : new Int32Array(0);
    let nextLen = 0;
    for (let i = 0; i < frontier.length; i++) {
      const state = frontier[i];
      const c = (state / N_UDEP) | 0;
      const u = state - c * N_UDEP;
      const cBase = c * 10;
      const uBase = u * 10;
      for (let m2 = 0; m2 < 10; m2++) {
        const entry = cpSymMove10[cBase + m2];
        const nc = entry >>> 4;
        const ds = entry & 15;
        const nu = udepConj[(udepMove[uBase + m2] << 4) | ds];
        const nidx = nc * N_UDEP + nu;
        const bIdx = nidx >>> 1;
        const b = p2Prun[bIdx];
        if (((b >>> ((nidx & 1) << 2)) & 15) === P2_CAP) {
          if ((nidx & 1) === 0) p2Prun[bIdx] = (b & 0xf0) | nd;
          else p2Prun[bIdx] = (b & 0x0f) | (nd << 4);
          if (keepNext) {
            if (nextLen === nextBuf.length) { const g = new Int32Array(nextBuf.length * 2); g.set(nextBuf); nextBuf = g; }
            nextBuf[nextLen++] = nidx;
          }
          const self = cpSelfSym[nc];
          if (self !== 1) {
            const ncBase = nc * N_UDEP;
            const nuBase = nu << 4;
            for (let s = 1; s < 16; s++) {
              if ((self & (1 << s)) !== 0) {
                const symIdx = ncBase + udepConj[nuBase + s];
                if (((p2Prun[symIdx >>> 1] >>> ((symIdx & 1) << 2)) & 15) === P2_CAP) {
                  setP2Prun(symIdx, nd);
                  if (keepNext) {
                    if (nextLen === nextBuf.length) { const g = new Int32Array(nextBuf.length * 2); g.set(nextBuf); nextBuf = g; }
                    nextBuf[nextLen++] = symIdx;
                  }
                }
              }
            }
          }
        }
      }
    }
    frontier = keepNext ? nextBuf.subarray(0, nextLen) : new Int32Array(0);
  }
}

// ---------------------------------------------------------------------------
// 5. Single-Walk Sliding-Window (0..4 post-move) 6-Frame Two-Phase Search
// ---------------------------------------------------------------------------
const P1_NEXT_MOVES: Uint8Array[] = new Array(7);
const P1_LAST_MOVES: Uint8Array[] = new Array(7);
for (let pf = 0; pf <= 6; pf++) {
  const all: number[] = [];
  const nonG1: number[] = [];
  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    if (pf < 6 && (f === pf || f === pf - 3)) continue;
    all.push(m);
    if (!IS_G1_MOVE[m]) nonG1.push(m);
  }
  P1_NEXT_MOVES[pf] = Uint8Array.from(all);
  P1_LAST_MOVES[pf] = Uint8Array.from(nonG1);
}

const P2_NEXT_MOVES: Uint8Array[] = new Array(7);
const P2_FIRST_MOVES: Uint8Array[] = new Array(7);
for (let pf = 0; pf <= 6; pf++) {
  const next: number[] = [];
  const first: number[] = [];
  for (let m2 = 0; m2 < 10; m2++) {
    const f = P2_FACE[m2];
    if (pf < 6 && f === pf) continue;
    first.push(m2);
    if (pf < 6 && f === pf - 3) continue;
    next.push(m2);
  }
  P2_NEXT_MOVES[pf] = Uint8Array.from(next);
  P2_FIRST_MOVES[pf] = Uint8Array.from(first);
}

const p1Moves = new Uint8Array(32);
const p2Moves = new Uint8Array(32);
const ssStack = new Uint16Array(32);
const u4Stack = new Uint16Array(32);
const d4Stack = new Uint16Array(32);
const rlFsStack = new Int32Array(32);
const rlSymStack = new Uint8Array(32);
const rlTwStack = new Uint16Array(32);
const fbFsStack = new Int32Array(32);
const fbSymStack = new Uint8Array(32);
const fbTwStack = new Uint16Array(32);

const postBuf: Cubie[] = [makeCubie(), makeCubie(), makeCubie(), makeCubie(), makeCubie()];
const rotTmpA = makeCubie();
const rotTmp1 = makeCubie();
const rotTmp2 = makeCubie();
const postSuffix = new Uint8Array(8);

function verifySolution(cube: Cubie, moves: readonly number[]): boolean {
  let check = makeCubie(cube);
  for (let i = 0; i < moves.length; i++) {
    const m = moves[i];
    if (m < 0 || m >= 18) return false;
    check = mulCubie(check, moveCubies[m]);
  }
  return isSolvedCubie(check);
}

// ---------------------------------------------------------------------------
// 5a. Constructive Layer-by-Layer (LBL) Fallback Solver
//     Proven upper bound: <= 221 moves (<= 664 bytes, well under 1,024-byte cap)
//     for every legal 3x3x3 state; zero search, zero throw paths.
// ---------------------------------------------------------------------------
function parseAlg(str: string): Uint8Array {
  if (!str.trim()) return new Uint8Array(0);
  const toks = str.trim().split(/\s+/);
  const out = new Uint8Array(toks.length);
  for (let i = 0; i < toks.length; i++) out[i] = MOVE_NAMES.indexOf(toks[i]);
  return out;
}

// Clockwise y-rotation around U-D axis (k=0..3): F(2)->L(4)->B(5)->R(1)->F(2)
const LBL_Y_FACE_MAP: readonly (readonly number[])[] = [
  [0, 1, 2, 3, 4, 5],
  [0, 2, 4, 3, 5, 1],
  [0, 4, 5, 3, 1, 2],
  [0, 5, 1, 3, 2, 4],
];

const LBL_D_EDGE_EXT_E = parseAlg("F' U F");
const LBL_D_EDGE_FLIP  = parseAlg("U' R' F R");
const LBL_D_CORNER_CO0 = parseAlg("R U2 R' U' R U R'");
const LBL_D_CORNER_CO1 = parseAlg("R U R'");
const LBL_D_CORNER_CO2 = parseAlg("F' U' F");
const LBL_E_RIGHT      = parseAlg("U R U' R' U' F' U F");
const LBL_E_LEFT       = parseAlg("U' F' U F U R U' R'");
const LBL_EO_LINE      = parseAlg("F R U R' U' F'");
const LBL_EO_L         = parseAlg("F U R U' R' F'");
const LBL_SUNE         = parseAlg("R U R' U R U2 R'");
const LBL_ASUNE        = parseAlg("R U2 R' U' R U' R'");
const LBL_TPERM        = parseAlg("R U R' U' R' F R2 U' R' U' R U R' F'");
const LBL_UA           = parseAlg("R U' R U R U R U' R' U' R2");
const LBL_UB           = parseAlg("R2 U R U R' U' R' U' R' U R'");

function solveFallbackLBL(cube: Cubie): number[] {
  if (isSolvedCubie(cube)) return [];
  let c = makeCubie(cube);
  const seq: number[] = [];

  const applyOne = (m: number): void => {
    c = mulCubie(c, moveCubies[m]);
    seq.push(m);
  };
  const applyAlg = (alg: Uint8Array, k = 0): void => {
    const map = LBL_Y_FACE_MAP[k & 3];
    for (let i = 0; i < alg.length; i++) {
      const m = alg[i];
      applyOne(map[(m / 3) | 0] * 3 + (m % 3));
    }
  };
  const applyUTurn = (delta: number): void => {
    const d = delta & 3;
    if (d !== 0) applyOne(d - 1);
  };

  // Step 1: D-Cross (DF=5, DL=6, DB=7, DR=4; <= 32 moves)
  const dEdgeIds = [5, 6, 7, 4];
  const dEdgeUSlot = [1, 2, 3, 0];
  const dEdgeFace = [2, 4, 5, 1];
  const dSlotToFace = [0, 0, 0, 0, 1, 2, 4, 5];
  for (let k = 0; k < 4; k++) {
    const target = dEdgeIds[k];
    let pos = c.ep.indexOf(target);
    if (pos < 0 || (pos === target && c.eo[pos] === 0)) continue;
    if (pos >= 4 && pos <= 7) {
      applyOne(dSlotToFace[pos] * 3 + 1);
    } else if (pos >= 8) {
      applyAlg(LBL_D_EDGE_EXT_E, pos - 8);
    }
    pos = c.ep.indexOf(target);
    if (pos < 0 || pos >= 4) continue;
    applyUTurn((dEdgeUSlot[k] - pos) & 3);
    if (c.eo[dEdgeUSlot[k]] === 0) {
      applyOne(dEdgeFace[k] * 3 + 1);
    } else {
      applyAlg(LBL_D_EDGE_FLIP, k);
    }
  }

  // Step 2: D-Corners (DFR=4, DLF=5, DBL=6, DRB=7; <= 44 moves)
  for (let k = 0; k < 4; k++) {
    const target = 4 + k;
    let pos = c.cp.indexOf(target);
    if (pos < 0 || (pos === target && c.co[pos] === 0)) continue;
    if (pos >= 4) {
      applyAlg(LBL_D_CORNER_CO1, pos - 4);
    }
    pos = c.cp.indexOf(target);
    if (pos < 0 || pos >= 4) continue;
    applyUTurn((k - pos) & 3);
    const ori = c.co[k];
    if (ori === 0) applyAlg(LBL_D_CORNER_CO0, k);
    else if (ori === 1) applyAlg(LBL_D_CORNER_CO1, k);
    else applyAlg(LBL_D_CORNER_CO2, k);
  }

  // Step 3: E-Slice Edges (FR=8, FL=9, BL=10, BR=11; <= 68 moves)
  for (let k = 0; k < 4; k++) {
    const target = 8 + k;
    let pos = c.ep.indexOf(target);
    if (pos < 0 || (pos === target && c.eo[pos] === 0)) continue;
    if (pos >= 8) {
      applyAlg(LBL_E_RIGHT, pos - 8);
    }
    pos = c.ep.indexOf(target);
    if (pos < 0 || pos >= 4) continue;
    if ((c.eo[pos] ^ (k & 1)) === 0) {
      applyUTurn((k - pos) & 3);
      applyAlg(LBL_E_LEFT, k);
    } else {
      applyUTurn((((k + 1) & 3) - pos) & 3);
      applyAlg(LBL_E_RIGHT, k);
    }
  }

  // Step 4a: EOLL (orient U-edges; <= 12 moves)
  let badMask = (c.eo[0] << 0) | (c.eo[1] << 1) | (c.eo[2] << 2) | (c.eo[3] << 3);
  if (badMask === 0b1111) {
    applyAlg(LBL_EO_LINE, 0);
    badMask = (c.eo[0] << 0) | (c.eo[1] << 1) | (c.eo[2] << 2) | (c.eo[3] << 3);
  }
  if (badMask !== 0) {
    if (badMask === 0b1010) {
      applyAlg(LBL_EO_LINE, 0);
    } else if (badMask === 0b0101) {
      applyAlg(LBL_EO_LINE, 1);
    } else {
      for (let k = 0; k < 4; k++) {
        if (((badMask >> k) & 1) && ((badMask >> ((k + 1) & 3)) & 1)) {
          applyAlg(LBL_EO_L, k);
          break;
        }
      }
    }
  }

  // Step 4b: OCLL (orient U-corners; <= 14 moves)
  for (let step = 0; step < 3; step++) {
    let ok = 0;
    for (let i = 0; i < 4; i++) if (c.co[i] === 0) ok++;
    if (ok === 4) break;
    if (ok === 1) {
      let z = 0;
      for (let i = 0; i < 4; i++) if (c.co[i] === 0) { z = i; break; }
      if (c.co[(z + 1) & 3] === 2) applyAlg(LBL_SUNE, (z + 3) & 3);
      else applyAlg(LBL_ASUNE, (z + 1) & 3);
      break;
    } else if (ok === 0) {
      let k = 0;
      for (let i = 0; i < 4; i++) if (c.co[i] === 2) { k = (i + 3) & 3; break; }
      applyAlg(LBL_SUNE, k);
    } else {
      let k = 0;
      for (let i = 0; i < 4; i++) if (c.co[i] === 1) { k = (i + 3) & 3; break; }
      applyAlg(LBL_SUNE, k);
    }
  }

  // Step 4c: CPLL (permute U-corners via T-perm; <= 29 moves)
  for (let step = 0; step < 2; step++) {
    let solvedPairs = 0;
    let pairStart = -1;
    for (let i = 0; i < 4; i++) {
      if (((c.cp[(i + 1) & 3] - c.cp[i]) & 3) === 1) {
        solvedPairs++;
        pairStart = i;
      }
    }
    if (solvedPairs === 4) break;
    if (pairStart >= 0) {
      applyAlg(LBL_TPERM, (pairStart + 3) & 3);
      break;
    } else {
      applyAlg(LBL_TPERM, 0);
    }
  }
  const c0Pos = c.cp.indexOf(0);
  if (c0Pos >= 0 && c0Pos < 4) applyUTurn((0 - c0Pos) & 3);

  // Step 4d: EPLL (permute U-edges via Ua/Ub; <= 22 moves)
  for (let step = 0; step < 2; step++) {
    if (c.ep[0] === 0 && c.ep[1] === 1 && c.ep[2] === 2 && c.ep[3] === 3) break;
    let fixed = -1;
    for (let i = 0; i < 4; i++) if (c.ep[i] === i) { fixed = i; break; }
    if (fixed >= 0) {
      const k = (fixed + 1) & 3;
      if (c.ep[k] === ((k + 1) & 3)) applyAlg(LBL_UB, k);
      else applyAlg(LBL_UA, k);
      break;
    } else {
      applyAlg(LBL_UA, 0);
    }
  }

  return simplifyMoves(seq);
}

// ---------------------------------------------------------------------------
// 5b. Shared Deterministic Optimization Budget & Interruptible Two-Phase Engine
// ---------------------------------------------------------------------------
const INITIAL_SEARCH_GOAL = 27;
const FIRST_SOL_BUDGET_PER_PROBLEM = 3_000_000;
const TOTAL_BUDGET_PER_PROBLEM = 26_000_000;

// Tri-state return codes for interruptible Phase 2 and Phase 1 search
const P2_NONE = 0;
const P2_FOUND = 1;
const P2_ABORT = 2;

const SEARCH_DONE = 0;      // subtree/window exhaustively searched with no quota abort
const SEARCH_GOAL_CUT = 1;  // stopped because optimal target (<=14) met or depth exceeded subGoal
const SEARCH_ABORT = 2;     // stopped because work >= stopWork (incomplete; must NOT mark proven-no-solution)
const SEARCH_TIER_DROP = 3; // stopped because problem improved below current priority tier floor

interface WindowSpec {
  readonly post: number;
  readonly minD1: number;
  readonly maxD1: number;
  readonly weight: number;
}

// Existing Stage 2, Stage 3, Stage 4, and Stage 5 (short phase-2) sliding windows with reserved fixed shares
const OPT_WINDOWS: readonly WindowSpec[] = [
  // Stage 2 (Shallow sliding windows, indices 0..4)
  { post: 0, minD1: 11, maxD1: 11, weight: 15 },
  { post: 1, minD1: 11, maxD1: 11, weight: 15 },
  { post: 2, minD1:  0, maxD1:  9, weight: 20 },
  { post: 3, minD1:  0, maxD1:  8, weight: 25 },
  { post: 4, minD1:  0, maxD1:  7, weight: 25 },
  // Stage 3 (d1 + post = 12, indices 5..8)
  { post: 0, minD1: 12, maxD1: 12, weight: 20 },
  { post: 2, minD1: 10, maxD1: 10, weight: 25 },
  { post: 3, minD1:  9, maxD1:  9, weight: 25 },
  { post: 4, minD1:  8, maxD1:  8, weight: 30 },
  // Stage 4 (d1 + post = 13, cheapest-first, indices 9..13)
  { post: 3, minD1: 10, maxD1: 10, weight: 32 },
  { post: 4, minD1:  9, maxD1:  9, weight: 24 },
  { post: 1, minD1: 12, maxD1: 12, weight: 18 },
  { post: 2, minD1: 11, maxD1: 11, weight: 13 },
  { post: 0, minD1: 13, maxD1: 13, weight: 13 },
  // Stage 5 (d1 + post = 14 short phase-2 windows, indices 14..17):
  // confirmed gaps (4,10), (3,11), (2,12) plus measured Step-2 winner (5,9)
  { post: 4, minD1: 10, maxD1: 10, weight: 26 },
  { post: 3, minD1: 11, maxD1: 11, weight: 24 },
  { post: 2, minD1: 12, maxD1: 12, weight: 24 },
  { post: 5, minD1:  9, maxD1:  9, weight: 26 },
];

const STAGE2_WINS: readonly number[] = [0, 1, 2, 3, 4];
const STAGE3_WINS: readonly number[] = [5, 6, 7, 8];
const STAGE4_WINS: readonly number[] = [9, 10, 11, 12, 13];
const STAGE5_WINS: readonly number[] = [14, 15, 16, 17];
const ALL_OPT_WINS: readonly number[] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
const N_OPT_SLOTS = OPT_WINDOWS.length * 6;

interface BaseRot {
  readonly rot0: Cubie;
  readonly ax: number;
  readonly inv: boolean;
}

interface ProblemState {
  readonly id: string;
  readonly index: number;
  readonly cube: Cubie;
  readonly baseRots: readonly BaseRot[];
  readonly fallbackSol: readonly number[]; // immutable replay-verified backup
  bestSol: number[];                       // always replay-verified, replaced only by strictly shorter verified solution
  bestLen: number;
  workSpent: number;
  // Per-(window, frame) completion and truncation-resume state:
  readonly doneGoal: Int8Array;       // highest goal proven exhausted without abort (-1 = not done)
  readonly cursorGoal: Int8Array;     // goal at which resume cursor (cursorRoot, cursorTopMove) is valid (-1 = none)
  readonly cursorRoot: Int32Array;    // completed walkPostRange leaf count at <= cursorGoal
  readonly cursorTopMove: Uint8Array; // completed depth-0 P1 moves at cursorRoot (for single-d1 windows)
  readonly truncated: Uint16Array;    // count of quota truncations per (window, frame)
}

function createProblemState(id: string, index: number, cube: Cubie): ProblemState {
  const baseRots: BaseRot[] = [];
  const invC = invCubie(cube);
  for (const inv of [false, true]) {
    const src = inv ? invC : cube;
    for (let ax = 0; ax < 3; ax++) {
      const rot0 = ax === 0 ? src : mulCubie(mulCubie(axisRotInv[ax], src), axisRot[ax]);
      baseRots.push({ rot0, ax, inv });
    }
  }
  const fallback = isSolvedCubie(cube) ? [] : solveFallbackLBL(cube);
  const doneGoal = new Int8Array(N_OPT_SLOTS).fill(-1);
  const cursorGoal = new Int8Array(N_OPT_SLOTS).fill(-1);
  return {
    id,
    index,
    cube,
    baseRots,
    fallbackSol: fallback,
    bestSol: fallback.slice(),
    bestLen: fallback.length,
    workSpent: 0,
    doneGoal,
    cursorGoal,
    cursorRoot: new Int32Array(N_OPT_SLOTS),
    cursorTopMove: new Uint8Array(N_OPT_SLOTS),
    truncated: new Uint16Array(N_OPT_SLOTS),
  };
}

// Active search context (zero-allocation module-level state for hot inner loops)
let totalWork = 0;
let stopWork = 0;
let activeProb: ProblemState | null = null;
let curAx = 0;
let curInv = false;
let curPostLen = 0;
let curSearchGoal = INITIAL_SEARCH_GOAL;
let subGoal = INITIAL_SEARCH_GOAL;
let curStopBelowLen = 0;
let validSs = 0;
let validUd = 0;
let validRL = 0;
let validFB = 0;
let curRootIdx = 0;
let curTopMoveDone = 0;
let curTrackTopMove = false;

function recordSolution(d1: number, d2: number): void {
  const prob = activeProb!;
  const raw: number[] = [];
  for (let i = 0; i < d1; i++) raw.push(p1Moves[i]);
  for (let i = 0; i < d2; i++) raw.push(P2_TO_P1[p2Moves[i]]);
  for (let i = curPostLen - 1; i >= 0; i--) raw.push(postSuffix[i]);

  const simp = simplifyMoves(raw);
  if (simp.length >= prob.bestLen) return;

  const axBase = curAx * 18;
  const out = new Array<number>(simp.length);
  if (!curInv) {
    for (let i = 0; i < simp.length; i++) out[i] = axisUnmapMove[axBase + simp[i]];
  } else {
    for (let i = 0; i < simp.length; i++) out[i] = axisUnmapMove[axBase + INV_MOVE[simp[simp.length - 1 - i]]];
  }

  // Always replay-verify before replacing bestSol; partial/invalid paths can never overwrite it
  if (!verifySolution(prob.cube, out)) return;

  prob.bestSol = out;
  prob.bestLen = out.length;
  if (prob.bestLen - 1 < curSearchGoal) {
    curSearchGoal = prob.bestLen - 1;
    subGoal = curSearchGoal - curPostLen;
  }
}

function searchP2(
  cpCls: number,
  cpSym: number,
  udep: number,
  sp: number,
  rem: number,
  prevFace: number,
  depth: number,
  isFirst: boolean,
): number {
  if (rem === 0) return (cpCls === 0 && udep === 0 && sp === 0) ? P2_FOUND : P2_NONE;
  if (totalWork >= stopWork) return P2_ABORT;

  const moves = isFirst ? P2_FIRST_MOVES[prevFace] : P2_NEXT_MOVES[prevFace];
  const nrem = rem - 1;
  const cpClsBase = cpCls * 10;
  const cpSymBase = cpSym << 4;
  const p2SmBase = cpSym * 10;
  const uBase = udep * 10;
  const spBase = sp * 10;

  for (let i = 0; i < moves.length; i++) {
    if (totalWork >= stopWork) return P2_ABORT;
    totalWork++;
    const m2 = moves[i];
    const nsp = slicePermMove[spBase + m2];
    const nu = udepMove[uBase + m2];
    if (udepSlicePrun[nu * N_SP + nsp] > nrem) continue;

    const entry = cpSymMove10[cpClsBase + p2SymMoveT[p2SmBase + m2]];
    const ncpCls = entry >>> 4;
    const ncpSym = symMult[cpSymBase | (entry & 15)];

    if (cpSliceSymPrun[ncpCls * N_SP + slicePermConj[(nsp << 4) | ncpSym]] > nrem) continue;
    const p2Idx = ncpCls * N_UDEP + udepConj[(nu << 4) | ncpSym];
    if (((p2Prun[p2Idx >>> 1] >>> ((p2Idx & 1) << 2)) & 15) > nrem) continue;

    p2Moves[depth] = m2;
    const res = searchP2(ncpCls, ncpSym, nu, nsp, nrem, P2_FACE[m2], depth + 1, false);
    if (res !== P2_NONE) return res;
  }
  return P2_NONE;
}

function tryPhase2(d1: number, cp: number, lastFace: number): number {
  if (totalWork >= stopWork) return SEARCH_ABORT;
  const maxD2 = subGoal - d1;
  if (maxD2 < 0) return SEARCH_GOAL_CUT;

  while (validSs < d1) {
    ssStack[validSs + 1] = sliceSortedMove[ssStack[validSs] * 18 + p1Moves[validSs]];
    validSs++;
  }
  const sp = ssStack[d1];
  const cpEntry = cpRawToSym[cp];
  const cpCls = cpEntry >>> 4;
  const cpSym = cpEntry & 15;
  const hCpSp = cpSliceSymPrun[cpCls * N_SP + slicePermConj[(sp << 4) | cpSym]];
  if (hCpSp > maxD2) return SEARCH_DONE;

  while (validUd < d1) {
    const m = p1Moves[validUd];
    u4Stack[validUd + 1] = u4Move[u4Stack[validUd] * 18 + m];
    d4Stack[validUd + 1] = d4Move[d4Stack[validUd] * 18 + m];
    validUd++;
  }
  const udep = mergeU4D4[u4Stack[d1] * 24 + (d4Stack[d1] % 24)];
  const hUdSp = udepSlicePrun[udep * N_SP + sp];
  if (hUdSp > maxD2) return SEARCH_DONE;

  const p2Idx = cpCls * N_UDEP + udepConj[(udep << 4) | cpSym];
  const hCpUd = (p2Prun[p2Idx >>> 1] >>> ((p2Idx & 1) << 2)) & 15;
  if (hCpUd > maxD2) return SEARCH_DONE;

  let h = hCpSp;
  if (hUdSp > h) h = hUdSp;
  if (hCpUd > h) h = hCpUd;

  const prob = activeProb!;
  if (h === 0) {
    if (cp === 0 && udep === 0 && sp === 0) recordSolution(d1, 0);
    if (prob.bestLen <= 14 || d1 > subGoal) return SEARCH_GOAL_CUT;
    if (prob.bestLen < curStopBelowLen) return SEARCH_TIER_DROP;
    return SEARCH_DONE;
  }

  const limit = maxD2 < 16 ? maxD2 : 16;
  for (let d2 = h; d2 <= limit && d1 + d2 <= subGoal; d2++) {
    if (totalWork >= stopWork) return SEARCH_ABORT;
    const res = searchP2(cpCls, cpSym, udep, sp, d2, lastFace, 0, true);
    if (res === P2_ABORT) return SEARCH_ABORT;
    if (res === P2_FOUND) {
      recordSolution(d1, d2);
      if (prob.bestLen <= 14 || d1 > subGoal) return SEARCH_GOAL_CUT;
      if (prob.bestLen < curStopBelowLen) return SEARCH_TIER_DROP;
      return SEARCH_DONE;
    }
  }
  return SEARCH_DONE;
}

function searchP1(
  fs: number,
  sym: number,
  tw: number,
  cp: number,
  rem: number,
  prevFace: number,
  depth: number,
  startMoveIdx: number,
): number {
  if (totalWork >= stopWork) return SEARCH_ABORT;
  const prob = activeProb!;

  const fsBase = fs * 18;
  const symBase = sym << 4;
  const smBase = sym * 18;
  const twBase = tw * 18;
  const cpBase = cp * 18;
  const trackTop = depth === 0 && curTrackTopMove;

  if (rem === 1) {
    const moves = P1_LAST_MOVES[prevFace];
    for (let i = startMoveIdx; i < moves.length; i++) {
      if (totalWork >= stopWork) return SEARCH_ABORT;
      totalWork++;
      const m = moves[i];
      const entry = flipSliceSymMove[fsBase + symMoveT[smBase + m]];
      if ((entry >>> 4) !== 0 || twistMove[twBase + m] !== 0) {
        if (trackTop) curTopMoveDone = i + 1;
        continue;
      }
      p1Moves[depth] = m;
      if (validSs > depth) validSs = depth;
      if (validUd > depth) validUd = depth;
      const p2Res = tryPhase2(depth + 1, cpMove[cpBase + m], (m / 3) | 0);
      if (p2Res === SEARCH_ABORT) return SEARCH_ABORT;
      if (p2Res === SEARCH_TIER_DROP) return SEARCH_TIER_DROP;
      if (trackTop) curTopMoveDone = i + 1;
      if (p2Res === SEARCH_GOAL_CUT || prob.bestLen <= 14 || depth + 1 > subGoal) return SEARCH_GOAL_CUT;
      if (prob.bestLen < curStopBelowLen) return SEARCH_TIER_DROP;
    }
    return SEARCH_DONE;
  }

  const moves = P1_NEXT_MOVES[prevFace];
  const nrem = rem - 1;

  for (let i = startMoveIdx; i < moves.length; i++) {
    if (totalWork >= stopWork) return SEARCH_ABORT;
    totalWork++;
    const m = moves[i];
    const entry = flipSliceSymMove[fsBase + symMoveT[smBase + m]];
    const nfs = entry >>> 4;

    if (flipSlicePrun[nfs] > nrem) {
      if (trackTop) curTopMoveDone = i + 1;
      continue;
    }

    const ntw = twistMove[twBase + m];
    const remTotal = subGoal - depth - 1;
    let ncp = 0;

    if (remTotal < CORNER_CAP) {
      ncp = cpMove[cpBase + m];
      const ce = cpRawToSym[ncp];
      const cIdx = (ce >>> 4) * N_TWIST + twistConj[(ntw << 4) | (ce & 15)];
      if (((cornerPrun[cIdx >>> 1] >>> ((cIdx & 1) << 2)) & 15) > remTotal) {
        if (trackTop) curTopMoveDone = i + 1;
        continue;
      }
    }

    const nsym = symMult[symBase | (entry & 15)];
    if (nrem < P1_CAP) {
      const pIdx = nfs * N_TWIST + twistConj[(ntw << 4) | nsym];
      if (((p1Prun[pIdx >>> 1] >>> ((pIdx & 1) << 2)) & 15) > nrem) {
        if (trackTop) curTopMoveDone = i + 1;
        continue;
      }
    }

    if (remTotal >= CORNER_CAP) {
      ncp = cpMove[cpBase + m];
    }

    if (remTotal < P1_CAP) {
      while (validRL < depth) {
        const pm1 = rotMove1[p1Moves[validRL]];
        const pSym = rlSymStack[validRL];
        const pe = flipSliceSymMove[rlFsStack[validRL] * 18 + symMoveT[pSym * 18 + pm1]];
        rlFsStack[validRL + 1] = pe >>> 4;
        rlSymStack[validRL + 1] = symMult[(pSym << 4) | (pe & 15)];
        rlTwStack[validRL + 1] = twistMove[rlTwStack[validRL] * 18 + pm1];
        validRL++;
      }
      const m1 = rotMove1[m];
      const rSym = rlSymStack[depth];
      const re = flipSliceSymMove[rlFsStack[depth] * 18 + symMoveT[rSym * 18 + m1]];
      const rNfs = re >>> 4;
      if (flipSlicePrun[rNfs] > remTotal) {
        if (trackTop) curTopMoveDone = i + 1;
        continue;
      }
      const rNsym = symMult[(rSym << 4) | (re & 15)];
      const rNtw = twistMove[rlTwStack[depth] * 18 + m1];
      const rIdx = rNfs * N_TWIST + twistConj[(rNtw << 4) | rNsym];
      if (((p1Prun[rIdx >>> 1] >>> ((rIdx & 1) << 2)) & 15) > remTotal) {
        if (trackTop) curTopMoveDone = i + 1;
        continue;
      }

      while (validFB < depth) {
        const pm2 = rotMove2[p1Moves[validFB]];
        const pSym = fbSymStack[validFB];
        const pe = flipSliceSymMove[fbFsStack[validFB] * 18 + symMoveT[pSym * 18 + pm2]];
        fbFsStack[validFB + 1] = pe >>> 4;
        fbSymStack[validFB + 1] = symMult[(pSym << 4) | (pe & 15)];
        fbTwStack[validFB + 1] = twistMove[fbTwStack[validFB] * 18 + pm2];
        validFB++;
      }
      const m2 = rotMove2[m];
      const fSym = fbSymStack[depth];
      const fe = flipSliceSymMove[fbFsStack[depth] * 18 + symMoveT[fSym * 18 + m2]];
      const fNfs = fe >>> 4;
      if (flipSlicePrun[fNfs] > remTotal) {
        if (trackTop) curTopMoveDone = i + 1;
        continue;
      }
      const fNsym = symMult[(fSym << 4) | (fe & 15)];
      const fNtw = twistMove[fbTwStack[depth] * 18 + m2];
      const fIdx = fNfs * N_TWIST + twistConj[(fNtw << 4) | fNsym];
      if (((p1Prun[fIdx >>> 1] >>> ((fIdx & 1) << 2)) & 15) > remTotal) {
        if (trackTop) curTopMoveDone = i + 1;
        continue;
      }

      rlFsStack[depth + 1] = rNfs;
      rlSymStack[depth + 1] = rNsym;
      rlTwStack[depth + 1] = rNtw;
      validRL = depth + 1;
      fbFsStack[depth + 1] = fNfs;
      fbSymStack[depth + 1] = fNsym;
      fbTwStack[depth + 1] = fNtw;
      validFB = depth + 1;
    } else {
      if (validRL > depth) validRL = depth;
      if (validFB > depth) validFB = depth;
    }

    p1Moves[depth] = m;
    if (validSs > depth) validSs = depth;
    if (validUd > depth) validUd = depth;

    const childRes = searchP1(nfs, nsym, ntw, ncp, nrem, (m / 3) | 0, depth + 1, 0);
    if (childRes === SEARCH_ABORT) return SEARCH_ABORT;
    if (childRes === SEARCH_TIER_DROP) return SEARCH_TIER_DROP;
    if (trackTop) curTopMoveDone = i + 1;
    if (childRes === SEARCH_GOAL_CUT || prob.bestLen <= 14 || depth + rem > subGoal) return SEARCH_GOAL_CUT;
    if (prob.bestLen < curStopBelowLen) return SEARCH_TIER_DROP;
  }
  return SEARCH_DONE;
}

// Test one candidate cubie across Phase 1 depth range [minD1..maxD1] in ONE single visit
function runCubieRange(c: Cubie, minD1: number, maxD1: number, resumeTopMove: number): number {
  if (totalWork >= stopWork) return SEARCH_ABORT;
  const prob = activeProb!;
  if (prob.bestLen <= 14) return SEARCH_GOAL_CUT;
  if (prob.bestLen < curStopBelowLen) return SEARCH_TIER_DROP;

  totalWork++;
  subGoal = curSearchGoal - curPostLen;
  const effMax = maxD1 < subGoal ? maxD1 : subGoal;
  if (minD1 > effMax) return SEARCH_DONE;

  const sl = encodeSliceOnly(c.ep);
  const fs0 = flipSliceRawToSym[(sl << 11) | getFlip(c.eo)];
  const fsClass = fs0 >>> 4;
  if (flipSlicePrun[fsClass] > effMax) return SEARCH_DONE;
  const fsSym = fs0 & 15;
  const twist = getTwist(c.co);
  const pIdx0 = fsClass * N_TWIST + twistConj[(twist << 4) | fsSym];
  const h0 = (p1Prun[pIdx0 >>> 1] >>> ((pIdx0 & 1) << 2)) & 15;
  if (h0 > effMax) return SEARCH_DONE;

  const cp = encodePerm8(c.cp);
  if (subGoal < CORNER_CAP) {
    const rootCe = cpRawToSym[cp];
    const cIdx0 = (rootCe >>> 4) * N_TWIST + twistConj[(twist << 4) | (rootCe & 15)];
    if (((cornerPrun[cIdx0 >>> 1] >>> ((cIdx0 & 1) << 2)) & 15) > subGoal) return SEARCH_DONE;
  }

  mulCubieInto(axisRotInv[1], c, rotTmpA);
  mulCubieInto(rotTmpA, axisRot[1], rotTmp1);
  const fs1 = flipSliceRawToSym[(encodeSliceOnly(rotTmp1.ep) << 11) | getFlip(rotTmp1.eo)];
  const rlFs = fs1 >>> 4, rlSym = fs1 & 15, rlTwist = getTwist(rotTmp1.co);
  if (subGoal < P1_CAP) {
    const rIdx0 = rlFs * N_TWIST + twistConj[(rlTwist << 4) | rlSym];
    if (((p1Prun[rIdx0 >>> 1] >>> ((rIdx0 & 1) << 2)) & 15) > subGoal) return SEARCH_DONE;
  }

  mulCubieInto(axisRotInv[2], c, rotTmpA);
  mulCubieInto(rotTmpA, axisRot[2], rotTmp2);
  const fs2 = flipSliceRawToSym[(encodeSliceOnly(rotTmp2.ep) << 11) | getFlip(rotTmp2.eo)];
  const fbFs = fs2 >>> 4, fbSym = fs2 & 15, fbTwist = getTwist(rotTmp2.co);
  if (subGoal < P1_CAP) {
    const fIdx0 = fbFs * N_TWIST + twistConj[(fbTwist << 4) | fbSym];
    if (((p1Prun[fIdx0 >>> 1] >>> ((fIdx0 & 1) << 2)) & 15) > subGoal) return SEARCH_DONE;
  }

  const startD1 = h0 > minD1 ? h0 : minD1;
  ssStack[0] = encodeEdge4(c.ep, 8, true);
  u4Stack[0] = encodeEdge4(c.ep, 0, false);
  d4Stack[0] = encodeEdge4(c.ep, 4, false);
  rlFsStack[0] = rlFs;
  rlSymStack[0] = rlSym;
  rlTwStack[0] = rlTwist;
  fbFsStack[0] = fbFs;
  fbSymStack[0] = fbSym;
  fbTwStack[0] = fbTwist;

  for (let d1 = startD1; d1 <= maxD1; d1++) {
    subGoal = curSearchGoal - curPostLen;
    if (prob.bestLen <= 14) return SEARCH_GOAL_CUT;
    if (prob.bestLen < curStopBelowLen) return SEARCH_TIER_DROP;
    if (d1 > subGoal) break;
    if (totalWork >= stopWork) return SEARCH_ABORT;
    validSs = 0;
    validUd = 0;
    validRL = 0;
    validFB = 0;
    let res: number;
    if (d1 === 0) {
      res = (fsClass === 0 && twist === 0) ? tryPhase2(0, cp, 6) : SEARCH_DONE;
    } else {
      const startMove = curTrackTopMove ? resumeTopMove : 0;
      res = searchP1(fsClass, fsSym, twist, cp, d1, 6, 0, startMove);
    }
    if (res === SEARCH_ABORT) return SEARCH_ABORT;
    if (res === SEARCH_TIER_DROP) return SEARCH_TIER_DROP;
    if (res === SEARCH_GOAL_CUT) {
      if (prob.bestLen <= 14) return SEARCH_GOAL_CUT;
      if (prob.bestLen < curStopBelowLen) return SEARCH_TIER_DROP;
      // Otherwise d1 exceeded subGoal, so all larger d1 for this root also exceed subGoal
      break;
    }
  }
  return SEARCH_DONE;
}

function walkPostRange(
  src: Cubie,
  postIdx: number,
  postLen: number,
  prevFace: number,
  prevIsG1: boolean,
  minD1: number,
  maxD1: number,
  resumeRoot: number,
  resumeTopMove: number,
): number {
  const prob = activeProb!;
  if (prob.bestLen <= 14) return SEARCH_GOAL_CUT;
  if (prob.bestLen < curStopBelowLen) return SEARCH_TIER_DROP;
  if (totalWork >= stopWork) return SEARCH_ABORT;

  if (postIdx === postLen) {
    if (curRootIdx < resumeRoot) {
      curRootIdx++;
      return SEARCH_DONE;
    }
    const topStart = (curRootIdx === resumeRoot) ? resumeTopMove : 0;
    curTopMoveDone = topStart;
    const res = runCubieRange(src, minD1, maxD1, topStart);
    if (res === SEARCH_DONE) {
      curRootIdx++;
      curTopMoveDone = 0;
    }
    return res;
  }

  const isLast = postIdx === postLen - 1;
  const dst = postBuf[postIdx];
  if (isLast) {
    for (let i = 0; i < 8; i++) {
      const m = NON_G1_MOVES[i];
      const f = (m / 3) | 0;
      if (prevFace < 6 && (f === prevFace || (!prevIsG1 && f === prevFace + 3))) continue;
      if (curRootIdx < resumeRoot) {
        curRootIdx++;
        continue;
      }
      if (prob.bestLen <= 14) return SEARCH_GOAL_CUT;
      if (prob.bestLen < curStopBelowLen) return SEARCH_TIER_DROP;
      if (totalWork >= stopWork) return SEARCH_ABORT;
      postSuffix[postIdx] = m;
      mulCubieInto(moveCubies[m], src, dst);
      const topStart = (curRootIdx === resumeRoot) ? resumeTopMove : 0;
      curTopMoveDone = topStart;
      const res = runCubieRange(dst, minD1, maxD1, topStart);
      if (res === SEARCH_ABORT) return SEARCH_ABORT;
      if (res === SEARCH_TIER_DROP) return SEARCH_TIER_DROP;
      if (res === SEARCH_GOAL_CUT) return SEARCH_GOAL_CUT;
      curRootIdx++;
      curTopMoveDone = 0;
    }
    return SEARCH_DONE;
  }

  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    if (prevFace < 6 && (f === prevFace || f === prevFace + 3)) continue;
    postSuffix[postIdx] = m;
    mulCubieInto(moveCubies[m], src, dst);
    const res = walkPostRange(dst, postIdx + 1, postLen, f, IS_G1_MOVE[m] === 1, minD1, maxD1, resumeRoot, resumeTopMove);
    if (res !== SEARCH_DONE) return res;
  }
  return SEARCH_DONE;
}

// Untracked bounded window runner used in the guaranteed first-solution phase
function runFirstSolWindow(
  prob: ProblemState,
  postLen: number,
  minD1: number,
  maxD1: number,
  goalCap: number,
  maxBudget: number,
  stopBelowLen: number,
): void {
  if (prob.bestLen <= 14 || prob.bestLen < stopBelowLen || maxBudget <= 0) return;
  const initGoal = Math.min(goalCap, prob.bestLen - 1);
  if (minD1 + postLen > initGoal) return;

  activeProb = prob;
  curPostLen = postLen;
  curStopBelowLen = stopBelowLen;
  curTrackTopMove = false;
  const workBefore = totalWork;
  const winEnd = totalWork + maxBudget;

  for (let bi = 0; bi < 6; bi++) {
    if (prob.bestLen <= 14 || prob.bestLen < stopBelowLen || totalWork >= winEnd) break;
    const goal = Math.min(goalCap, prob.bestLen - 1);
    if (minD1 + postLen > goal) break;
    const b = prob.baseRots[bi];
    curAx = b.ax;
    curInv = b.inv;
    curSearchGoal = goal;
    subGoal = curSearchGoal - curPostLen;
    curRootIdx = 0;
    curTopMoveDone = 0;
    const share = Math.max(1, Math.floor((winEnd - totalWork) / (6 - bi)));
    stopWork = Math.min(winEnd, totalWork + share);
    walkPostRange(b.rot0, 0, postLen, 6, false, minD1, maxD1, 0, 0);
  }
  prob.workSpent += totalWork - workBefore;
}

// Phase 1: Guaranteed per-problem first-solution allocation (independent of all other problems)
function runFirstSolutionPhase(prob: ProblemState): void {
  if (prob.bestLen <= 14) return;
  const phaseEnd = totalWork + FIRST_SOL_BUDGET_PER_PROBLEM;

  // Sub-phase 1A: Warm-up d1=0..10 on post=0 and post=1 (reserved half of per-problem budget)
  const warmEnd = totalWork + Math.floor(FIRST_SOL_BUDGET_PER_PROBLEM * 0.5);
  const totalSlots = 22;
  let slotIdx = 0;
  for (let d1 = 0; d1 <= 10; d1++) {
    if (prob.bestLen <= 14 || totalWork >= warmEnd) break;
    const rem0 = totalSlots - slotIdx;
    const share0 = Math.max(1, Math.floor((warmEnd - totalWork) / rem0));
    runFirstSolWindow(prob, 0, d1, d1, INITIAL_SEARCH_GOAL, Math.min(warmEnd - totalWork, share0), 0);
    slotIdx++;

    if (prob.bestLen <= 14 || totalWork >= warmEnd) break;
    const rem1 = totalSlots - slotIdx;
    const share1 = Math.max(1, Math.floor((warmEnd - totalWork) / rem1));
    runFirstSolWindow(prob, 1, d1, d1, INITIAL_SEARCH_GOAL, Math.min(warmEnd - totalWork, share1), 0);
    slotIdx++;
  }

  // Sub-phase 1B: Deep first-hit rescue (d1=11..14 on post=0) ONLY if still above initial 27-move threshold;
  // guaranteed at least 50% of FIRST_SOL_BUDGET_PER_PROBLEM if Sub-phase 1A did not find <=27.
  for (let d1 = 11; prob.bestLen > INITIAL_SEARCH_GOAL && d1 <= 14; d1++) {
    if (totalWork >= phaseEnd) break;
    const remD = 15 - d1;
    const share = Math.max(1, Math.floor((phaseEnd - totalWork) / remD));
    runFirstSolWindow(prob, 0, d1, d1, INITIAL_SEARCH_GOAL, Math.min(phaseEnd - totalWork, share), INITIAL_SEARCH_GOAL + 1);
  }
}

function isWindowDoneForGoal(prob: ProblemState, winIdx: number, targetGoal: number): boolean {
  const win = OPT_WINDOWS[winIdx];
  if (win.minD1 + win.post > targetGoal) return true;
  const base = winIdx * 6;
  for (let bi = 0; bi < 6; bi++) {
    if (prob.doneGoal[base + bi] < targetGoal) return false;
  }
  return true;
}

function hasUnfinishedInList(prob: ProblemState, winIndices: readonly number[], goalCap: number): boolean {
  if (prob.bestLen <= 14) return false;
  const targetGoal = Math.min(goalCap, prob.bestLen - 1);
  for (let i = 0; i < winIndices.length; i++) {
    if (!isWindowDoneForGoal(prob, winIndices[i], targetGoal)) return true;
  }
  return false;
}

// Tracked optimization window runner: reserved fixed share per unfinished coordinate frame,
// clean resume cursors on truncation, and strict proven-completion recording only on SEARCH_DONE.
function runTrackedWindow(
  prob: ProblemState,
  winIdx: number,
  goalCap: number,
  maxBudget: number,
  stopBelowLen: number,
): void {
  if (prob.bestLen <= 14 || prob.bestLen < stopBelowLen || maxBudget <= 0) return;
  const win = OPT_WINDOWS[winIdx];
  const initGoal = Math.min(goalCap, prob.bestLen - 1);
  if (win.minD1 + win.post > initGoal) return;

  const base = winIdx * 6;
  const trackTop = win.minD1 === win.maxD1 && win.minD1 >= 1;
  activeProb = prob;
  curPostLen = win.post;
  curStopBelowLen = stopBelowLen;
  curTrackTopMove = trackTop;

  const workBefore = totalWork;
  const winEnd = totalWork + maxBudget;

  for (let bi = 0; bi < 6; bi++) {
    if (prob.bestLen <= 14 || prob.bestLen < stopBelowLen || totalWork >= winEnd) break;
    const targetGoal = Math.min(goalCap, prob.bestLen - 1);
    if (win.minD1 + win.post > targetGoal) break;
    const slot = base + bi;
    if (prob.doneGoal[slot] >= targetGoal) continue;

    let remFrames = 0;
    for (let bj = bi; bj < 6; bj++) {
      if (prob.doneGoal[base + bj] < targetGoal) remFrames++;
    }
    if (remFrames === 0) break;

    const frameShare = Math.max(1, Math.floor((winEnd - totalWork) / remFrames));
    stopWork = Math.min(winEnd, totalWork + frameShare);

    const b = prob.baseRots[bi];
    curAx = b.ax;
    curInv = b.inv;
    curSearchGoal = targetGoal;
    subGoal = curSearchGoal - curPostLen;

    let resumeRoot = 0;
    let resumeTopMove = 0;
    if (prob.cursorGoal[slot] >= curSearchGoal) {
      resumeRoot = prob.cursorRoot[slot];
      resumeTopMove = trackTop ? prob.cursorTopMove[slot] : 0;
    }

    curRootIdx = 0;
    curTopMoveDone = 0;
    const status = walkPostRange(b.rot0, 0, win.post, 6, false, win.minD1, win.maxD1, resumeRoot, resumeTopMove);
    const effGoal = curSearchGoal;

    if (status === SEARCH_DONE) {
      if (effGoal > prob.doneGoal[slot]) prob.doneGoal[slot] = effGoal;
    } else if (status === SEARCH_ABORT || status === SEARCH_TIER_DROP) {
      if (status === SEARCH_ABORT && prob.truncated[slot] < 65535) prob.truncated[slot]++;
      const madeProgress = curRootIdx > resumeRoot || (curRootIdx === resumeRoot && curTopMoveDone > resumeTopMove);
      const isTemporaryClamp = effGoal < prob.bestLen - 1;
      if (prob.cursorGoal[slot] < effGoal || (madeProgress && (!isTemporaryClamp || prob.cursorGoal[slot] <= effGoal))) {
        prob.cursorGoal[slot] = effGoal;
        prob.cursorRoot[slot] = curRootIdx;
        prob.cursorTopMove[slot] = trackTop ? curTopMoveDone : 0;
      }
      if (status === SEARCH_TIER_DROP) break;
    }
  }
  prob.workSpent += totalWork - workBefore;
}

// Run a stage's windows with reserved proportional shares so no early window can starve later windows
function runStageWindows(
  prob: ProblemState,
  winIndices: readonly number[],
  goalCap: number,
  stageBudget: number,
  stopBelowLen: number,
): void {
  if (prob.bestLen <= 14 || prob.bestLen < stopBelowLen || stageBudget <= 0) return;
  const stageEnd = totalWork + stageBudget;

  for (let i = 0; i < winIndices.length; i++) {
    if (prob.bestLen <= 14 || prob.bestLen < stopBelowLen || totalWork >= stageEnd) break;
    const targetGoal = Math.min(goalCap, prob.bestLen - 1);
    const w = winIndices[i];
    if (isWindowDoneForGoal(prob, w, targetGoal)) continue;

    let remWeight = 0;
    for (let j = i; j < winIndices.length; j++) {
      const wj = winIndices[j];
      if (!isWindowDoneForGoal(prob, wj, targetGoal)) remWeight += OPT_WINDOWS[wj].weight;
    }
    if (remWeight <= 0) break;

    const winShare = Math.max(1, Math.floor(((stageEnd - totalWork) * OPT_WINDOWS[w].weight) / remWeight));
    runTrackedWindow(prob, w, goalCap, Math.min(stageEnd - totalWork, winShare), stopBelowLen);
  }
}

// Run Stage 2 (if unfinished), Stage 3 (reserved up to 40%), Stage 4 (92% while Stage 5 is reserved on >=17-move
// targets, 100% until finished on <=16), and Stage 5 (8% reserved on >=17-move targets, 100% once Stage 4 completes)
function runOptSlice(
  prob: ProblemState,
  goalCap: number,
  sliceBudget: number,
  stopBelowLen: number,
): void {
  if (prob.bestLen <= 14 || prob.bestLen < stopBelowLen || sliceBudget <= 0) return;
  const sliceEnd = totalWork + sliceBudget;

  if (hasUnfinishedInList(prob, STAGE2_WINS, goalCap)) {
    const hasLater = hasUnfinishedInList(prob, STAGE3_WINS, goalCap)
      || hasUnfinishedInList(prob, STAGE4_WINS, goalCap)
      || hasUnfinishedInList(prob, STAGE5_WINS, goalCap);
    const s2Share = hasLater
      ? Math.max(1, Math.floor((sliceEnd - totalWork) * 0.15))
      : (sliceEnd - totalWork);
    runStageWindows(prob, STAGE2_WINS, goalCap, Math.min(sliceEnd - totalWork, s2Share), stopBelowLen);
  }
  if (prob.bestLen <= 14 || prob.bestLen < stopBelowLen || totalWork >= sliceEnd) return;

  const hasS3 = hasUnfinishedInList(prob, STAGE3_WINS, goalCap);
  const hasS4 = hasUnfinishedInList(prob, STAGE4_WINS, goalCap);
  const hasS5 = hasUnfinishedInList(prob, STAGE5_WINS, goalCap);
  if (hasS3) {
    const s3Budget = (hasS4 || hasS5)
      ? Math.max(1, Math.floor((sliceEnd - totalWork) * 0.40))
      : (sliceEnd - totalWork);
    runStageWindows(prob, STAGE3_WINS, goalCap, Math.min(sliceEnd - totalWork, s3Budget), stopBelowLen);
  }
  if (prob.bestLen <= 14 || prob.bestLen < stopBelowLen || totalWork >= sliceEnd) return;

  const hasS4b = hasUnfinishedInList(prob, STAGE4_WINS, goalCap);
  const hasS5b = hasUnfinishedInList(prob, STAGE5_WINS, goalCap);
  if (hasS4b) {
    const s4Budget = (hasS5b && prob.bestLen >= 17)
      ? Math.max(1, Math.floor((sliceEnd - totalWork) * 0.92))
      : (sliceEnd - totalWork);
    runStageWindows(prob, STAGE4_WINS, goalCap, Math.min(sliceEnd - totalWork, s4Budget), stopBelowLen);
  }
  if (prob.bestLen <= 14 || prob.bestLen < stopBelowLen || totalWork >= sliceEnd) return;

  if (hasUnfinishedInList(prob, STAGE5_WINS, goalCap)) {
    if (prob.bestLen >= 17 || !hasUnfinishedInList(prob, STAGE4_WINS, goalCap)) {
      runStageWindows(prob, STAGE5_WINS, goalCap, sliceEnd - totalWork, stopBelowLen);
    }
  }
}

// Spend a bounded optimization slice on a problem without skipping intermediate lengths:
// when bestLen >= 20, reserve 70% for step-down (bestLen - 1, e.g. trying 19) before an optional 30% goal-18 push.
function optimizeProblemSlice(
  prob: ProblemState,
  sliceBudget: number,
  stopBelowLen: number,
): void {
  if (prob.bestLen <= 14 || prob.bestLen < stopBelowLen || sliceBudget <= 0) return;
  const sliceEnd = totalWork + sliceBudget;

  if (prob.bestLen >= 20) {
    const stepDownBudget = Math.max(1, Math.floor(sliceBudget * 0.70));
    runOptSlice(prob, Math.min(INITIAL_SEARCH_GOAL, prob.bestLen - 1), Math.min(sliceEnd - totalWork, stepDownBudget), stopBelowLen);
    if (prob.bestLen >= 20 && totalWork < sliceEnd && hasUnfinishedInList(prob, ALL_OPT_WINS, 18)) {
      runOptSlice(prob, 18, sliceEnd - totalWork, stopBelowLen);
    }
  } else {
    runOptSlice(prob, prob.bestLen - 1, sliceEnd - totalWork, stopBelowLen);
  }
}

function solveAllProblems(problems: ProblemState[]): void {
  if (problems.length === 0) return;
  totalWork = 0;

  // Phase 1: Guaranteed independent first-solution allocation per problem (fixed problem order)
  for (let i = 0; i < problems.length; i++) {
    runFirstSolutionPhase(problems[i]);
  }

  // Phase 2: One shared deterministic optimization budget across all problems
  const totalWorkCap = TOTAL_BUDGET_PER_PROBLEM * problems.length;
  const optEndWork = totalWorkCap;
  if (totalWork >= optEndWork) return;

  // Step 2a: Shallow Stage 2 wave (W0..W4), longest current solutions first (ties by fixed problem order)
  const stage2WaveEnd = totalWork + Math.floor((optEndWork - totalWork) * 0.30);
  const stage2Visited = new Uint8Array(problems.length);
  while (totalWork < stage2WaveEnd) {
    let bestP: ProblemState | null = null;
    let remCount = 0;
    for (let i = 0; i < problems.length; i++) {
      const p = problems[i];
      if (stage2Visited[i] !== 0 || p.bestLen <= 14) continue;
      remCount++;
      if (bestP === null || p.bestLen > bestP.bestLen) bestP = p;
    }
    if (bestP === null) break;
    const cap = Math.min(4_000_000, Math.max(1, Math.floor((stage2WaveEnd - totalWork) / remCount)));
    runStageWindows(bestP, STAGE2_WINS, Math.min(INITIAL_SEARCH_GOAL, bestP.bestLen - 1), cap, 0);
    stage2Visited[bestP.index] = 1;
  }

  // Step 2b: Tier-by-tier optimization, longest current solutions first (>=20, 19, 18, 17, 16, 15), ties by problem order
  const runTier = (minLen: number, maxLen: number, perProbCap: number): void => {
    if (totalWork >= optEndWork) return;
    const candidates: ProblemState[] = [];
    for (let i = 0; i < problems.length; i++) {
      const p = problems[i];
      if (p.bestLen >= minLen && p.bestLen <= maxLen && hasUnfinishedInList(p, ALL_OPT_WINS, Math.min(INITIAL_SEARCH_GOAL, p.bestLen - 1))) {
        candidates.push(p);
      }
    }
    // Longest current solution first, ties by fixed problem index
    candidates.sort((a, b) => (b.bestLen - a.bestLen) || (a.index - b.index));
    for (let i = 0; i < candidates.length; i++) {
      if (totalWork >= optEndWork) break;
      const p = candidates[i];
      if (p.bestLen < minLen) continue;
      const remInTier = candidates.length - i;
      const slice = Math.min(perProbCap, Math.max(1, Math.floor((optEndWork - totalWork) / remInTier)));
      optimizeProblemSlice(p, slice, minLen);
    }
  };

  runTier(20, 10000, 44_000_000);
  runTier(19, 19, 44_000_000);
  runTier(18, 18, 44_000_000);
  runTier(17, 17, 20_000_000);
  runTier(16, 16, 9_000_000);
  runTier(15, 15, 4_000_000);

  // Step 2c: Surplus rounds from the shared budget, always prioritizing the longest remaining unfinished tier
  while (totalWork < optEndWork) {
    let topLen = 14;
    for (let i = 0; i < problems.length; i++) {
      const p = problems[i];
      if (p.bestLen > topLen && hasUnfinishedInList(p, ALL_OPT_WINS, Math.min(INITIAL_SEARCH_GOAL, p.bestLen - 1))) {
        topLen = p.bestLen;
      }
    }
    if (topLen <= 14) break;

    const group: ProblemState[] = [];
    for (let i = 0; i < problems.length; i++) {
      const p = problems[i];
      if (p.bestLen === topLen && hasUnfinishedInList(p, ALL_OPT_WINS, Math.min(INITIAL_SEARCH_GOAL, p.bestLen - 1))) {
        group.push(p);
      }
    }
    if (group.length === 0) break;

    const workBeforeRound = totalWork;
    for (let i = 0; i < group.length; i++) {
      if (totalWork >= optEndWork) break;
      const p = group[i];
      const remInGroup = group.length - i;
      const quantum = Math.min(8_000_000, Math.max(1, Math.floor((optEndWork - totalWork) / remInGroup)));
      optimizeProblemSlice(p, quantum, topLen);
    }
    if (totalWork === workBeforeRound) break;
  }
}

// ---------------------------------------------------------------------------
// 5c. Startup 4-Move Lookup Table & Post-Processing Solution Shortener
//     Deterministically enumerates all 46,756 canonical <=4-move HTM words
//     (46,741 unique states) into a 2.00 MiB open-addressed table keyed by
//     the exact 6-coordinate bijection (cp, twist, sliceSorted, flip, u4, d4).
// ---------------------------------------------------------------------------
const SOLVED_D4 = encodeEdge4(makeCubie().ep, 4, false); // 1656
const HT4_SIZE = 1 << 17; // 131,072 slots (~35.7% load factor)
const HT4_MASK = HT4_SIZE - 1;
const ht4KeyA = new Int32Array(HT4_SIZE);
const ht4KeyB = new Int32Array(HT4_SIZE);
const ht4KeyC = new Int32Array(HT4_SIZE);
const ht4Val = new Int32Array(HT4_SIZE).fill(-1);

function hashState4(kA: number, kB: number, kC: number): number {
  let h = Math.imul(kA ^ 0x9e3779b9, 0x85ebca6b);
  h = Math.imul(h ^ kB, 0xc2b2ae35);
  h = Math.imul(h ^ kC, 0x27d4eb2f);
  return ((h ^ (h >>> 16)) >>> 0) & HT4_MASK;
}

function lookupState4(kA: number, kB: number, kC: number): number {
  let slot = hashState4(kA, kB, kC);
  while (true) {
    const v = ht4Val[slot];
    if (v === -1) return -1;
    if (ht4KeyA[slot] === kA && ht4KeyB[slot] === kB && ht4KeyC[slot] === kC) return v;
    slot = (slot + 1) & HT4_MASK;
  }
}

function unpackMoves4(packed: number): number[] {
  const len = packed & 7;
  const out = new Array<number>(len);
  for (let i = 0; i < len; i++) out[i] = (packed >>> (3 + i * 5)) & 31;
  return out;
}

// Deterministic BFS build at startup (depths 0..4 in fixed canonical move order)
{
  const MAX_Q = 3600; // exact depths 0..3 count = 1 + 18 + 243 + 3240 = 3502
  const qCp = new Uint16Array(MAX_Q);
  const qTw = new Uint16Array(MAX_Q);
  const qFl = new Uint16Array(MAX_Q);
  const qSs = new Uint16Array(MAX_Q);
  const qU4 = new Uint16Array(MAX_Q);
  const qD4 = new Uint16Array(MAX_Q);
  const qVal = new Int32Array(MAX_Q);
  const qPf = new Uint8Array(MAX_Q);

  const s0 = hashState4(0, 0, SOLVED_D4);
  ht4KeyA[s0] = 0;
  ht4KeyB[s0] = 0;
  ht4KeyC[s0] = SOLVED_D4;
  ht4Val[s0] = 0;
  qD4[0] = SOLVED_D4;
  qPf[0] = 6;

  let head = 0;
  let tail = 1;
  while (head < tail) {
    const cp = qCp[head];
    const tw = qTw[head];
    const fl = qFl[head];
    const ss = qSs[head];
    const u4 = qU4[head];
    const d4 = qD4[head];
    const val = qVal[head];
    const pf = qPf[head];
    head++;

    const depth = val & 7;
    const nd = depth + 1;
    const moves = P1_NEXT_MOVES[pf];
    const cpBase = cp * 18;
    const twBase = tw * 18;
    const flBase = fl * 18;
    const ssBase = ss * 18;
    const u4Base = u4 * 18;
    const d4Base = d4 * 18;
    const shift = 3 + depth * 5;
    const valBase = (val & ~7) | nd;

    for (let i = 0; i < moves.length; i++) {
      const m = moves[i];
      const ncp = cpMove[cpBase + m];
      const ntw = twistMove[twBase + m];
      const nfl = flipMove[flBase + m];
      const nss = sliceSortedMove[ssBase + m];
      const nu4 = u4Move[u4Base + m];
      const nd4 = d4Move[d4Base + m];
      const kA = (ncp << 12) | ntw;
      const kB = (nss << 11) | nfl;
      const kC = (nu4 << 14) | nd4;
      const nval = valBase | (m << shift);

      let slot = hashState4(kA, kB, kC);
      let exists = false;
      while (true) {
        const cur = ht4Val[slot];
        if (cur === -1) break;
        if (ht4KeyA[slot] === kA && ht4KeyB[slot] === kB && ht4KeyC[slot] === kC) {
          exists = true;
          break;
        }
        slot = (slot + 1) & HT4_MASK;
      }
      if (!exists) {
        ht4KeyA[slot] = kA;
        ht4KeyB[slot] = kB;
        ht4KeyC[slot] = kC;
        ht4Val[slot] = nval;
        if (nd < 4) {
          qCp[tail] = ncp;
          qTw[tail] = ntw;
          qFl[tail] = nfl;
          qSs[tail] = nss;
          qU4[tail] = nu4;
          qD4[tail] = nd4;
          qVal[tail] = nval;
          qPf[tail] = (m / 3) | 0;
          tail++;
        }
      }
    }
  }
}

const SHORTENER_MITM_NODE_CAP = 2_000_000;
const shortenerXPath = new Uint8Array(8);
let shortenerNodes = 0;

function isShortenerPruned(cp: number, tw: number, fl: number, ss: number, maxDist: number): boolean {
  const sl = (ss / 24) | 0;
  const fs0 = flipSliceRawToSym[(sl << 11) | fl];
  const fsCls = fs0 >>> 4;
  if (flipSlicePrun[fsCls] > maxDist) return true;
  const pIdx = fsCls * N_TWIST + twistConj[(tw << 4) | (fs0 & 15)];
  if (((p1Prun[pIdx >>> 1] >>> ((pIdx & 1) << 2)) & 15) > maxDist) return true;
  const ce = cpRawToSym[cp];
  const cIdx = (ce >>> 4) * N_TWIST + twistConj[(tw << 4) | (ce & 15)];
  if (((cornerPrun[cIdx >>> 1] >>> ((cIdx & 1) << 2)) & 15) > maxDist) return true;
  return false;
}

function searchMitm4(
  cp: number,
  tw: number,
  fl: number,
  ss: number,
  u4: number,
  d4: number,
  rem: number,
  prevFace: number,
  depth: number,
  maxPLen: number,
): number[] | null {
  if (shortenerNodes >= SHORTENER_MITM_NODE_CAP) return null;
  shortenerNodes++;
  if (rem === 0) {
    const packed = lookupState4((cp << 12) | tw, (ss << 11) | fl, (u4 << 14) | d4);
    if (packed !== -1 && (packed & 7) <= maxPLen) {
      const repl = unpackMoves4(packed);
      for (let i = depth - 1; i >= 0; i--) repl.push(INV_MOVE[shortenerXPath[i]]);
      return simplifyMoves(repl);
    }
    return null;
  }
  if (isShortenerPruned(cp, tw, fl, ss, maxPLen + rem)) return null;

  const moves = P1_NEXT_MOVES[prevFace];
  const cpBase = cp * 18;
  const twBase = tw * 18;
  const flBase = fl * 18;
  const ssBase = ss * 18;
  const u4Base = u4 * 18;
  const d4Base = d4 * 18;
  const nrem = rem - 1;
  for (let i = 0; i < moves.length; i++) {
    if (shortenerNodes >= SHORTENER_MITM_NODE_CAP) return null;
    const m = moves[i];
    shortenerXPath[depth] = m;
    const hit = searchMitm4(
      cpMove[cpBase + m],
      twistMove[twBase + m],
      flipMove[flBase + m],
      sliceSortedMove[ssBase + m],
      u4Move[u4Base + m],
      d4Move[d4Base + m],
      nrem,
      (m / 3) | 0,
      depth + 1,
      maxPLen,
    );
    if (hit !== null) return hit;
  }
  return null;
}

function shortenProblemSolution(prob: ProblemState): void {
  if (prob.bestLen < 5) return;
  let cur = prob.bestSol.slice();
  shortenerNodes = 0;

  while (cur.length >= 5) {
    let improved = false;

    // Pass A: Direct 4-move lookup across every contiguous segment of length >= 5 (5..cur.length),
    // fixed scan order: start ascending (0..L-5), end ascending (start+5..L).
    for (let start = 0; start + 5 <= cur.length && !improved; start++) {
      let cp = 0, tw = 0, fl = 0, ss = 0, u4 = 0, d4 = SOLVED_D4;
      for (let end = start + 1; end <= cur.length; end++) {
        const m = cur[end - 1];
        cp = cpMove[cp * 18 + m];
        tw = twistMove[tw * 18 + m];
        fl = flipMove[fl * 18 + m];
        ss = sliceSortedMove[ss * 18 + m];
        u4 = u4Move[u4 * 18 + m];
        d4 = d4Move[d4 * 18 + m];
        const segLen = end - start;
        if (segLen < 5) continue;
        const packed = lookupState4((cp << 12) | tw, (ss << 11) | fl, (u4 << 14) | d4);
        if (packed !== -1 && (packed & 7) < segLen) {
          const repl = unpackMoves4(packed);
          const cand = simplifyMoves([...cur.slice(0, start), ...repl, ...cur.slice(end)]);
          if (cand.length < cur.length && verifySolution(prob.cube, cand)) {
            cur = cand;
            improved = true;
            break;
          }
        }
      }
    }
    if (improved) continue;

    // Pass B: Bounded deterministic MITM via the 4-move table for 6..9-move segments
    // (W * X = P => replace W by P * X^-1 of length <= segLen - 1), fixed order: xLen 1..4, segLen (5+xLen)..min(9,L), start 0..L-segLen.
    const maxMitmSeg = cur.length < 9 ? cur.length : 9;
    for (let xLen = 1; xLen <= 4 && !improved && shortenerNodes < SHORTENER_MITM_NODE_CAP; xLen++) {
      const minSeg = 5 + xLen;
      for (let segLen = minSeg; segLen <= maxMitmSeg && !improved && shortenerNodes < SHORTENER_MITM_NODE_CAP; segLen++) {
        const maxPLen = segLen - 1 - xLen < 4 ? segLen - 1 - xLen : 4;
        for (let start = 0; start + segLen <= cur.length && shortenerNodes < SHORTENER_MITM_NODE_CAP; start++) {
          let cp = 0, tw = 0, fl = 0, ss = 0, u4 = 0, d4 = SOLVED_D4;
          for (let i = 0; i < segLen; i++) {
            const m = cur[start + i];
            cp = cpMove[cp * 18 + m];
            tw = twistMove[tw * 18 + m];
            fl = flipMove[fl * 18 + m];
            ss = sliceSortedMove[ss * 18 + m];
            u4 = u4Move[u4 * 18 + m];
            d4 = d4Move[d4 * 18 + m];
          }
          const repl = searchMitm4(cp, tw, fl, ss, u4, d4, xLen, 6, 0, maxPLen);
          if (repl !== null && repl.length < segLen) {
            const cand = simplifyMoves([...cur.slice(0, start), ...repl, ...cur.slice(start + segLen)]);
            if (cand.length < cur.length && verifySolution(prob.cube, cand)) {
              cur = cand;
              improved = true;
              break;
            }
          }
        }
      }
    }

    if (!improved) break;
  }

  if (cur.length < prob.bestLen && verifySolution(prob.cube, cur)) {
    prob.bestSol = cur;
    prob.bestLen = cur.length;
  }
}

// ---------------------------------------------------------------------------
// 6. Entrypoint (Guaranteed exit 0 and solution file per problem; no throw paths)
// ---------------------------------------------------------------------------
const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const problemIds = readdirSync(INPUT_DIR).sort();
const problems: ProblemState[] = [];
for (let i = 0; i < problemIds.length; i++) {
  const id = problemIds[i];
  const facelets = readFileSync(join(INPUT_DIR, id, 'cube.txt'), 'utf8').trim();
  const cube = parseFacelets(facelets);
  problems.push(createProblemState(id, i, cube));
}

solveAllProblems(problems);

for (let i = 0; i < problems.length; i++) {
  shortenProblemSolution(problems[i]);
}

for (let i = 0; i < problems.length; i++) {
  const prob = problems[i];
  let outMoves: readonly number[];
  if (verifySolution(prob.cube, prob.bestSol)) {
    outMoves = prob.bestSol;
  } else if (verifySolution(prob.cube, prob.fallbackSol)) {
    outMoves = prob.fallbackSol;
  } else {
    outMoves = [];
  }
  const text = outMoves.map((m) => MOVE_NAMES[m]).join(' ') + '\n';
  mkdirSync(join(OUTPUT_DIR, prob.id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, prob.id, 'solution.txt'), text);
}
