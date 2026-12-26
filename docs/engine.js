// Chess rules, the neural net and the search. Runs in the page (for legal moves) and in a worker (for thinking).
// Squares are numbered 0 = a8 to 63 = h1, and pieces use the same order as the net's inputs.
const PIECES = 'rnbqkpPRNBQK';
const TYPE = [4, 2, 3, 5, 6, 1, 1, 4, 2, 3, 5, 6];      // 1 pawn, 2 knight, 3 bishop, 4 rook, 5 queen, 6 king
const START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const KNIGHT = [[1, 2], [2, 1], [2, -1], [1, -2], [-1, -2], [-2, -1], [-2, 1], [-1, 2]];
const DIAG = [[1, 1], [1, -1], [-1, 1], [-1, -1]];
const LINE = [[1, 0], [-1, 0], [0, 1], [0, -1]];
const ALL = [...LINE, ...DIAG];
const isWhite = p => p >= 6;
const squareName = s => 'abcdefgh'[s & 7] + (8 - (s >> 3));

// moves are packed into one number: from, to, and the promotion piece (0 = none)
const mv = (from, to, promo = 0) => from | to << 6 | promo << 12;
const from = m => m & 63, to = m => m >> 6 & 63, promo = m => m >> 12;

// ---------- positions ----------
function parseFen(fen) {
  const [rows, turn, castle, ep, half] = fen.split(' ');
  const b = new Int8Array(64).fill(-1);
  let s = 0;
  for (const c of rows) {
    if (c >= '1' && c <= '8') s += +c;
    else if (c !== '/') b[s++] = PIECES.indexOf(c);
  }
  let rights = 0;
  for (const c of castle) rights |= { K: 1, Q: 2, k: 4, q: 8 }[c] || 0;
  return { b, white: turn === 'w', rights, ep: ep === '-' ? -1 : 'abcdefgh'.indexOf(ep[0]) + 8 * (8 - ep[1]),
           half: +(half || 0), kings: [b.indexOf(4), b.indexOf(11)], keys: [] };
}

function key(pos) {                                     // identifies a position, to spot repeats
  let h = pos.white ? 7 : 3, k = pos.rights * 31 + pos.ep + 1;
  for (let i = 0; i < 64; i++) {
    h = Math.imul(h ^ (pos.b[i] + 2), 16777619);
    k = Math.imul(k + pos.b[i] + 3, 1540483477) ^ (k >>> 13);
  }
  return (h >>> 0) * 1048576 + ((k >>> 0) & 1048575);
}

function attacked(pos, sq, byWhite) {
  const b = pos.b, r = sq >> 3, c = sq & 7, side = byWhite ? 6 : 0;
  const at = (y, x) => (y | x) & ~7 ? -1 : b[y * 8 + x];
  const mine = p => p >= 0 && isWhite(p) === byWhite;
  const py = r + (byWhite ? 1 : -1), pawn = byWhite ? 6 : 5;
  if (at(py, c - 1) === pawn || at(py, c + 1) === pawn) return true;
  for (const [y, x] of KNIGHT) if (at(r + y, c + x) === (side ? 8 : 1)) return true;
  for (let d = 0; d < 8; d++) {
    const [y, x] = ALL[d];
    for (let n = 1; n < 8; n++) {
      const yy = r + y * n, xx = c + x * n;
      if ((yy | xx) & ~7) break;
      const p = b[yy * 8 + xx];
      if (p < 0) continue;
      if (mine(p)) {
        const t = TYPE[p];
        if (t === 5 || (n === 1 && t === 6) || t === (d < 4 ? 4 : 3)) return true;
      }
      break;
    }
  }
  return false;
}
const inCheck = pos => attacked(pos, pos.kings[+pos.white], !pos.white);

function pseudo(pos) {
  const { b, white } = pos, out = [];
  for (let s = 0; s < 64; s++) {
    const p = b[s];
    if (p < 0 || isWhite(p) !== white) continue;
    const r = s >> 3, c = s & 7, t = TYPE[p];
    if (t === 1) {
      const dir = white ? -1 : 1, last = white ? 0 : 7, base = white ? 7 : 0;
      const add = q => {
        if (q >> 3 === last) for (const n of [3, 0, 2, 1]) out.push(mv(s, q, base + n + 1));   // Q R B N
        else out.push(mv(s, q));
      };
      const one = s + 8 * dir;
      if (b[one] < 0) {
        add(one);
        if (r === (white ? 6 : 1) && b[one + 8 * dir] < 0) out.push(mv(s, one + 8 * dir));
      }
      for (const x of [c - 1, c + 1]) {
        if (x < 0 || x > 7) continue;
        const q = (r + dir) * 8 + x;
        if ((b[q] >= 0 && isWhite(b[q]) !== white) || q === pos.ep) add(q);
      }
      continue;
    }
    const dirs = t === 2 ? KNIGHT : t === 3 ? DIAG : t === 4 ? LINE : ALL;
    for (const [y, x] of dirs)
      for (let n = 1; n < 8; n++) {
        const yy = r + y * n, xx = c + x * n;
        if ((yy | xx) & ~7) break;
        const q = yy * 8 + xx;
        if (b[q] < 0) out.push(mv(s, q));
        else { if (isWhite(b[q]) !== white) out.push(mv(s, q)); break; }
        if (t === 2 || t === 6) break;
      }
    if (t === 6) {
      const k = white ? 60 : 4, [short, long] = white ? [1, 2] : [4, 8], safe = q => !attacked(pos, q, !white);
      if (s === k && pos.rights & (short | long) && safe(k)) {
        if (pos.rights & short && b[k + 1] < 0 && b[k + 2] < 0 && safe(k + 1)) out.push(mv(k, k + 2));
        if (pos.rights & long && b[k - 1] < 0 && b[k - 2] < 0 && b[k - 3] < 0 && safe(k - 1)) out.push(mv(k, k - 2));
      }
    }
  }
  return out;
}

const KEEP = new Uint8Array(64).fill(15);               // which castling rights survive a move touching a square
KEEP[60] = 12; KEEP[63] = 14; KEEP[56] = 13; KEEP[4] = 3; KEEP[7] = 11; KEEP[0] = 7;

function make(pos, m) {
  const { b, white } = pos, f = from(m), t = to(m), p = b[f], type = TYPE[p];
  const undo = [m, p, b[t], pos.rights, pos.ep, pos.half, -1];
  pos.keys.push(key(pos));
  pos.half = type === 1 || b[t] >= 0 ? 0 : pos.half + 1;
  if (type === 1 && t === pos.ep) { undo[6] = t + (white ? 8 : -8); b[undo[6]] = -1; }
  b[f] = -1;
  b[t] = promo(m) ? promo(m) - 1 : p;
  if (type === 6) {
    pos.kings[+white] = t;
    if (t - f === 2) { b[t - 1] = b[t + 1]; b[t + 1] = -1; }
    if (f - t === 2) { b[t + 1] = b[t - 2]; b[t - 2] = -1; }
  }
  pos.ep = type === 1 && Math.abs(t - f) === 16 ? (f + t) / 2 : -1;
  pos.rights &= KEEP[f] & KEEP[t];
  pos.white = !white;
  return undo;
}

function unmake(pos, [m, p, taken, rights, ep, half, epSquare]) {
  const { b } = pos, f = from(m), t = to(m);
  pos.white = !pos.white;
  pos.keys.pop();
  b[f] = p; b[t] = taken;
  if (epSquare >= 0) b[epSquare] = pos.white ? 5 : 6;
  if (TYPE[p] === 6) {
    pos.kings[+pos.white] = f;
    if (t - f === 2) { b[t + 1] = b[t - 1]; b[t - 1] = -1; }
    if (f - t === 2) { b[t - 2] = b[t + 1]; b[t + 1] = -1; }
  }
  pos.rights = rights; pos.ep = ep; pos.half = half;
}

function legalMoves(pos) {
  return pseudo(pos).filter(m => {
    const u = make(pos, m), ok = !attacked(pos, pos.kings[+!pos.white], pos.white);
    unmake(pos, u);
    return ok;
  });
}

function tooFewPieces(pos) {
  let knights = 0, bishops = [0, 0];
  for (let s = 0; s < 64; s++) {
    const t = pos.b[s] < 0 ? 0 : TYPE[pos.b[s]];
    if (t === 1 || t === 4 || t === 5) return false;
    if (t === 2) knights++;
    if (t === 3) bishops[(s >> 3) + s & 1]++;
  }
  const b = bishops[0] + bishops[1];
  return knights + b <= 1 || (!knights && (!bishops[0] || !bishops[1]));
}
const repeats = pos => { const k = key(pos); return pos.keys.filter(x => x === k).length; };

// ---------- the net: 769 inputs, 256, 256, 1 ----------
let net = null;
function loadNet(buffer) {
  const f = new Float32Array(buffer);
  let i = 0;
  const take = n => f.subarray(i, i += n);
  net = { W1: take(769 * 256), b1: take(256), W2: take(256 * 256), b2: take(256), W3: take(256), b3: take(1) };
}
const h1 = new Float32Array(256), h2 = new Float32Array(256);

function evaluate(pos) {                                // score in pawns, + is good for White
  const { W1, b1, W2, b2, W3, b3 } = net;
  h1.set(b1); h2.set(b2);
  const add = x => { for (let j = 0, o = x * 256; j < 256; j++) h1[j] += W1[o + j]; };
  for (let s = 0; s < 64; s++) if (pos.b[s] >= 0) add(s * 12 + pos.b[s]);
  if (pos.white) add(768);
  for (let j = 0; j < 256; j++) {
    const a = h1[j];
    if (a > 0) for (let k = 0, o = j * 256; k < 256; k++) h2[k] += a * W2[o + k];
  }
  let out = b3[0];
  for (let k = 0; k < 256; k++) if (h2[k] > 0) out += h2[k] * W3[k];
  return 2.5 * out;
}

// ---------- search ----------
let nodes = 0;
const typeAt = (pos, s) => pos.b[s] < 0 ? 0 : TYPE[pos.b[s]];
const order = (pos, m) => typeAt(pos, from(m)) - 10 * typeAt(pos, to(m));       // big captures first
const isCapture = (pos, m) => pos.b[to(m)] >= 0 || (TYPE[pos.b[from(m)]] === 1 && to(m) === pos.ep);
const sorted = (pos, moves) => moves.map(m => [order(pos, m), m]).sort((a, b) => a[0] - b[0]).map(x => x[1]);

function search(pos, depth, alpha, beta, ply) {         // score for the side to move
  nodes++;
  if (tooFewPieces(pos) || pos.half >= 100 || repeats(pos)) return 0;
  const check = inCheck(pos);
  let moves = legalMoves(pos), best = -9999;
  if (!moves.length) return check ? ply - 1000 : 0;     // checkmate or stalemate
  if (depth <= 0 && !check) {                           // out of depth: only finish trades
    best = pos.white ? evaluate(pos) : -evaluate(pos);
    if (best >= beta) return best;
    alpha = Math.max(alpha, best);
    moves = moves.filter(m => isCapture(pos, m));
  }
  for (const m of sorted(pos, moves)) {
    const u = make(pos, m);
    const score = -search(pos, depth - 1, -beta, -alpha, ply + 1);
    unmake(pos, u);
    best = Math.max(best, score);
    alpha = Math.max(alpha, best);
    if (alpha >= beta) break;                           // the other side would avoid this line
  }
  return best;
}

function think(pos, depth) {                            // best move, and the score from White's side
  let moves = sorted(pos, legalMoves(pos)), best, score;
  nodes = 0;
  for (let d = 1; d <= depth; d++) {
    score = -9999;
    for (const m of moves) {
      const u = make(pos, m);
      const s = -search(pos, d - 1, -9999, -score, 1);
      unmake(pos, u);
      if (s > score) { score = s; best = m; }
    }
    moves = [best, ...moves.filter(m => m !== best)];   // try the best move first next time
    if (score > 900) break;                             // found a forced mate
  }
  return { move: best, score: pos.white ? score : -score, nodes };
}

if (typeof WorkerGlobalScope !== 'undefined') {
  const ready = fetch('net.bin').then(r => { if (!r.ok) throw 0; return r.arrayBuffer(); }).then(loadNet)
    .then(() => postMessage({ ready: true }), () => postMessage({ failed: true }));
  onmessage = async ({ data }) => {
    await ready;
    const pos = parseFen(START);
    data.moves.forEach(m => make(pos, m));
    const t = performance.now(), result = think(pos, data.depth);
    postMessage({ ...result, id: data.id, ms: performance.now() - t });
  };
}
if (typeof module !== 'undefined') module.exports = { parseFen, legalMoves, make, unmake, evaluate, think, loadNet, search, inCheck, squareName, from, to, promo, PIECES, START };
