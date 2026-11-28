// Same computation as src/yidaoshi/features.py (tests/test_web_parity.py checks they agree).
// Input: 21 landmarks [[x, y], ...] in pixels (image convention, y down).

const WRIST = 0;
const FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];
const KNUCKLES = [5, 9, 13, 17];
const EPS = 1e-6;

const norm = (x, y) => Math.hypot(x, y);

export function canonicalize(lm) {
  const p = lm.map(([x, y]) => [x - lm[WRIST][0], -(y - lm[WRIST][1])]); // wrist at 0, y up
  let size = 0;
  for (const k of KNUCKLES) size += norm(p[k][0], p[k][1]);
  size = Math.max(size / KNUCKLES.length, EPS);
  for (const q of p) { q[0] /= size; q[1] /= size; }
  const ang = Math.atan2(p[9][0], p[9][1]); // palm axis angle from +y
  const c = Math.cos(ang), s = Math.sin(ang);
  for (const q of p) {
    const x = q[0], y = q[1];
    q[0] = c * x - s * y;
    q[1] = s * x + c * y;
  }
  if (p[5][0] < p[17][0]) for (const q of p) q[0] = -q[0]; // index knuckle on the right
  return p;
}

function cosAt(a, b, c) {
  const ux = a[0] - b[0], uy = a[1] - b[1], vx = c[0] - b[0], vy = c[1] - b[1];
  return -(ux * vx + uy * vy) / (norm(ux, uy) * norm(vx, vy) + EPS);
}

const dist = (a, b) => norm(a[0] - b[0], a[1] - b[1]);

export function shapeFeatures(p) {
  const f = [];
  for (const q of p) f.push(q[0], q[1]);
  const straight = [], reach = [], bend1 = [], bend2 = [];
  for (const [a, b, c, d] of FINGERS) {
    const path = dist(p[a], p[b]) + dist(p[b], p[c]) + dist(p[c], p[d]);
    straight.push(dist(p[a], p[d]) / (path + EPS));
    reach.push(norm(p[d][0], p[d][1]));
    bend1.push(cosAt(p[a], p[b], p[c]));
    bend2.push(cosAt(p[b], p[c], p[d]));
  }
  f.push(...straight, ...reach, ...bend1, ...bend2);
  const t = p[4], i = p[8], m = p[12], pk = p[20];
  const tdx = p[4][0] - p[2][0], tdy = p[4][1] - p[2][1];
  const idx = p[8][0] - p[5][0], idy = p[8][1] - p[5][1];
  const cosTI = (tdx * idx + tdy * idy) / (norm(tdx, tdy) * norm(idx, idy) + EPS);
  f.push(dist(t, i), dist(t, m), dist(i, m), dist(t, pk), dist(t, p[13]), cosTI, dist(p[7], p[11]));
  return f;
}

export const featurize = (lm) => shapeFeatures(canonicalize(lm));
