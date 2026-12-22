// A tiny behavior-cloning example: position on the table in, direction to move out.
// The table is 4/3 wide and 1 high.
const CUBE = [1.08, 0.5];
const HIDDEN = 32;

// Example demonstrations: all start on the left, in the middle of the table's height.
function exampleDemos() {
  return [0.3, 0.38, 0.46, 0.54, 0.62, 0.7].map((y0, k) => {
    const x0 = 0.12 + 0.07 * (k % 3), path = [];
    for (let i = 0; i <= 40; i++) {
      const t = i / 40, ease = t * t * (3 - 2 * t);
      path.push([x0 + (CUBE[0] - x0) * t, y0 + (CUBE[1] - y0) * ease - 0.16 * Math.sin(Math.PI * t)]);
    }
    return path;
  });
}

// Demonstrations become (position, direction) pairs. This is all the network ever sees.
function pairs(demos) {
  const out = [];
  for (const d of demos) {
    for (let i = 0; i < d.length - 1; i++) {
      const j = Math.min(i + 3, d.length - 1);  // look ahead a little, hand drawing is jittery
      const dx = d[j][0] - d[i][0], dy = d[j][1] - d[i][1], n = Math.hypot(dx, dy);
      if (n > 1e-4) out.push([d[i], [dx / n, dy / n]]);
    }
  }
  return out;
}

// Two hidden layers with tanh, trained with Adam.
function makeNet() {
  const sizes = [2, HIDDEN, HIDDEN, 2];
  const layers = sizes.slice(1).map((n, l) => {
    const m = sizes[l], w = new Float64Array(n * m), b = new Float64Array(n);
    const spread = l === 0 ? 1.5 : 1 / Math.sqrt(m);
    for (let i = 0; i < w.length; i++) w[i] = (Math.random() * 2 - 1) * spread;
    for (let i = 0; i < n; i++) b[i] = l === 0 ? Math.random() * 2 - 1 : 0;
    const zeros = (a) => new Float64Array(a.length);
    return { n, m, w, b, gw: zeros(w), gb: zeros(b), mw: zeros(w), vw: zeros(w), mb: zeros(b), vb: zeros(b) };
  });
  return { layers, step: 0 };
}

function forward(net, [x, y]) {
  const acts = [[(x - 0.67) * 2, (y - 0.5) * 2]];
  net.layers.forEach((L, l) => {
    const input = acts[l], out = new Array(L.n);
    for (let i = 0; i < L.n; i++) {
      let s = L.b[i];
      for (let j = 0; j < L.m; j++) s += L.w[i * L.m + j] * input[j];
      out[i] = l < net.layers.length - 1 ? Math.tanh(s) : s;
    }
    acts.push(out);
  });
  return acts;
}

function trainStep(net, data, batch = 32, rate = 0.004) {
  for (const L of net.layers) { L.gw.fill(0); L.gb.fill(0); }
  let loss = 0;
  for (let k = 0; k < batch; k++) {
    const [p, want] = data[Math.floor(Math.random() * data.length)];
    const acts = forward(net, p), out = acts[acts.length - 1];
    let grad = out.map((o, i) => o - want[i]);
    loss += grad.reduce((s, e) => s + e * e, 0) / batch;
    for (let l = net.layers.length - 1; l >= 0; l--) {
      const L = net.layers[l], input = acts[l], back = new Array(L.m).fill(0);
      for (let i = 0; i < L.n; i++) {
        L.gb[i] += grad[i] / batch;
        for (let j = 0; j < L.m; j++) {
          L.gw[i * L.m + j] += grad[i] * input[j] / batch;
          back[j] += grad[i] * L.w[i * L.m + j];
        }
      }
      grad = l > 0 ? back.map((g, j) => g * (1 - input[j] * input[j])) : back;
    }
  }
  net.step++;
  const c1 = 1 - Math.pow(0.9, net.step), c2 = 1 - Math.pow(0.999, net.step);
  const adam = (x, g, m, v) => {
    for (let i = 0; i < x.length; i++) {
      m[i] = 0.9 * m[i] + 0.1 * g[i];
      v[i] = 0.999 * v[i] + 0.001 * g[i] * g[i];
      x[i] -= rate * (m[i] / c1) / (Math.sqrt(v[i] / c2) + 1e-8);
    }
  };
  for (const L of net.layers) { adam(L.w, L.gw, L.mw, L.vw); adam(L.b, L.gb, L.mb, L.vb); }
  return loss;
}

function heading(net, p) {
  const acts = forward(net, p), [u, v] = acts[acts.length - 1], n = Math.hypot(u, v) || 1;
  return [u / n, v / n];
}

function near(p, demos) {
  let best = Infinity;
  for (const d of demos) for (const q of d) best = Math.min(best, Math.hypot(p[0] - q[0], p[1] - q[1]));
  return best;
}

// Follow the network's own directions until it reaches the cube, leaves the table or gives up.
function rollout(net, start) {
  const path = [start];
  for (let i = 0; i < 160; i++) {
    const p = path[path.length - 1], [u, v] = heading(net, p), q = [p[0] + 0.015 * u, p[1] + 0.015 * v];
    path.push(q);
    if (Math.hypot(q[0] - CUBE[0], q[1] - CUBE[1]) < 0.045) return { ok: true, path };
    if (q[0] < 0 || q[1] < 0 || q[0] > 4 / 3 || q[1] > 1) break;
  }
  return { ok: false, path };
}

// New starting points: close to where demonstrations began, and far from every demonstration.
function trial(net, demos, count = 40) {
  const inside = [], outside = [];
  for (let i = 0; i < count; i++) {
    const s = demos[i % demos.length][0], a = Math.random() * 2 * Math.PI, r = 0.05 * Math.sqrt(Math.random());
    const clamp = (v, hi) => Math.min(hi - 0.02, Math.max(0.02, v));
    inside.push(rollout(net, [clamp(s[0] + r * Math.cos(a), 4 / 3), clamp(s[1] + r * Math.sin(a), 1)]));
  }
  for (let i = 0; i < 4000 && outside.length < count; i++) {
    const p = [0.03 + Math.random() * 1.27, 0.03 + Math.random() * 0.94];
    if (near(p, demos) > 0.2) outside.push(rollout(net, p));
  }
  return { inside, outside };
}
