// Forward pass of the exported MLP (web/model.json): standardise -> [Linear -> GELU]* -> Linear.
// Plain JavaScript, no ML library: the network has a few thousand weights.

function erf(x) {
  // Abramowitz & Stegun 7.1.26, max error 1.5e-7
  const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
    + 0.254829592) * t * Math.exp(-a * a);
  return s * y;
}

const gelu = (x) => 0.5 * x * (1 + erf(x / Math.SQRT2));

export class Model {
  constructor(spec) {
    this.spec = spec;
    this.classes = spec.classes;
  }

  static async load(url) {
    const r = await fetch(url);
    return new Model(await r.json());
  }

  logits(features) {
    const { mean, std, layers } = this.spec;
    // the network may use only the first features (e.g. the 42 coordinates)
    let h = features.slice(0, mean.length).map((v, i) => (v - mean[i]) / std[i]);
    layers.forEach((L, k) => {
      const out = new Array(L.b.length);
      for (let o = 0; o < L.b.length; o++) {
        let s = L.b[o];
        const row = L.W[o];
        for (let i = 0; i < h.length; i++) s += row[i] * h[i];
        out[o] = k < layers.length - 1 ? gelu(s) : s;
      }
      h = out;
    });
    return h;
  }

  probabilities(features) {
    const z = this.logits(features).map((v) => v / this.spec.temperature);
    const m = Math.max(...z);
    const e = z.map((v) => Math.exp(v - m));
    const sum = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / sum);
  }
}
