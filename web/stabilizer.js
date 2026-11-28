// Turns a stream of per-frame probabilities into a calm, committed answer.
//
// 1. Exponential moving average of the probabilities, with a time constant (not a frame count),
//    so it behaves the same at 15 and at 60 fps.
// 2. A number is shown only after it has led with at least `minProb` for `holdMs` without
//    interruption: a hand moving from 2 to 3 passes through shapes that look like nothing in
//    particular, and those in-between frames should never flash on screen.

export class Stabilizer {
  constructor({ tauMs = 150, minProb = 0.6, holdMs = 400 } = {}) {
    Object.assign(this, { tauMs, minProb, holdMs });
    this.reset();
  }

  reset() {
    this.p = null;
    this.lastT = null;
    this.candidate = null;
    this.since = null;
    this.committed = 0; // class index; 0 = no number
  }

  update(probs, tMs) {
    if (probs === null) { // no hand in view
      this.reset();
      return { committed: 0, smoothed: null, progress: 0 };
    }
    if (this.p === null) this.p = probs.slice();
    else {
      const a = 1 - Math.exp(-(tMs - this.lastT) / this.tauMs);
      this.p = this.p.map((v, i) => v + a * (probs[i] - v));
    }
    this.lastT = tMs;
    let best = 0;
    for (let i = 1; i < this.p.length; i++) if (this.p[i] > this.p[best]) best = i;
    const leader = this.p[best] >= this.minProb ? best : 0;
    if (leader !== this.candidate) { this.candidate = leader; this.since = tMs; }
    const held = tMs - this.since;
    if (held >= this.holdMs) this.committed = leader;
    const progress = leader === 0 ? 0 : Math.min(1, held / this.holdMs);
    return { committed: this.committed, smoothed: this.p, leader, progress };
  }
}
