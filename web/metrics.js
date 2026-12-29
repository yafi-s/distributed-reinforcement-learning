/* The explorer integrates over all four-subsets directly, independently
   of the Python learner's hypergeometric lookup tables. */
"use strict";

const Rollouts = (() => {
  const slots = Array.from({ length: 8 }, (_, i) => i);
  const plans = [];
  for (let mask = 0; mask < 256; mask++) {
    const plan = slots.filter(i => (mask >> i) & 1);
    if (plan.length === 4) plans.push(plan);
  }
  const sum = a => a.reduce((s, x) => s + x, 0);
  const mean = a => sum(a) / a.length;
  const members = (xs, ys) => xs.length === ys.length && xs.every(i => ys.includes(i));
  const omitted = (plan, head) => plan.filter(i => !head.includes(i));
  const average = rows => slots.map(i => mean(rows.map(r => r[i])));

  function group(rewards, subset) {
    const q = mean(subset.map(i => rewards[i]));
    const scale = 4 * Math.sqrt(q * (1 - q));
    return slots.map(i => !scale || !subset.includes(i) ? 0 : (rewards[i] - q) / scale);
  }

  function estimate(pool, method, coin = pool.coin, plan = pool.plan) {
    const { early, lengths, rewards } = pool;
    const tail = omitted(plan, early);
    const fast = group(rewards, early);
    let seen, weights;
    switch (method) {
      case "uniform":
        seen = plan;
        weights = group(rewards, plan);
        break;
      case "race":
        seen = early;
        weights = fast;
        break;
      case "census":
        seen = slots;
        weights = average(plans.map(p => group(rewards, p)));
        break;
      case "audit": {
        seen = coin ? early.concat(tail) : early;
        weights = fast.map(x => x / 2);
        if (coin) {
          const allowed = plans.filter(p => members(omitted(p, early), tail));
          const integrated = average(allowed.map(p => group(rewards, p)));
          weights = weights.map((b, i) => b + 2 * (integrated[i] - b));
        }
        break;
      }
      default: throw Error("Unknown policy");
    }
    const barrier = Math.max(...seen.map(i => lengths[i]));
    const cutoff = Math.max(...early.map(i => lengths[i]));
    const work = lengths.map((length, i) => seen.includes(i) ? length :
      method === "uniform" ? 0 : Math.min(cutoff, length));
    return { seen, weights, barrier, work, successes: sum(seen.map(i => rewards[i])), tokens: sum(work) };
  }

  function identity(pool) {
    const meanAudit = average(plans.flatMap(plan =>
      [false, true].map(coin => estimate(pool, "audit", coin, plan).weights)));
    const reference = estimate(pool, "census").weights;
    const error = Math.max(...reference.map((w, i) => Math.abs(w - meanAudit[i])));
    return { meanAudit, reference, error };
  }

  function risk(m, p, b) {
    if (!(p > 0 && p <= 1) || !Number.isFinite(b)) throw Error("Invalid probability or control");
    const c = m.target - 2 * b * m.inner + b * b * m.fast_sq;
    const cost = v => (v / p + (1 / p - 1) * c) / m.V;
    return {
      audit: cost(m.D),
      paired: cost(m.V),
      race: (m.target - 2 * m.inner + m.fast_sq) / m.V,
      work: (m.fast_work + p * (m.full_work - m.fast_work) / 2) / m.reference_work,
      barrier: p + (1 - p) * m.fast_span / m.reference_span,
    };
  }

  // Integrate events at the cutoff length, using counts rather than the
  // Python implementation's polynomial quadrature. Earlier and randomly
  // retained tied outcomes are conditionally independent binomials.
  const choose = (n, k) => {
    let c = 1;
    for (let i = 1; i <= k; i++) c = (c * (n - i + 1)) / i;
    return c;
  };
  function population(joint, n) {
    if (!Number.isInteger(n) || n < 4 || n > 16 ||
        joint.some(row => row.length !== 2 || row.some(x => !Number.isFinite(x) || x < 0)) ||
        Math.abs(sum(joint.flat()) - 1) > 1e-9) throw Error("Invalid response law");
    let prior = 0, good = 0, length = 0, barrier = 0, work = 0;
    const law = [0, 0, 0, 0, 0];
    const bin = (n, p, i) => choose(n, i) * p ** i * (1 - p) ** (n - i);
    joint.forEach(([lose, win], index) => {
      const t = index + 1, tie = lose + win;
      if (!tie) return;
      const after = Math.max(0, 1 - prior - tie);
      for (let h = 0; h < 4; h++) {
        if (h > 0 && !prior) continue;
        let mass = 0;
        for (let j = 4 - h; j <= n - h; j++) {
          mass += choose(n, h) * choose(n - h, j) * prior ** h * tie ** j * after ** (n - h - j);
        }
        barrier += t * mass;
        work += ((h ? h * length / prior : 0) + (n - h) * t) * mass;
        for (let i = 0; i <= h; i++) {
          for (let j = 0; j <= 4 - h; j++) {
            law[i+j] += mass * bin(h, prior ? good / prior : 0, i) * bin(4-h, win / tie, j);
          }
        }
      }
      length += t * tie;
      prior += tie;
      good += win;
    });
    if (Math.abs(sum(law) - 1) > 1e-9) throw Error("Lost race probability");
    return { law, barrier, work, mixed: sum(law.slice(1,-1)), success: good };
  }

  function paired(rows, comparison) {
    const [a, b] = comparison.split("-");
    const left = rows.filter(v => v.arm === a).sort((x, y) => x.seed - y.seed);
    const right = new Map(rows.filter(v => v.arm === b).map(r => [r.seed, r]));
    if (left.length !== right.size || !left.length) throw Error("Incomplete pairs");
    return left.map(x => {
      const y = right.get(x.seed);
      return { seed: x.seed, a: 100 * x.sampled, b: 100 * y.sampled,
        delta: 100 * (x.sampled - y.sampled), stepA: x.step, stepB: y.step };
    });
  }

  return { estimate, identity, plans, group, paired, risk, mean, slots, sum, population };
})();

if (typeof module !== "undefined") module.exports = Rollouts;
