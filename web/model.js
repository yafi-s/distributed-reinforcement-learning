/* The 1,006,272-parameter supervised grid checkpoint, decoded locally.
   Float32 weights, JavaScript double arithmetic, no remote resources. */
"use strict";
const GridModel = (() => {
  const D = 144, H = 36, STEPS = 10;
  const vec = n => new Float64Array(n);

  function unpack({binary, slices}) {
    const raw = atob(binary);
    const bytes = new Uint8Array(raw.length);
    for (let j = 0; j < raw.length; j++) bytes[j] = raw.charCodeAt(j);
    if (new Uint32Array(Uint8Array.from([1,0,0,0]).buffer)[0] !== 1) {
      for (let i = 0; i < bytes.length; i += 4) bytes.subarray(i,i+4).reverse();
    }
    const all = new Float32Array(bytes.buffer);
    if (all.length !== 1006272) throw Error("Grid checkpoint size changed");
    return Object.fromEntries(Object.entries(slices).map(([key,[i,n]]) => [key,all.subarray(i,i+n)]));
  }

  function norm(x, w, b) {
    let m = 0, v = 0;
    for (let j = 0; j < D; ++j) m += x[j];
    m /= D;
    for (let j = 0; j < D; ++j) v += (x[j]-m) * (x[j]-m);
    const z = 1 / Math.sqrt(v/D + 1e-5);
    const y = vec(D);
    for (let j = 0; j < D; ++j) y[j] = (x[j]-m)*z*w[j] + b[j];
    return y;
  }

  function linear(x, w, b = null) {
    const cols = x.length, n = w.length/cols, y = vec(n);
    for (let i = 0, k = 0; i < n; ++i) {
      let s = b ? b[i] : 0;
      for (let j = 0; j < cols; ++j) s += w[k++] * x[j];
      y[i] = s;
    }
    return y;
  }

  // Expand (Phi(x)-1/2)/phi(x) = x + x^3/3 + x^5/(3*5) + ...
  // Its terms have one sign. The omitted tail at |x| >= 8 is < 7e-16.
  function gelu(x) {
    if (x >= 8) return x;
    if (x <= -8) return 0;
    let s = x, term = x;
    for (let j = 3; j < 301; j += 2) {
      term *= x*x/j;
      const next = s + term;
      if (s === next) break;
      s = next;
    }
    return x * (0.5 + s*Math.exp(-x*x/2)/Math.sqrt(2*Math.PI));
  }

  function softmax(y) {
    const m = Math.max(...y);
    let s = 0;
    for (let i = 0; i < y.length; ++i) s += (y[i] = Math.exp(y[i] - m));
    for (let i = 0; i < y.length; ++i) y[i] /= s;
    return y;
  }

  function attention(qkv, prior) {
    const y = vec(D), n = prior.length;
    for (let h = 0; h < D; h += H) {
      const z = vec(n);
      for (let t = 0; t < n; ++t) {
        const row = prior[t];
        let dot = 0;
        for (let j = h; j < h + H; ++j) dot += qkv[j]*row[D+j];
        z[t] = dot / 6;
      }
      softmax(z);
      for (let t = 0; t < n; ++t) {
        const row = prior[t];
        for (let j = h; j < h + H; ++j) y[j] += z[t]*row[2*D+j];
      }
    }
    return y;
  }

  function decoder(weights) {
    // The per-step cache is immutable. Siblings reuse all earlier positions.
    function step(token, prev) {
      const x = vec(D), cache = [], pos = prev ? prev[0].length : 0;
      for (let j = 0; j < D; ++j) {
        x[j] = weights["word.weight"][D*token+j] + weights["position.weight"][D*pos+j];
      }
      for (let i = 0; i < 4; ++i) {
        const w = key => weights["layers."+i+"."+key];
        const a = norm(x, w("norm_attn.weight"), w("norm_attn.bias"));
        const qkv = linear(a, w("qkv.weight"));
        cache[i] = prev ? prev[i].concat([qkv]) : [qkv];
        const mix = linear(attention(qkv,cache[i]), w("mix.weight"));
        for (let j = 0; j < D; ++j) x[j] += mix[j];
        const b = norm(x, w("norm_mlp.weight"), w("norm_mlp.bias"));
        const hidden = linear(b,w("ffn.0.weight"),w("ffn.0.bias"));
        for (let j = 0; j < hidden.length; ++j) hidden[j] = gelu(hidden[j]);
        const add = linear(hidden,w("ffn.2.weight"),w("ffn.2.bias"));
        for (let j = 0; j < D; ++j) x[j] += add[j];
      }
      const out = norm(x,weights["output.0.weight"],weights["output.0.bias"]);
      return {cache, probs: Array.from(softmax(linear(out,weights["output.1.weight"])))};
    }

    return function board(prompt) {
      if (prompt.length !== 16 || prompt.some(v=>![0,1,2,3].includes(v)) ||
          [2,3].some(t=>prompt.filter(v=>v===t).length!==1)) throw Error("Bad maze");
      const p = prompt.slice(), start = p.indexOf(2);
      let node;
      for (const token of p) node = step(token,node?.cache);
      const root = {...node, pos: start, depth: 0, mass: 1};
      function resolve(q) {
        if (!q.probs) Object.assign(q, step(q.token,q.parentCache));
        return q;
      }
      function child(parent, a) {
        resolve(parent);
        if (!parent.branches) parent.branches = [];
        if (!parent.branches[a]) {
          const pos = parent.pos + [-4,1,4,-1][a];
          const edge = pos < 0 || pos >= 16 || Math.abs(pos%4 - parent.pos%4)>1;
          const reward = Number(!edge && p[pos] === 3);
          const depth = parent.depth + 1;
          const done = reward === 1 || edge || p[pos] === 1 || depth === STEPS;
          const mass = parent.mass * parent.probs[a];
          parent.branches[a] = {pos, depth, mass, reward, done,
            ...(done ? {} : {token:4+a,parentCache:parent.cache})};
        }
        return parent.branches[a];
      }

      function draw(tape) {
        const answers = [], rewards = [], lengths = [];
        for (const row of tape.draws) {
          let state = root, answer = "";
          do {
            resolve(state);
            let a = 0, sum = state.probs[0];
            const u = row[state.depth];
            while (a < 3 && sum <= u) sum += state.probs[++a];
            answer += "NESW"[a];
            state = child(state,a);
          } while (!state.done);
          answers.push(answer);
          rewards.push(state.reward);
          lengths.push(answer.length);
        }
        const order = Array.from({length:8},(_,i)=>i).sort((i,j)=>
          lengths[i] - lengths[j] || tape.tie[i] - tape.tie[j]);
        return {prompt:p.slice(),answers,rewards,lengths,early:order.slice(0,4).sort(),
          plan:tape.plan.slice(),coin:tape.coin};
      }

      // Best-first prefix integration. Each live prefix has at least one
      // further action. Assign its mass to success (or failure) on that next
      // action to bound the retained success count under fixed tie ranks.
      const frontier = [root], terminal = Array.from({length:STEPS},()=>[0,0]);
      let expanded = 0, paths = 0;
      function expand(count) {
        for (let step = 0; step < count && frontier.length; ++step) {
          let k = 0;
          for (let j = 1; j < frontier.length; ++j) {
            if (frontier[j].mass > frontier[k].mass) k = j;
          }
          const todo = frontier[k];
          frontier[k] = frontier[frontier.length-1];
          frontier.pop();
          expanded++;
          for (let a = 0; a < 4; a++) {
            const q = child(todo,a);
            if (q.done) { terminal[q.depth-1][q.reward] += q.mass; paths++; }
            else frontier.push(q);
          }
        }
        return frontier.length;
      }
      function laws() {
        const pessimistic = terminal.map(r=>r.slice()), optimistic = terminal.map(r=>r.slice());
        let remaining = 0;
        for (const q of frontier) {
          pessimistic[q.depth][0] += q.mass;
          optimistic[q.depth][1] += q.mass;
          remaining += q.mass;
        }
        return {pessimistic, optimistic, remaining, expanded, paths, open:frontier.length};
      }
      function predict(actions) {
        let q = root;
        for (const a of actions) {
          if (![0,1,2,3].includes(a)) throw Error("Unknown direction");
          q = child(q, a);
          if (q.done) throw Error("This route is already terminal");
        }
        return resolve(q).probs.slice();
      }
      return {draw, expand, laws, predict};
    };
  }
  return {unpack,decoder,gelu};
})();

if (typeof module !== "undefined") module.exports = GridModel;
