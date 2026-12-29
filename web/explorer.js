/* Offline, local-only experiment explorer. The embedded dataset is produced by
   scripts.site from verified numeric evidence and our two synthetic tasks. */
"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const E = JSON.parse($("data").textContent);
  const label = arm => E.labels[arm];
  const R = Rollouts;
  const set = (id, value) => { $(id).textContent = value; };
  // Keep the row label and keyboard access when a data table is wider
  // than its viewport. Disclosures can change that width on first open.
  function tableEdges(area) {
    const room = area.scrollWidth - area.clientWidth;
    const wide = room > 1 && area.clientWidth > 0;
    const current = area.querySelector("table");
    area.classList.toggle("more", wide && area.scrollLeft + 1 < room);
    area.classList.toggle("shifted", wide && area.scrollLeft > 1);
    if (wide && current) {
      area.setAttribute("tabindex", "0");
      area.setAttribute("role", "region");
      area.setAttribute("aria-label", current.getAttribute("aria-label") + ". Scroll horizontally for all columns.");
    } else {
      for (const attr of ["tabindex", "role", "aria-label"]) area.removeAttribute(attr);
    }
  }
  const sizes = new ResizeObserver(entries => entries.forEach(e => tableEdges(e.target)));
  document.querySelectorAll(".scroll").forEach(area => {
    sizes.observe(area);
    area.addEventListener("scroll", () => tableEdges(area), {passive: true});
  });
  const put = (id, html) => {
    const el = $(id);
    el.innerHTML = html;
    if (el.classList.contains("scroll")) tableEdges(el);
  };
  const on = (id, fn, event = "change") => $(id).addEventListener(event, fn);
  const fmt = (x, decimals = 2) => new Intl.NumberFormat("en-US",
    { minimumFractionDigits: decimals, maximumFractionDigits: decimals }).format(x).replace("-", "−");
  const signed = (x, d = 2) => Math.abs(x) < 0.5 / (10 ** d) ? fmt(0, d) : (x > 0 ? "+" : "") + fmt(x, d);
  const bounds = (row, d = 2) => `[${signed(row.lower, d)}, ${signed(row.upper, d)}]`;
  const ratio = x => `${fmt(x)}×`;
  const option = (value, text) => `<option value="${value}">${text}</option>`;
  const armOrder = ["uniform", "replica", "race", "audit"];

  function table(title, heads, rows) {
    const header = heads.map(h => `<th scope="col">${h}</th>`).join("");
    const body = rows.map(row =>
      `<tr><th scope="row">${row[0]}</th>${row.slice(1).map(x => `<td>${x}</td>`).join("")}</tr>`).join("");
    return `<table aria-label="${title}"><thead><tr>${header}</tr></thead><tbody>${body}</tbody></table>`;
  }

  function buttons(id, callback) {
    $(id).querySelectorAll("button").forEach(b => {
      b.addEventListener("click", () => {
        $(id).querySelectorAll("button").forEach(v => v.setAttribute("aria-pressed", String(v === b)));
        callback(b.dataset.value);
      });
    });
  }

  function download() {
    const anchor = document.createElement("a");
    const src = URL.createObjectURL(new Blob([JSON.stringify(E, null, 2)], { type: "application/json" }));
    anchor.href = src;
    anchor.download = "hedged-rollouts-explorer.json";
    document.body.append(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(src), 4000);
  }
  on("download", download, "click");
  on("download2", download, "click");

  // A real model rollout. The full answers are visible to the reader, while
  // the statistic only uses its own observed subset and the preselected plan.
  let method = "race", focus = 2, pool;
  let local = null, engine, browserData, tool = 1;
  function puzzle() {
    const grid = $("task").value === "grid";
    const p = pool.prompt;
    const moves = pool.answers[focus];
    const success = Boolean(pool.rewards[focus]);
    $("board").parentElement.classList.toggle("math", !grid);
    if (grid) {
      const cell = i => [24 + 48 * (i % 4), 24 + 48 * Math.floor(i / 4)];
      const cells = p.map((v, i) => {
        const [x, y] = cell(i);
        const square = v === 1 ? "#274657" : v === 3 ? "#c5ebdf" : "#fff";
        const char = [ "", "", "S", "G" ][v];
        return `<rect x="${x-22}" y="${y-22}" width="44" height="44" rx="4" fill="${square}" stroke="#d3dfe2"/>
             <text x="${x}" y="${y+6}" text-anchor="middle" font-weight="700" font-size="18" fill="#132f41">${char}</text>`;
      });
      const [x, y] = cell(p.indexOf(2));
      const pts = [[x,y]];
      for (const move of moves) {
        const [dx,dy] = {N:[0,-48], E:[48,0], S:[0,48], W:[-48,0]}[move];
        const [u,v] = pts[pts.length - 1];
        pts.push([Math.max(-4,Math.min(196,u+dx)),Math.max(-4,Math.min(196,v+dy))]);
      }
      const [u, v] = pts[pts.length - 1];
      const color = success ? "#007c6c" : "#bb4024";
      const path = `<polyline points="${pts.map(point => point.join(",")).join(" ")}" stroke="${color}"
        stroke-linejoin="round" fill="none" stroke-width="4.5" stroke-linecap="round"/>
        <circle cx="${x}" cy="${y}" r="4" fill="${color}"/>`;
      const end = success ? `<circle cx="${u}" cy="${v}" r="7" fill="${color}" stroke="white" stroke-width="2"/>` :
        `<circle cx="${u}" cy="${v}" r="10" fill="#c44c2c" stroke="white" stroke-width="1.6"/>
        <path d="M${u-4} ${v-4} l8 8 M${u+4} ${v-4} l-8 8" stroke="white" stroke-width="2.2"/>`;
      // Offset the sampled path so that the S and G remain legible.
      put("board", `<svg viewBox="-18 -18 228 228" role="img"
        aria-label="Four by four grid. The route ${moves} ${success ? 'reaches the goal' : 'fails'}">
        ${cells.join("")}<g transform="translate(0 13)">${path}${end}</g></svg>`);
    } else {
      put("board", `<span class="kicker">Reach the target · left to right</span><div>
        ${p.slice(0,5).map(n => `<span class="number">${n}</span>`).join("")} → <span class="number">${p[5]}</span></div>`);
    }
    put("route", `<span class="kicker">Ticket ${focus}</span>
      <strong>${moves}</strong>
      <b class="${success ? "good" : "bad"}">${success ? "Success" : "Failure"} · ${pool.lengths[focus]} ${pool.lengths[focus] === 1 ? "token" : "tokens"}</b>
      <small>${grid ? "S starts the route. G is the goal. Dark squares are walls." : "Use each number at most once. A final stop counts as a token."}</small>`);
  }

  function tickets() {
    const coin = $("coin").checked;
    const value = R.estimate(pool, method, coin);
    const limit = Math.max(...pool.lengths);
    const heading = `<div class="ticket thead"><span>ID</span><span>Full answer</span><span>Tokens</span><span>Observed</span><span>Weight</span></div>`;
    const body = R.slots.map(i => {
      const used = value.seen.includes(i);
      const reward = pool.rewards[i];
      const outcome = used ? reward ? "Success" : "Failure" : value.work[i] ? "Dropped" : "Idle";
      const state = used ? reward ? "accepted" : "failed" : "excluded";
      const w = used ? signed(value.weights[i], 3) : "—";
      const style = used ? reward ? "good" : "bad" : "";
      return `<button class="ticket ${state}" data-value="${i}" aria-pressed="${i === focus}"
         title="${value.work[i]} of ${pool.lengths[i]} tokens charged"
         aria-label="Ticket ${i}, ${pool.answers[i]}, ${outcome}, ${value.work[i]} tokens charged, weight ${w}">
        <span>${i}</span><span class="answer">${pool.answers[i]}</span>
        <span class="bar" style="width:${100 * pool.lengths[i] / limit}%">
          <i style="width:${100 * value.work[i] / pool.lengths[i]}%"></i></span>
        <span class="${style}">${outcome}</span><span>${w}</span></button>`;
    }).join("");
    put("tickets", heading + body);
    buttons("tickets", id => { focus = Number(id); puzzle(); });
    set("policyTitle", label(method));
    const plan = pool.plan.join(", ");
    const early = pool.early.join(", ");
    const rules = {
      race: `Dispatch all eight and keep the first four. Here, tickets ${early} finish first.`,
      uniform: `Launch only the four tickets chosen before generation. This draw selects ${plan}.`,
      audit: `Race eight for four. A fair coin decides whether to finish the missing members of plan {${plan}}.`,
      census: "Wait for all eight and average the weights over all 70 possible groups of four.",
    };
    const nz = value.weights.filter(w => Math.abs(w) > 1e-11).length;
    set("explain", rules[method] + (nz === 0 ? " Every weight is zero." : ""));
    $("coinLine").hidden = method !== "audit";
    set("coinNote", `${local ? "Draw" : "Recorded"} coin · ${pool.coin ? "continue" : "stop"}`);
    const stats = [
      ["Successes seen", `${value.successes} of ${value.seen.length}`], ["Nonzero weights", nz],
      ["Tokens spent", value.tokens], ["Steps to finish", value.barrier],
    ];
    put("cost", stats.map(([k,v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join(""));
  }
  function again() {
    const t = $("task").value, idx = Number($("prompt").value);
    const n = Number($("starts").value);
    const {joint, paths, cosine} = E.exhaustive[t][idx];
    const base = R.population(joint, 4), current = R.population(joint, n);
    const pc = x => fmt(x * 100) + "%";
    set("allPaths", fmt(paths, 0) + " terminal answers · " + pc(base.success) + " success per draw");
    set("startNum", n + " answers");
    if (n !== 8) set("alignment", "Set the launch count to eight to compare the expected gradient directions.");
    else if (cosine === null) set("alignment", "At least one expected gradient is too small to compare reliably.");
    else put("alignment", "Cosine between expected Race and Preselect gradients at eight launches " +
      "<strong>" + signed(cosine, 3) + "</strong>. The sign shows whether a small step in the mean Race direction raises (+) or lowers (−) the chance of success on this prompt.");
    const row = (name, a, b, pct) => {
      const value = pct ? pc : x => fmt(x);
      const bars = pct ? Math.min(100, 100 * b) : 100 * b / Math.max(a,b);
      return "<div class='chance'><span>" + name + "</span><b>" + value(a) + "</b>" +
        "<div class='track' aria-hidden='true'><span class='fill race' style='width:" + bars + "%'></span>" +
        "<span class='origin' style='left:" + (pct ? 100*a : 100*a/Math.max(a,b)) + "%'></span></div>" +
        "<b>" + value(b) + "</b></div>";
    };
    put("law", "<div class='chance caps'><span>Expectation</span><b>Preselect</b><span></span><b>Race</b></div>" +
      row("Four failures", base.law[0], current.law[0], true) +
      row("Mixed rewards", base.mixed, current.mixed, true) +
      row("Four successes", base.law[4], current.law[4], true) +
      row("Token steps", base.barrier, current.barrier, false) +
      row("Tokens spent", base.work, current.work, false));
  }
  on("starts", again, "input");
  function prompt() {
    const task = $("task").value;
    local = null;
    $("groupSource").textContent = "01 / A single rollout group";
    $("editGrid").hidden = task !== "grid";
    $("bankControls").hidden = false;
    $("gridControls").hidden = $("tiles").hidden = $("liveLaw").hidden = true;
    $("archivedLaw").hidden = false;
    const idx = Number($("prompt").value);
    pool = E.pools[task][idx];
    const opening = task === "grid" && idx === 2;
    const wins = R.sum(pool.rewards);
    const early = R.estimate(pool, "race").successes;
    if (opening) {
      put("title", "The fastest four<br>all hit a wall.");
      set("deck", "Eight samples, three successful routes. A learner that keeps only the first four sees four failures and gives every answer zero weight.");
    } else {
      set("title", task === "grid" ? "Which routes survive the race?" : "Can the first four hit the target?");
      set("deck", `The model succeeds on ${wins} of the eight answers. Keeping the first four retains ${early} ${early === 1 ? "success" : "successes"}. Compare how each rule weights the same samples.`);
    }
    showPool();
    again();
  }
  function showPool() {
    focus = pool.early[0];
    $("coin").checked = pool.coin;
    const gap = R.identity(pool).error;
    set("identity", `70 plans × 2 coin outcomes · maximum absolute weight difference from the census = ${gap ? gap.toExponential(2) : "0"}`);
    puzzle();
    tickets();
  }

  // Interactive mode uses the actual grid policy, isolated from all archived
  // measurements. A changed prompt invalidates the entire old prefix tree.
  function routeInfo(board) {
    const start = board.indexOf(2), goal = board.indexOf(3), visited = new Set([start]);
    const queue = [[start,0]], walls = board.filter(i=>i===1).length;
    for (const [i,steps] of queue) {
      if (i === goal) {
        const scope = walls < 3 || walls > 6 || steps < 2 || steps > 10 ?
          " Outside the training design." : "";
        return "Shortest route " + steps + (steps === 1 ? " move." : " moves.") + scope;
      }
      for (const j of [i-4,i+1,i+4,i-1]) {
        if (j<0 || j>=16 || Math.abs(j%4-i%4)>1 || board[j]===1 || visited.has(j)) continue;
        queue.push([j,steps+1]); visited.add(j);
      }
    }
    return "No route reaches the goal. Remove a wall to open a path.";
  }
  function boundsPanel(tree) {
    const {pessimistic,optimistic,remaining,expanded,paths,open} = tree.laws();
    const [bad,good] = [pessimistic,optimistic].map(joint=>R.population(joint,8));
    const range = (lo,hi) => {
      const a = Math.max(0, Math.floor(10000*lo)/100);
      const b = Math.min(100, Math.ceil(10000*hi)/100);
      return fmt(a) + "–" + fmt(b) + "%";
    };
    const row = (name,lo,hi) => "<div><span>"+name+"</span><b>"+range(lo,hi)+"</b></div>";
    put("ranges", row("Success on one draw",bad.success,good.success) +
        row("Preselect · four fail",(1-good.success)**4,(1-bad.success)**4) +
        row("Race · four fail",good.law[0],bad.law[0]));
    set("coverage", fmt(paths,0) + " complete routes evaluated · " +
      (remaining > 0 && remaining < 0.0001 ? "under 0.01" : fmt(100*remaining)) +
      "% of probability unresolved.");
    const done = !open || remaining < 1e-6 || expanded >= 1024;
    $("deeper").disabled = done;
    set("deeper", done ? (expanded >= 1024 ? "Search limit reached" : open ? "Below display precision" : "All routes evaluated") :
      "Evaluate more routes");
  }
  function refine(count) {
    const tree = local.tree;
    const target = Math.min(tree.laws().expanded + count,1024);
    $("deeper").disabled = true;
    set("deeper","Evaluating…");
    function runBatch() {
      if (tree !== local?.tree) return;
      const deadline = performance.now()+10;
      let current;
      do {
        tree.expand(1);
        current = tree.laws();
        if (current.expanded >= target || !current.open || current.remaining < 1e-6) {
          boundsPanel(tree); return;
        }
      } while (performance.now() < deadline);
      requestAnimationFrame(runBatch);
    }
    requestAnimationFrame(runBatch);
  }
  function drawLocal() {
    pool = local.tree.draw(browserData.tapes[Number($("tape").value)]);
    showPool();
    const hits = R.sum(pool.rewards), early = R.estimate(pool,"race").successes;
    set("deck", "Choose a tool and edit the grid. The trained model runs here, offline. " +
      "Of eight routes, " + hits + " reached the goal. Among the fastest four, " + early + " reached it.");
  }
  function loadGrid(p) {
    local = {tree:engine(p)};
    set("mazeInfo",routeInfo(p));
    const cells = $("tiles").querySelectorAll("button");
    p.forEach((v,i) => {
      const name = ["floor","wall","start","goal"][v];
      cells[i].setAttribute("aria-label","Row "+(1+Math.floor(i/4))+", column "+(1+i%4)+", "+name);
      cells[i].title = ["","Toggle wall","Set start","Set goal"][tool];
    });
    drawLocal();
    put("firstMove",local.tree.predict([]).map((x,i)=>
      "<div><span>"+["North","East","South","West"][i]+"</span><b>"+fmt(100*x,1)+"%</b></div>").join(""));
    local.tree.expand(1);
    boundsPanel(local.tree);
    refine(39);
  }
  function editCell(i) {
    const p = pool.prompt.slice();
    if (tool === 1) {
      if (p[i] >= 2) {
        set("mazeInfo","Select Start or Goal to move this marker before adding a wall."); return;
      }
      p[i] = 1 - p[i];
    } else {
      // Swap the markers if the destination already holds the other one.
      p[p.indexOf(tool)] = p[i] >= 2 ? p[i] : 0;
      p[i] = tool;
    }
    loadGrid(p);
  }
  function restoreMaze() {
    const i = Number($("prompt").value);
    $("tape").value = i;
    loadGrid(E.pools.grid[i].prompt);
  }
  on("editGrid", () => {
    if (!engine) {
      browserData = JSON.parse($("gridModel").textContent);
      engine = GridModel.decoder(GridModel.unpack(browserData));
      put("tape",browserData.tapes.map((_,i)=>option(i,i+1)).join(""));
      for (let i=0; i<16; ++i) {
        const button = document.createElement("button");
        button.type = "button";
        button.addEventListener("click",()=>editCell(i));
        $("tiles").appendChild(button);
      }
    }
    $("editGrid").hidden = $("bankControls").hidden = $("archivedLaw").hidden = true;
    $("gridControls").hidden = $("tiles").hidden = $("liveLaw").hidden = false;
    set("groupSource","01 / Live grid model · Offline");
    set("title","Try your own maze.");
    restoreMaze();
    $("tools").querySelector('[aria-pressed="true"]').focus({preventScroll:true});
  }, "click");
  buttons("tools", kind => {
    tool = Number(kind);
    for (const b of $("tiles").children) b.title = ["","Toggle wall","Set start","Set goal"][tool];
    set("mazeInfo",routeInfo(pool.prompt));
  });
  on("exitGrid", () => {
    prompt(); $("editGrid").focus({preventScroll:true});
  }, "click");
  on("deeper", () => refine(160), "click");
  on("redraw", () => {
    $("tape").selectedIndex = ($("tape").selectedIndex+1) % $("tape").length;
    drawLocal();
  }, "click");
  on("tape",drawLocal);
  on("resetGrid",restoreMaze,"click");

  function taskSelection() {
    const t = $("task").value;
    put("prompt", E.pools[t].map((r,i) => option(i, r.row)).join(""));
    $("prompt").value = t === "grid" ? "2" : "0";
    prompt();
  }
  function reversal() {
    const r = E.reversal;
    const pct = p => fmt(100 * p, 3) + "%";
    const index = E.pools.grid.findIndex(d => d.row === 2098);
    if (Math.abs(E.exhaustive.grid[index].cosine - r.cosine) > 1e-4)
      throw Error("Double precision result and prompt do not agree");
    set("flipIntro", "Yes. On grid 2098 the goal is two moves east. The policy succeeds " +
      pct(r.before.success) + " of the time. Across all " + fmt(E.exhaustive.grid[index].paths,0) +
      " routes the expected Race gradient makes an obtuse angle with the gradient of success. Their cosine is " +
      signed(r.cosine,3) + ".");
    const rows = r.curves.preselect.points.map((p, i) => {
      const q = r.curves.race.points[i];
      if (q.distance !== p.distance) throw Error("Perturbations differ");
      return [p.distance ? signed(p.distance,4) : "Original", pct(p.success), pct(q.success)];
    });
    put("flipTable", table("Success of one route on grid 2098", ["Distance", "Preselect", "Race"], rows));
    on("showFlip", () => {
      $("task").value = "grid";
      taskSelection();
      $("starts").value = 8;
      $("prompt").value = index;
      prompt();
      $("prompt").focus({preventScroll: true});
      $("one").scrollIntoView();
    }, "click");
  }
  reversal();
  on("task", taskSelection);
  on("prompt", prompt);
  on("next", () => {
    $("prompt").selectedIndex = ($("prompt").selectedIndex + 1) % $("prompt").length;
    prompt();
  }, "click");
  on("coin", tickets);
  buttons("policy", k => { method = k; tickets(); });
  taskSelection();

  // Paired training estimates. The intervals come from the Python analysis.
  let selectedSeed = 101;
  function training() {
    const task = $("trainingTask").value;
    const pair = $("pair").value;
    const [a,b] = pair.split("-").map(label);
    const endpoint = $("endpoint").value;
    const key = r => r.task === task && r.endpoint === endpoint;
    const rows = R.paired(E.scores.filter(key), pair);
    const stat = E.contrasts.find(r => key(r) && r.pair === pair);
    const values = rows.map(r => r.delta);
    if (Math.abs(stat.mean - R.mean(values)) > 1e-8 || stat.n !== rows.length)
      throw Error("Displayed pairing differs from archived comparison");
    const atSteps = endpoint === "steps";
    put("pairedResult", `<strong>${signed(stat.mean)} pp</strong>
      <span>${atSteps ? "Simultaneous" : "Pointwise"} 95% interval &nbsp; ${bounds(stat)}</span>`);
    const lo = Math.min(0,stat.lower,...values), hi = Math.max(0,stat.upper,...values);
    const raw = Math.max(hi-lo, 0.1) / 4;
    const power = 10 ** Math.floor(Math.log10(raw));
    const step = power * [1,1.5,2,2.5,3,4,5,7.5,10].find(k => k * power >= raw);
    const min = Math.floor(lo / step), max = Math.ceil(hi / step);
    const pos = v => 100 * (v / step - min) / (max - min);
    let html = "";
    for (let i = min; i <= max; i++) {
      const tick = Number((i*step).toFixed(3)).toString().replace("-", "−");
      html += `<div class="tick ${!i ? 'zero' : ''}" style="left:${pos(i*step)}%"><span>${tick}</span></div>`;
    }
    const order = rows.slice().sort((u,v) => u.delta - v.delta);
    for (const r of rows) {
      const title = `Seed ${r.seed} · ${signed(r.delta)} pp`;
      const row = order.indexOf(r) % 5;
      html += `<button class="point" style="left:${pos(r.delta)}%;top:${13 + row * 16}px" title="${title}"
        aria-label="${title}" data-seed="${r.seed}" aria-pressed="false"></button>`;
    }
    html += `<div class="ci" style="left:${pos(stat.lower)}%;width:${pos(stat.upper)-pos(stat.lower)}%" aria-hidden="true"></div>`;
    put("pairsChart", html);
    const positive = values.filter(x => x > 0).length;
    const ties = values.filter(x => x === 0).length;
    set("pairCounts", `${positive} positive · ${values.length - positive - ties} negative · ${ties} tied`);
    put("pairTable", table("Paired success rates and selected checkpoints",
      ["Seed", a + " (%)", b + " (%)", "Change (pp)", a + " steps", b + " steps"],
      rows.map(r => [r.seed, fmt(r.a), fmt(r.b), signed(r.delta), r.stepA, r.stepB])));
    put("oneSeed", `<label>Seed <select id="seed">${rows.map(r => option(r.seed, r.seed)).join("")}</select></label>
        <span id="leftScore"></span><span id="rightScore"></span><strong id="change"></strong>`);
    const dots = Array.from($("pairsChart").querySelectorAll("button"));
    function selectSeed(s) {
      selectedSeed = Number(s);
      $("seed").value = String(s);
      const r = rows.find(v => v.seed === selectedSeed);
      set("leftScore", `${a} ${fmt(r.a)}%`);
      set("rightScore", `${b} ${fmt(r.b)}%`);
      set("change", `${signed(r.delta)} pp`);
      dots.forEach(dot => dot.setAttribute("aria-pressed", String(Number(dot.dataset.seed) === selectedSeed)));
      $("pairTable").querySelectorAll("tbody tr").forEach(tr =>
        tr.classList.toggle("active", Number(tr.cells[0].textContent) === selectedSeed));
    }
    dots.forEach(dot => {
      dot.addEventListener("click", () => selectSeed(dot.dataset.seed));
      dot.addEventListener("focus", () => selectSeed(dot.dataset.seed));
    });
    on("seed", () => selectSeed($("seed").value));
    selectSeed(selectedSeed);
    const cap = E.tasks[task].budgets[endpoint];
    const desc = atSteps ? "The six primary intervals use a Bonferroni correction with 19 degrees of freedom." :
      `Secondary comparison at ${fmt(cap,0)} ${endpoint === "work" ? "generated tokens including canceled prefixes" : "summed per-prompt steps to the last required answer"}. Use the last whole update within budget, capped at 400 updates. The schedule is idealized.`;
    set("trainingNote", `The diamond marks the mean. Select a dot or seed to inspect a pair. ${desc} A positive difference favors ${a}. The underlying trials generated all eight responses before masking.`);
  }
  ["trainingTask", "pair", "endpoint"].forEach(k => on(k, training));
  training();

  // Compute the conditional error and expected costs for any fixed p and b.
  function meter(name, width, origin, text, id, tail = "") {
    return `<div class="meter"><span>${name}</span><div class="track">
      <span class="fill ${id}" style="width:${width}%"></span>
      <span class="origin" style="left:${origin}%"></span></div><b>${text}</b>${tail}</div>`;
  }
  function risk() {
    const k = $("bank").value, p = Number($("prob").value), b = Number($("control").value);
    const result = R.risk(E.totals[k], p, b);
    set("pOut", fmt(100*p,0) + "%");
    set("bOut", fmt(b));
    const display = terms => {
      const hi = 1.04 * Math.max(1, ...terms.map(([key]) => result[key]));
      return terms.map(([key, name]) => meter(name, 100*result[key]/hi, 100/hi, ratio(result[key]), key)).join("");
    };
    put("riskChart", '<p class="smallcap">Squared error / Preselect</p>' +
      display([["audit","Audit"], ["paired","Paired"], ["race","Race"]]) +
      '<p class="smallcap">Expected cost / Preselect</p>' +
      display([["barrier","Audit barrier"], ["work","Audit tokens"]]));
    set("trade", `Averaging compatible plans reduces error by ${fmt(100*(1-result.audit/result.paired),1)}% against the single-plan correction at identical observation cost.`);
    const bank = k === "qwen" ? "Eight new samples on each of 256 GSM8K questions. Scores cover the 1,024 parameters of Qwen3-0.6B’s last RMSNorm scale." :
      "Full-parameter scores on 64 validation prompts for each of 20 independent supervised models.";
    set("bankNote", `${bank} Each dark line marks 1×. Fitted controls use the first half of the bank and are rounded here. The sliders evaluate the entire bank. No training runs when a slider moves.`);
    const entry = E.fitted[k];
    const value = d => `${ratio(d.mean)} [${d.paired_95pct.map(x => fmt(x)).join(", ")}]`;
    const rows = ["lottery", "nested", "allocation"].map(name => {
      const m = entry.methods[name];
      return [label(name), value(m.error_over_uniform), value(m.span_over_uniform), ratio(entry.work_over_uniform.mean)];
    });
    rows.push(["Forecast", value(E.forecast[k].forecast_over_uniform),
      value(entry.methods.lottery.span_over_uniform), ratio(entry.work_over_uniform.mean)]);
    put("fitted", table("Fitted alternatives against preselection", ["Rule", "Error", "Barrier", "Tokens"], rows));
  }
  function controls(p, b) {
    $("prob").value = p.toFixed(2);
    $("control").value = b.toFixed(2);
    risk();
  }
  on("prob", risk, "input");
  on("control", risk, "input");
  on("bank", () => controls(.5, .5));
  on("reset", () => controls(.5, .5), "click");
  on("tuned", () => {
    const row = E.calibration[$("bank").value];
    controls(row.p, row.beta);
  }, "click");
  risk();

  // Hold every observed probability fixed while changing score derivatives.
  function slopes() {
    const fast = +$("slope").value, slow = 0.5-fast;
    const one = u => slow * u[1] + (fast-slow) * u[2];
    const base = one(E.field.uniform), race = one(E.field.race);
    set("fastOut", signed(fast));
    set("slowOut", signed(slow));
    put("hiddenUpdate", "<div>Preselect<strong>" + signed(base,3) +
      "</strong></div><div>Race<strong class='" + (race < 0 ? "negative" : "positive") +
      "'>" + signed(race,3) + "</strong></div>");
    set("hiddenNotes", "In a race of eight, fast answers account for " +
      fmt(E.field.fast_share*100) + "% of the first four on average. " +
      (race < 0 ? "Race now points downhill for the original policy." :
        "Both directions now point uphill for the original policy."));
  }
  on("slope", slopes, "input");
  slopes();

  function stopping() {
    const r = E.stopping[$("size").value];
    const source = $("source").value;
    const metric = (name, stop) => r[name].cells[source + stop];
    const value = stop => metric("success_pp", stop);
    const bar = (stop, name) => {
      const good = value(stop), missed = metric("missed_pp", stop);
      const description = fmt(good) + "% correct · " + fmt(missed) + "% missed · " + fmt(metric("actions",stop)) + " actions";
      return '<div><div class="stackKey"><b>' + name + ' stop rule</b><span>' + description +
        '</span></div><div class="stackBar" aria-hidden="true"><i style="width:' + good +
        '%"></i><i style="width:' + missed + '%"></i></div></div>';
    };
    put("prefixCounts", bar("R", "Race") + bar("P", "Preselect"));
    set("stoppingEffect", "With " + (source === "P" ? "Preselect" : "Race") +
        " choosing the operations, switching the stop rule from Race to Preselect changes success by " +
        signed(value("P") - value("R")) + " pp and length by " +
        signed(metric("actions","P") - metric("actions","R")) + " actions.");
  }
  ["source", "size"].forEach(id => on(id, stopping));
  stopping();

  function compareParsers() {
    const tie = $("tieRule").value;
    const row = (key, name) => {
      const data = E.retention[key];
      const diff = data[tie + "_change_pp"];
      const range = diff.paired_95pct.map(x => signed(x));
      return [name, fmt(data.all_pct) + "%", fmt(data[tie+"_pct"]) + "%",
        signed(diff.mean) + " [" + range.join(", ") + "]"];
    };
    put("parserTable", table("Retained accuracy in the fresh Qwen bank",
      ["Verifier", "All eight", "First four", "Change (pp) and 95% interval"],
      [row("strict","Final line"),row("last_number","Last number")]));
  }
  on("tieRule", compareParsers);
  compareParsers();

  function lengthControl() {
    const group = E.offset[$("depth").value];
    const row = (key, title) => [title, fmt(group.actions.means[key]),
      fmt(group.success_pp.means[key]) + "%", fmt(group.missed_pp.means[key]) + "%"];
    put("lengthTable", table("Effect of a validation-calibrated stop logit",
      ["Policy", "Actions", "Correct", "Missed"], [
        row("uniform", "Preselect"), row("race", "Race"), row("adjusted", "Adjusted Race")
      ]));
    const report = key => {
      const d = group.success_pp.differences["adjusted-" + key];
      return signed(d.mean) + " pp [" + signed(d.lower) + ", " + signed(d.upper) + "]";
    };
    set("lengthEffect", "The adjusted policy changes success by " + report("race") +
        " versus Race and " + report("uniform") + " versus Preselect.");
  }
  on("depth", lengthControl);
  lengthControl();

  function tuning() {
    const data = E.scales[$("instruction").value], rate = $("rate").value, metric = $("digits").value;
    const rows = data.means.filter(x => x.rate === rate);
    const value = row => row[metric] * 100;
    const baseline = value(rows.find(x => x.arm === "uniform"));
    const initial = {arm:"initial", ...data.initial};
    const all = [initial, ...rows];
    const mode = {arm:"mode", ...data.mode};
    // Hold the axis fixed across instruction and rate changes, including the constant guess.
    const hi = Math.min(100, 1.08 * Math.max(...Object.values(E.scales)
      .flatMap(s => [s.initial, ...s.means, s.mode]).map(value)));
    const name = r => r.arm === "initial" ? "Pretrained" : r.arm === "mode" ?
      "Always " + mode.label : label(r.arm);
    put("tuning", [...all, mode].map(r => meter(name(r),
      100*value(r)/hi, 100*baseline/hi, fmt(value(r))+"%", r.arm)).join(""));
    const race = value(rows.find(x => x.arm === "race"));
    const audit = value(rows.find(x => x.arm === "audit"));
    set("numberFinding", "Race minus Preselect is " + signed(race-baseline,3) +
      " pp. Audit minus Race is " + signed(audit-race,3) + " pp on these questions.");
    const effects = data.contrasts_pp.filter(x => x.rate === rate && x.alpha < .05);
    put("numberIntervals",table("Adjusted comparisons on all eligible test questions",
      ["Contrast","Mean","Training tape","Crossed"],
      effects.map(x => [x.pair.split("-").map(label).join(" − "), signed(x.mean,3), bounds(x,3),
        "[" + x.crossed.map(y => signed(y,3)).join(", ") + "]"])));
    put("controlTable", table("Expected accuracy with questions randomly reassigned",
      ["Method","Matched","Reassigned","Gap (pp)","One digit","0 or 99"],
      all.map(r => {
        const x = data.checks[r.arm === "initial" ? "initial" : rate + "/" + r.arm];
        const pct = y => fmt(100*y) + "%";
        return [name(r), pct(x.matched), pct(x.permuted), signed(100*x.lift), pct(x.one_digit), pct(x.ends)];
      })));
    const paired = E.wording.interaction_pp.filter(x => x.rate === rate);
    const byRule = (study, pair) => signed(E.scales[study].contrasts_pp
      .find(x => x.rate === rate && x.pair === pair).mean, 3);
    put("changeTable", table("Change in success contrasts over the same paired training runs",
      ["Contrast","0 to 99","zero to ninety-nine","Change","95% interval"],
      paired.map(x => [x.pair.split("-").map(label).join(" − "), byRule("numbers", x.pair),
        byRule("words", x.pair), signed(x.mean,3), bounds(x,3)])));
    set("interactionNote", "All 890 test questions at learning rate " +
        (rate === "high" ? "0.020" : "0.005") + ". Each change subtracts the original contrast " +
        "from the one with words. Values are in percentage points. Intervals pair the same 20 " +
        "training tapes across both instructions and are pointwise.");
    const original = E.scales.numbers.checks.initial, words = E.scales.words.checks.initial;
    const change = E.wording.initial_change_pp.ninety_nine;
    set("promptEffect", "Before training, spelling out the range changed the probability of returning 99 from " +
        fmt(100*original.ninety_nine) + "% to " + fmt(100*words.ninety_nine) + "%, a change of " +
        signed(change.mean) + " pp. The paired 95% interval across questions is " + bounds(change) + " pp.");
  }
  ["instruction","rate","digits"].forEach(id => on(id, tuning));
  tuning();

  // The released GSM8K response bank has a different protocol from the fresh study.
  function language(launch) {
    const r = E.sweeps.find(x => x.launch === Number(launch));
    const cell = (key, name, successMetric, highGood) => {
      const m = r[key];
      const good = (m.delta > 0) === highGood;
      const color = !m.delta ? "" : good ? "positive" : "negative";
      const delta = successMetric ? signed(m.delta * 100) + " pp" :
        signed(m.delta / m.uniform * 100, 1) + "%";
      const value = x => successMetric ? fmt(x * 100) + "%" : fmt(x, 0);
      const ci = m.paired_95pct.map(x => successMetric ? signed(x*100) : signed(x,0)).join(", ");
      return `<div>${name}<strong class="${color}">${delta}</strong>
        <small>${value(m.uniform)} → ${value(m.race)}</small>
        <small>Δ 95% [${ci}] ${successMetric ? "pp" : key === "work" ? "tokens" : "steps"}</small></div>`;
    };
    put("languageChart", `<div class="language-grid">${cell("barrier","Time to last answer",false,false)}
         ${cell("work","Generated tokens",false,false)}${cell("correct","Retained accuracy",true,true)}
         ${cell("mixed","Mixed groups",true,true)}</div>
         <p>Mixed groups per million tokens &nbsp;<b>${fmt(r.mixed_per_million_tokens.uniform)} → ${fmt(r.mixed_per_million_tokens.race)}</b></p>`);
  }
  put("launchChoice", E.sweeps.map(s => `<button aria-pressed="${s.launch === 16}" data-value="${s.launch}">${s.launch}</button>`).join(""));
  buttons("launchChoice", language);
  language(16);

  // Every attempt has a controller timestamp and a logical request identity.
  function trace() {
    const t = E.traces[Number($("trial").value)];
    const top = 25 * Math.ceil(t.end / 25);
    const pct = x => 100 * x / top;
    const ticks = [0,1,2,3,4].map(i => `<div class="tick" style="left:${25*i}%"><span>${fmt(top*i/4,top*i%4 ? 1 : 0)}${i === 4 ? " ms" : ""}</span></div>`);
    let html = "";
    for (let i = 0; i < 4; i++) {
      const spans = t.rows.filter(a => a.worker === i).map(a => {
        const kind = a.event === "disconnect" ? "lost" : a.attempt ? "copy" : "";
        const duration = a.end - a.start;
        const pause = Math.min(100,100*a.delay / duration);
        const ticket = `${a.slot}${a.attempt ? "′" : ""}`;
        const aria = `Ticket ${ticket} · ${fmt(duration)} ms · ${a.event}`;
        return `<div class="run ${kind}" title="${aria}" style="left:${pct(a.start)}%;width:${pct(duration)}%">
          ${pause ? `<i class="pause" style="width:${pause}%"></i>` : ""}
          <span style="margin-left:${pause}%">${pct(duration) > 4 && pause < 85 ? ticket : ""}</span></div>`;
      });
      html += `<div class="lane">Worker ${i}<div class="axis">${ticks.map(tick =>
        i === 3 ? tick : tick.replace(/<span>.*?<\/span>/,"")).join("")}${spans.join("")}</div></div>`;
    }
    put("gantt", html);
    const {fault, copy} = t;
    const event = copy.end < fault.end ? "The copy had already returned." :
      copy.start <= fault.end ? "A copy was already running." : "The controller dispatched a replacement after the disconnect.";
    set("failure", `The worker serving ticket ${fault.slot} disconnected at ${fmt(fault.end)} ms. ${event} The controller accepted the replacement at ${fmt(copy.end)} ms and drained the group at ${fmt(t.end)} ms.`);
    const rows = t.rows.map(a => [
      `${a.slot}${a.attempt ? "′" : ""}`, a.worker, fmt(a.start), fmt(a.end), fmt(a.delay,0),
      a.event === "disconnect" ? "Disconnected" : a.status === "accepted" ? "Accepted" : "Discarded",
      a.tokens == null ? "Unknown" : a.tokens,
    ]);
    put("log", table("Controller events", ["Ticket", "Worker", "Start (ms)", "End (ms)", "Planned pause (ms)", "Result", "Tokens"], rows));
  }
  put("trial", E.traces.map((t,i) => option(i, `${label(t.task)} · seed ${t.seed}`)).join(""));
  on("trial", trace);
  trace();

  function mix() {
    const task = $("physicalTask").value;
    const z = Number($("escape").value) / 100;
    const {deadline_us, endpoints: {shared, first}} = E.mix[task];
    const arms = ["uniform","replica"];
    const estimate = (a,key) => (1-z)*shared[a][key] + z*first[a][key];
    const scale = Math.max(.05, ...arms.flatMap(a => [shared[a].miss, first[a].miss])) * 1.08;
    const pct = m => fmt(100*m,1) + "%";
    set("escapeOut", fmt(z*100,0) + "%");
    put("missChart", arms.map(a => meter(label(a), 100*estimate(a,"miss")/scale,
      5/scale, pct(estimate(a,"miss")), a)).join(""));
    const verdict = estimate("replica","miss") <= .05 ? "meets" : "misses";
    const time = estimate("difference","elapsed_ms"), cost = estimate("difference","tokens");
    set("mixNotes", label(task) + " has a " + fmt(deadline_us/1000) +
      " ms deadline, three times its calibration median. Replica " + verdict +
      " the target in this prediction. Its mean change from Preselect is " +
      signed(time) + " ms and " + signed(cost) + " generated tokens per group.");
    function measured(r,a) {
      const m = r.measured[a].miss;
      return pct(m.mean) + " [" + fmt(100*m.lower,1) + ", " + fmt(100*m.upper,1) + "]";
    }
    const rows = E.testMix[task].map(r => [
      pct(r.share), pct(r.forecast.uniform.miss.mean), measured(r,"uniform"),
      pct(r.forecast.replica.miss.mean), measured(r,"replica"),
    ]);
    put("mixTable", table("Predicted and measured deadline miss rates",
      ["Escapable", "Preselect forecast", "Observed · 95% interval", "Replica forecast", "Observed · 95% interval"],rows));
  }
  on("escape",mix,"input");

  function timing() {
    mix();
    const task = $("physicalTask").value;
    const scenario = $("scenario").value;
    const percentile = $("percentile").value;
    const values = armOrder.map(a => E.latency.find(r => r.task === task && r.scenario === scenario && r.arm === a));
    const duration = r => r.percentiles_ms[percentile];
    const scale = Math.max(...values.map(duration)) * 1.06;
    const width = r => duration(r) * 100 / scale;
    put("latency", values.map(r => meter(label(r.arm), width(r), width(values[0]),
      fmt(duration(r)) + " ms", r.arm, `<span>${fmt(r.means.tokens)} tokens</span>`)).join(""));
    const rep = values[1].p95_change_pct;
    const note = percentile === "p95" ?
      `The Replica change in p95 is ${signed(rep.estimate,1)}% with a pointwise 95% block bootstrap interval of ${bounds(rep,1)}%.` :
      percentile === "p99" ? "The right tail contains about 20 observations per condition." : "The median describes a typical collection.";
    set("latencyNote", `The vertical line marks Preselect. Each policy uses the same 2,048 prompts. The right column shows mean decode work. ${note}`);
    const rows = armOrder.map(a => {
      const v = E.wall[task][a];
      const delta = v.paired.sampled_pct;
      return [label(a), fmt(v.steps.mean,1), fmt(v.tokens.mean,0), fmt(v.sampled_pct.mean) + "%",
        a === "uniform" ? "Reference" : `${signed(delta.mean)} ${bounds(delta)}`];
    });
    put("wall", table("Training under a physical deadline", ["Policy", "Updates", "Tokens", "Sampled success", "Change (pp) · 95% interval"], rows));
  }
  ["physicalTask","scenario","percentile"].forEach(id => on(id, timing));
  timing();

  const anchors = [...document.querySelectorAll("nav a")];
  const sections = anchors.map(a => document.querySelector(a.hash));
  let current = "";
  function markSection() {
    const section = sections.filter(x => x.getBoundingClientRect().top < 150).pop() || sections[0];
    if (section.id === current) return;
    current = section.id;
    anchors.forEach(a => {
      if (a.hash === "#" + current) a.setAttribute("aria-current", "location");
      else a.removeAttribute("aria-current");
    });
  }
  window.addEventListener("scroll", markSection, {passive: true});
  markSection();
})();
