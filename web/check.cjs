/* Optional local integration test. Requires Node, Playwright and Chromium.
   Usage: node web/check.cjs [path-to-index] [screenshot-directory]
   Use --counts-only in place of the directory to run without Playwright. */
"use strict";
const assert = require("node:assert/strict");
const path = require("node:path");
const {mkdirSync,readFileSync} = require("node:fs");


function checkPairs(source) {
  const r = require("./metrics.js");
  const marker = '<script type="application/json" id="data">';
  const data = JSON.parse(source.split(marker)[1].split("</script>")[0]);
  const rows = data.qaCounts;
  assert.equal(rows.length,120);
  assert.equal(data.qa.primary.length,6);
  for(const x of data.qa.primary) {
    const q = r.qaPairs([...rows].reverse(),x.budget,x.arm,x.reference);
    for(const key of ["mean","low","high"]) assert.ok(Math.abs(q[key]-x.paired[key]) < 1e-9);
    assert.equal(q.pairs.length,20);
    q.pairs.forEach((pair,i) => {
      assert.equal(pair.seed,i+701);
      assert.ok(Math.abs(pair.delta-x.differences[i]) < 1e-9);
    });
  }
  const row = rows.find(x=>x.budget==="steps" && x.arm==="race");
  const calculate = collection => r.qaPairs(collection,"steps","race","uniform");
  assert.throws(()=>calculate(rows.filter(x=>x!==row)),/Expected/);
  assert.throws(()=>calculate(rows.concat(row)),/Invalid/);
  assert.throws(()=>calculate(rows.map(x=>x===row?{...x,samples:x.samples+1}:x)),/Invalid/);
  console.log("Recomputed all 6 QA intervals and 120 paired differences in JavaScript.");
}

async function inspect(browser, source, width, capture) {
  const page = await browser.newPage({viewport:{width,height:940}, deviceScaleFactor:1});
  const errors = [];
  const requests = [];
  page.setDefaultTimeout(30000);
  page.on("pageerror", e => errors.push(e.message));
  page.on("request", r => requests.push(r.url()));
  await page.setContent(source);
  const repo = "https://github.com/yafi-s/distributed-reinforcement-learning";
  assert.equal(await page.locator("header .resources a").getAttribute("href"), repo);
  assert.deepEqual(
    await page.locator(".qaLinks a").evaluateAll(links => links.map(a => a.href)),
    ["paper/qa.pdf","evidence/qa/scores.csv","docs/qa-adapters.md"].map(p=>repo+"/blob/main/"+p)
  );
  const text = id => page.locator("#"+id).innerText();
  const select = (id,value) => page.selectOption("#"+id,{value});
  const press = (id,name) => page.locator("#"+id+' [data-value="'+name+'"]').click();
  const shot = async (name, section) => {
    if (!capture) return;
    const args = {path:path.join(capture,width+"-"+name+".png")};
    if (section) await page.locator("#"+section).screenshot({...args,style:"header{visibility:hidden}"});
    else await page.screenshot(args);
  };
  async function layout() {
    const issue = await page.evaluate(() => {
      const overflow = Array.from(document.querySelectorAll('nav,section,main,body,.wrap,footer,.resources,.qaLinks,.ticket,.lane,.inline,.seg,.meter,.lead,.quick,.qaRow,.qaScale,#qaPanel,.qaLane,.qaScrub,.qaPairGrid,#qaSeedButtons,#qaSeedButtons button,#qaSeedTable,.priceGrid,.priceRow,#qaPriceTable,.orderDemo,#orderAnswers,#orderAnswers > div'));
      const bad = overflow.filter(el => el.scrollWidth > el.clientWidth + 2).map(el => el.id || el.className);
      const ticks = Array.from(document.querySelectorAll(".lane:last-child .tick span"));
      const right = ticks.map(t => t.getBoundingClientRect()).filter(rect => rect.width);
      if (right.length !== (window.innerWidth <= 580 ? 3 : 5) || right.some((box,i) => i && box.left < right[i-1].right)) bad.push("Overlapping axis labels");
      if (/(?:NaN|Infinity|undefined)/.test(document.body.innerText)) bad.push("Number or label missing");
      return bad;
    });
    assert.deepEqual(issue, [], "Layout or payload errors at "+width+" px: "+JSON.stringify(issue));
    assert.deepEqual(errors, []);
  }
  await layout();
  await shot("start");
  assert.equal(await page.locator("#tickets button").count(),8);
  assert.match(await text("cost"), /0 of 4/);
  assert.match(await text("allPaths"), /4,243/);
  assert.match(await text("law"), /9.16%/);
  assert.match(await text("law"), /56.43%/);
  await page.locator("#starts").focus();
  await page.keyboard.press("Home");
  assert.equal(await text("startNum"), "4 answers");
  assert.equal((await text("law")).match(/9.16%/g).length, 2);
  await page.keyboard.press("End");
  assert.equal(await text("startNum"), "16 answers");
  await layout();
  for (let i=0; i<8; i++) await page.keyboard.press("ArrowLeft");
  await shot("all","one");
  const saved = await text("tickets");
  await page.locator("#editGrid").click();
  assert.equal(await text("tickets"),saved);
  assert.equal(await page.inputValue("#tape"),"2");
  assert.equal(await page.locator("#tiles button").count(),16);
  assert.equal(await page.locator("#archivedLaw").isVisible(),false);
  assert.match(await text("mazeInfo"),/5 moves/);
  const idle = () => page.waitForFunction(()=>
    document.getElementById("deeper").textContent !== "Evaluating…");
  await idle();
  assert.match(await text("ranges"),/56\.4/);
  await shot("inference","one");
  await layout();
  await page.locator("#deeper").click();
  await idle();
  assert.match(await text("ranges"),/56\.42–56\.43/);
  const cell = i => page.locator("#tiles button").nth(i);
  await cell(0).click();
  await cell(8).focus();
  await page.keyboard.press("Space");
  assert.match(await text("mazeInfo"),/No route/);
  assert.match(await text("cost"),/0 of 4/);
  await press("tools","2");
  await cell(8).click();
  assert.match(await cell(8).getAttribute("aria-label"),/start/);
  await press("tools","3");
  await cell(9).click();
  assert.match(await text("mazeInfo"),/1 move\. Outside/);
  await cell(8).click();
  assert.match(await cell(9).getAttribute("aria-label"),/start/);
  await page.locator("#redraw").click();
  assert.equal(await page.inputValue("#tape"),"3");
  await select("tape","63");
  assert.equal(await page.inputValue("#tape"),"63");
  await page.locator("#redraw").click();
  assert.equal(await page.inputValue("#tape"),"0");
  await layout();
  await page.locator("#resetGrid").click();
  assert.equal(await text("tickets"),saved);
  await page.locator("#exitGrid").click();
  assert.equal(await page.locator("#liveLaw").isVisible(),false);
  assert.equal(await text("tickets"),saved);
  assert.match(await text("allPaths"),/4,243/);
  await press("tickets","0");
  assert.match(await text("route"),/NEEES/);
  for (const [arm,outcome] of [["uniform","2 of 4"],["audit","2 of 6"],["census","3 of 8"]]) {
    await press("policy",arm);
    assert.ok((await text("cost")).includes(outcome));
    await layout();
  }
  await press("policy","audit");
  await page.locator("#coin").uncheck();
  assert.match(await text("cost"), /0 of 4/);
  await select("task","arithmetic");
  await layout();
  await shot("math","one");
  await select("prompt","63");
  await page.locator("#next").click();
  assert.equal(await page.inputValue("#prompt"),"0");
  await page.locator("summary").filter({hasText:"point downhill"}).click();
  assert.equal(await page.locator("#flipTable tbody tr").count(),5);
  assert.match(await text("flipIntro"),/−0.591/);
  assert.match(await text("flipTable"),/93.903%/);
  await layout();
  await shot("flip","turn");
  await page.locator("#showFlip").click();
  assert.equal(await page.inputValue("#prompt"),"50");
  assert.equal(await page.inputValue("#task"),"grid");
  assert.match(await text("alignment"),/−0.591/);
  assert.match(await text("allPaths"),/6,553/);
  await page.locator("#starts").focus();
  await page.keyboard.press("ArrowLeft");
  assert.doesNotMatch(await text("alignment"),/−0.591/);
  await layout();
  assert.equal(await page.locator("#pairsChart button").count(),20);
  await shot("train","training");
  for (const name of ["arithmetic","grid"]) {
    await select("trainingTask",name);
    for (const endpoint of ["steps","work","barrier"]) {
      await select("endpoint",endpoint);
      for (const pair of ["audit-uniform","audit-race","race-uniform"]) {
        await select("pair",pair);
        assert.equal(await page.locator("#pairTable tbody tr").count(),20);
      }
    }
  }
  await select("seed","120");
  assert.equal(await page.getAttribute("#pairsChart [data-seed='120']","aria-pressed"),"true");
  await page.locator("#swap summary").click();
  assert.match(await text("stoppingEffect"), /\+2\.15 pp/);
  await shot("swap","swap");
  for (const choice of ["P","R"]) {
    await select("source",choice);
    for (const level of ["all","2","3","4+"]) {
      await select("size",level);
      assert.equal(await page.locator("#prefixCounts .stackBar").count(),2);
      await layout();
    }
  }
  assert.match(await text("stoppingEffect"),/−0\.5[23] pp/);
  await page.locator("#length summary").click();
  await shot("length","length");
  for (const level of ["all","2","3","4+"]) {
    await select("depth",level);
    assert.equal(await page.locator("#lengthTable tbody tr").count(),3);
    assert.match(await text("lengthEffect"), /versus Preselect/);
    await layout();
  }
  await shot("risk","risk");
  for (const bank of ["arithmetic","grid","qwen"]) {
    await select("bank",bank);
    assert.equal(await page.locator("#fitted tbody tr").count(),4);
    await page.locator("#prob").focus();
    await page.keyboard.press("Home");
    assert.equal(await text("pOut"),"5%");
    await page.locator("#tuned").click();
    await page.locator("#reset").click();
    assert.equal(await text("pOut"),"50%");
    await layout();
  }
  // Exercise the whole QA cross product and compare the DOM against the embedded records.
  const qa = await page.locator("#data").evaluate(e => JSON.parse(e.textContent).qa);
  assert.equal(qa.primary.length, 6);
  await page.locator("#qaSeedPanel summary").click();
  assert.equal(await page.locator("#qaSeedButtons button").count(),20);
  const rows = await page.locator("#data").evaluate(e => JSON.parse(e.textContent).qaCounts);
  for (const x of qa.primary) {
    await select("qaBudget",x.budget);
    await select("qaPair",x.arm+"-"+x.reference);
    const expected = value => (Math.abs(value) < 0.0005 ? "0.000" :
      (value < 0 ? "−" : "+")+Math.abs(value).toFixed(3));
    const {mean,low,high} = x.paired;
    assert.equal(await text("qaPairEstimate"),expected(mean)+" ["+expected(low)+", "+expected(high)+"] pp");
    for (const seed of [701,720]) {
      await page.locator('[data-qa-seed="'+seed+'"]').click();
      assert.equal(await page.locator("#qaSeedLabel").textContent(),"Training seed "+seed);
      const cells = [x.arm,x.reference].flatMap(arm => {
        const r = rows.find(r=>r.seed===seed && r.arm===arm && r.budget===x.budget);
        return [r.hits,r.steps,r.charge].map(a=>a.toLocaleString("en-US"));
      });
      assert.deepEqual(await page.locator("#qaSeedTable td").allTextContents(),cells);
      assert.ok((await text("qaArithmetic")).includes(expected(x.differences[seed-701])));
    }
    await layout();
  }
  await select("qaPair","race-uniform");
  await shot("qa-pair","qaSeedPanel");
  await select("qaBudget","steps");
  await page.locator("#qaSeedPanel summary").click();

  await shot("qa","qaPanel");
  await page.locator("#qaExample summary").click();
  assert.equal(await page.locator("#qaPlan option").count(),70);
  assert.equal(await page.locator("#qaLanes .qaLane").count(),8);
  assert.match(await text("qaCost"), /35 tokens, 20 on discarded draws.+All score weights vanish/);
  await shot("qa-example","qaExample");
  await select("qaRule","uniform");
  assert.match(await text("qaCost"), /20 tokens, 0 on discarded draws.+Nonzero score weights/);
  await page.locator("#qaTick").fill("5");
  assert.match(await text("qaCost"), /15 tokens.+Still collecting/);
  await select("qaRule","audit");
  assert.match(await text("qaCost"), /40 tokens.+1 of 5 visible answers correct/);
  await layout();
  await select("qaRule","uniform");
  const groups = await page.locator("#qaPlan").evaluate(select => {
    const saved = select.value;
    const totals = {active:0, tokens:0};
    for (const item of select.options) {
      select.value = item.value;
      select.dispatchEvent(new Event("change"));
      const row = document.getElementById("qaCost").textContent;
      totals.active += row.includes("Nonzero score weights") ? 1 : 0;
      totals.tokens += Number.parseInt(row,10);
    }
    select.value = saved;
    return totals;
  });
  assert.deepEqual(groups,{active:65,tokens:1785});
  await select("qaRule","race");
  await page.locator("#qaExample summary").click();
  await page.locator("#qaPricing summary").click();
  assert.match(await text("qaPriceIntro"), /30,720.+2,150,400.+12\.94%/);
  assert.equal(await text("qaRaceBill"),"38.46");
  assert.equal(await text("qaPlanBill"),"20.99");
  assert.match(await text("qaPriceEffect"), /83\.23% more.+90\.48%/);
  const counts = () => page.locator("#qaPriceTable td").allTextContents();
  assert.deepEqual(await counts(), ["49,412","10,570","569,976","629,958","0","0","1,520,442","1,520,442"]);
  await shot("qa-price","qaPricing");
  await layout();
  await page.locator("#qaPrice").focus();
  await page.keyboard.press("Home");
  assert.equal(await text("qaRaceBill"),"18.39");
  assert.match(await text("qaPriceEffect"), /12\.37% less.+0\.00%/);
  assert.deepEqual(await counts(), ["629,958","0","0","629,958","243,448","1,276,994","0","1,520,442"]);
  await page.locator("#qaPrice").fill("12");
  assert.match(await text("qaPriceEffect"), /0\.89% less/);
  await page.keyboard.press("ArrowRight");
  assert.match(await text("qaPriceEffect"), /0\.06% more/);
  await page.locator("#qaPrice").fill("50");
  assert.equal(await text("qaRaceBill"),"28.42");
  assert.deepEqual(await counts(), ["147,352","30,988","451,618","629,958","418","158","1,519,866","1,520,442"]);
  await page.keyboard.press("End");
  assert.equal(await text("qaRate"),"100%");
  await layout();
  await page.locator("#qaPricing summary").click();
  await page.locator("#qaOrder summary").click();
  assert.equal(await page.locator("#orderSeed option").count(),19);
  assert.equal(await page.locator("#orderDomain option").count(),4);
  assert.equal(await page.locator("#orderAnswers > div").count(),4);
  const reply = i => page.locator("#orderAnswers > div").nth(i).locator("span").first().innerText();
  assert.equal(await text("orderTarget"),"Correct name · Lakeview");
  assert.equal(await reply(0),"Lakeview Library");
  assert.equal(await reply(2),"Willow Library");
  await shot("qa-order","qaOrder");
  await press("orderMove","5");
  assert.equal(await reply(2),"Lakeview Library");
  assert.equal(await text("orderTarget"),"Correct name · Lakeview");
  await press("orderSwap","5");
  assert.equal(await text("orderTarget"),"Correct name · Willow");
  await select("orderSeed","720");
  await select("orderDomain","3");
  await select("orderKind","2");
  assert.match(await text("orderQuestion"),/Which bakery sold the most cakes/);
  assert.match(await text("orderResult"),/one-in-three/);
  await layout();
  // Reach all prompts from the controls. Compare the displayed replies
  // and all six correctness marks with the corresponding evidence entries.
  if (width === 1360) {
    const count = await page.evaluate(() => {
      const data = JSON.parse(document.getElementById("data").textContent).qaOrder;
      const choose = (id,n) => {document.getElementById(id).value=String(n);};
      const press = (id,n) => document.getElementById(id).children[n].click();
      let seen=0;
      for (let i=0; i<data.prompts.length;i++) {
        const seed = data.seeds[i%data.seeds.length];
        choose("orderSeed",seed);
        choose("orderDomain",Math.floor(i/144));
        choose("orderKind", Math.floor(i/6)%4);
        press("orderSwap",Math.floor(i/24)%6);
        press("orderMove",i%6);
        const target = data.prompts[i];
        if (document.getElementById("orderQuestion").textContent!==target.question) throw Error("Changed question");
        const shown = Array.from(document.querySelectorAll("#orderPassage li"),li=>li.textContent).join(" ");
        if (shown!==target.text) throw Error("Changed order");
        ["base","uniform","race","audit"].forEach((name,k) => {
          const codes = data.answers[k === 0 ? name : seed+"-"+name+"-steps"];
          const code = codes[i], t=i-i%6;
          const fields = document.getElementById("orderAnswers").children[k].children;
          if (fields[1].textContent!==(data.words[Math.abs(code)-1] || "(empty)")) throw Error("Wrong answer");
          if (fields[2].textContent!==(code>0?"Correct":"Miss")) throw Error("Wrong grade");
          if (fields[3].textContent!==codes.slice(t,t+6).filter(x=>x>0).length+" / 6") throw Error("Wrong block");
          seen++;
        });
      }
      return seen;
    });
    assert.equal(count,2304);
  }
  await page.locator("#qaOrder summary").click();
  await page.locator("#qaLive summary").click();
  assert.equal(await page.locator("#qaLiveGrid tbody tr").count(),3);
  assert.match(await page.locator("#qaLiveDetails").textContent(), /311 observed grades/);
  assert.match(await page.locator("#qaLiveGrid").textContent(), /820/);
  await shot("qa-stops","qaLive");
  await layout();
  await page.locator("#qaLive summary").click();
  await page.locator("#qaExtras summary").click();
  const follow = await page.locator("#data").evaluate(e => JSON.parse(e.textContent).qaTail);
  assert.equal(follow.answers,121000);
  assert.equal(await page.locator("#qaTailTable tbody tr").count(),4);
  assert.ok((await text("qaTailScope")).includes(follow.main+" SQuAD"));
  await page.locator("#qaChange summary").click();
  assert.equal(await page.locator("#qaYears tbody tr").count(),4);
  await shot("qa-expanded","qaPanel");
  const decimal = x => x.toLocaleString("en-US",{minimumFractionDigits:2,maximumFractionDigits:2}).replace("-","−");
  for (const budget of ["steps","work"]) {
    await select("qaBudget",budget);
    const race = follow.sampled["race-"+budget];
    assert.equal(await page.locator("#qaTailTable tbody tr").nth(2).locator("td").nth(2).textContent(),
      race.recovered.toLocaleString("en-US"));
    assert.equal(await page.locator("#qaControls tbody tr").count(),budget === "steps" ? 9 : 8);
    for (const cohort of ["main","short","long","regular","adversarial"]) {
      await select("qaSet",cohort);
      assert.ok((await text("qaNote")).includes(qa.size.cohorts[cohort].questions.toLocaleString("en-US")+" questions"));
      for (const metric of ["em","greedy","first","text_em","f1"]) {
        await select("qaMetric",metric);
        assert.match(await text("qaNote"),cohort === "main" && metric === "em" ? /six planned/ : /pointwise/);
        const visible = await page.locator("#qaScores strong").allInnerTexts();
        assert.deepEqual(visible, ["uniform","race","audit","census"].map(arm =>
          decimal(qa.results[arm+"-"+budget][cohort][metric]) + (metric === "f1" ? "" : "%")));
        const lows = qa.primary.filter(r => r.budget === budget).map(r =>
          cohort === "main" && metric === "em" ? r.paired.low :
            qa.pointwise[budget+"/"+r.arm+"-"+r.reference][cohort][metric].low);
        const ranges = await page.locator(".qaRow span:last-child").allInnerTexts();
        assert.equal(ranges.length,3);
        for (const [i,low] of lows.entries()) {
          assert.ok(ranges[i].includes(decimal(Math.abs(low) < 0.005 ? 0 : low)+","));
        }
        await layout();
      }
    }
  }
  await shot("qa-matched","qaPanel");
  await select("qaBudget","steps");
  await select("qaSet","main");
  await select("qaMetric","em");
  await page.locator("#qaExtras summary").click();
  await page.locator("#qaChange summary").click();
  await shot("language","language");
  await page.locator("#numberContrasts summary").click();
  await page.locator("#answerChecks summary").click();
  await page.locator("#wordingCheck summary").click();
  assert.match(await text("promptEffect"), /5\.44% to 0\.79%/);
  for (const instruction of ["words","numbers"]) {
    await select("instruction",instruction);
    for (const rate of ["high","low"]) {
      await select("rate",rate);
      for (const [metric,constant] of [["one","13.89%"],["two","0.00%"],["sampled","3.93%"]]) {
        await select("digits",metric);
        assert.equal(await page.locator("#tuning .meter").count(),8);
        assert.equal(await page.locator("#tuning .meter:last-child b").textContent(),constant);
        assert.equal(await page.locator("#numberIntervals tbody tr").count(),3);
        assert.equal(await page.locator("#controlTable tbody tr").count(),7);
        assert.equal(await page.locator("#changeTable tbody tr").count(),3);
        if (rate === "high") {
          assert.match(await text("changeTable"), /\+0\.219/);
          assert.match(await text("interactionNote"), /0\.020/);
        } else {
          assert.match(await text("changeTable"), /−0\.043/);
          assert.match(await text("interactionNote"), /0\.005/);
        }
        if (instruction === "words" && rate === "high") {
          assert.match(await text("numberIntervals"), /\+0\.202, \+0\.433/);
          assert.match(await text("controlTable"), /2\.44%/);
        }
        if (instruction === "numbers" && rate === "high") {
          assert.match(await text("numberIntervals"),/−0\.402, \+0\.001/);
          assert.match(await text("controlTable"),/2\.54%/);
        }
        await layout();
      }
    }
  }
  await shot("controls","answerChecks");
  await select("rate","high");
  await shot("change","wordingCheck");
  if (width <= 390) {
    const box = page.locator("#changeTable");
    const row = page.locator("#changeTable tbody th").first();
    const left = (await row.boundingBox()).x;
    assert.equal(await box.getAttribute("tabindex"), "0");
    assert.match(await box.getAttribute("aria-label"), /Scroll horizontally/);
    await box.focus();
    await page.keyboard.press("ArrowRight");
    await page.waitForFunction(() => document.getElementById("changeTable").scrollLeft > 1);
    await box.evaluate(el => { el.scrollLeft = el.scrollWidth; });
    await page.waitForFunction(() => !document.getElementById("changeTable").classList.contains("more"));
    assert.ok(Math.abs((await row.boundingBox()).x - left) < 2, "First column should stay in view");
    await shot("scrolled","wordingCheck");
  }
  await press("launchChoice","32");
  await press("launchChoice","8");
  assert.match(await text("languageChart"),/0.00 pp/);
  await press("launchChoice","16");
  assert.match(await text("languageChart"),/38.88 → 25.26/);
  await page.locator("#parsers summary").click();
  assert.match(await text("parserTable"), /\+1\.95/);
  assert.match(await text("parserTable"), /−2\.55/);
  await select("tieRule","recorded");
  assert.match(await text("parserTable"), /−2\.78/);
  await layout();
  await select("tieRule","integrated");
  await shot("parsers","parsers");
  await page.locator("#blind summary").click();
  assert.match(await text("hiddenUpdate"), /−0.477/);
  await page.locator("#slope").focus();
  await page.keyboard.press("End");
  assert.match(await text("hiddenUpdate"), /\+0.404/);
  assert.match(await text("hiddenUpdate"), /\+1.285/);
  await layout();
  await shot("blind","blind");
  await shot("events","recovery");
  for (let i = 0; i < 6; i++) {
    await select("trial",String(i));
    assert.equal(await page.locator("#gantt .lost").count(),1);
    await layout();
  }
  await shot("latency","timing");
  await page.locator("#mix summary").click();
  for (const task of ["grid","arithmetic"]) {
    await select("physicalTask",task);
    await page.locator("#escape").press("Home");
    assert.equal(await text("escapeOut"),"0%");
    await page.locator("#escape").press("End");
    assert.equal(await text("escapeOut"),"100%");
    assert.equal(await page.locator("#mixTable tbody tr").count(),3);
    assert.match(await text("mixNotes"), /ms deadline/);
    await shot("mix-"+task,"mix");
    for (const scenario of ["first","shared","healthy"]) {
      await select("scenario",scenario);
      for (const p of ["p50","p95","p99"]) await select("percentile",p);
      await layout();
    }
  }
  // All relevant disclosures have been opened. Check real rendered colors
  // against the solid dark background, including every table heading.
  const faint = await page.evaluate(() => {
    function lum(css) {
      const [r,g,b] = css.match(/[\d.]+/g).map(Number).map(n => n/255)
        .map(u => u <= .04045 ? u/12.92 : ((u+.055)/1.055)**2.4);
      return .2126*r + .7152*g + .0722*b;
    }
    const panel = document.querySelector("#language");
    const bg = lum(getComputedStyle(panel).backgroundColor);
    return Array.from(panel.querySelectorAll("p, th, td, label, summary, .smallcap"))
      .filter(el => el.getClientRects().length && el.innerText.trim())
      .filter(el => (lum(getComputedStyle(el).color)+.05)/(bg+.05) < 4.5)
      .map(el => el.innerText.slice(0,50));
  });
  assert.deepEqual(faint, [], "Low-contrast text in the language section: " + faint);
  const file = page.waitForEvent("download");
  await page.locator("#download").click();
  assert.equal((await file).suggestedFilename(),"hedged-rollouts-explorer.json");
  assert.deepEqual(requests,[]);
  assert.deepEqual(errors,[]);
  await page.close();
  console.log(width, "px layout, controls and offline behavior passed");
}
(async () => {
  const file = process.argv[2] || "docs/index.html";
  const folder = process.argv[3];
  const source = readFileSync(file,"utf8");
  checkPairs(source);
  if (folder === "--counts-only") return;
  const {chromium} = require("playwright");
  if (folder) mkdirSync(folder,{recursive:true});
  const browser = await chromium.launch({headless:true,executablePath:process.env.CHROMIUM || undefined});
  try {
    for (const width of [1360,390,768,320]) await inspect(browser,source,width,folder);
  } finally {
    await browser.close();
  }
})().catch(e => {console.error(e); process.exitCode = 1;});
