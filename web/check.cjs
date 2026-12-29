/* Optional local integration test. Requires Node, Playwright and Chromium.
   Usage: node web/check.cjs [path-to-index] [screenshot-directory] */
"use strict";
const assert = require("node:assert/strict");
const path = require("node:path");
const {mkdirSync,readFileSync} = require("node:fs");
const {chromium} = require("playwright");

async function inspect(browser, source, width, capture) {
  const page = await browser.newPage({viewport:{width,height:940}, deviceScaleFactor:1});
  const errors = [];
  const requests = [];
  page.setDefaultTimeout(30000);
  page.on("pageerror", e => errors.push(e.message));
  page.on("request", r => requests.push(r.url()));
  await page.setContent(source);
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
      const overflow = Array.from(document.querySelectorAll('nav,section,main,body,.wrap,footer,.ticket,.lane,.inline,.seg,.meter,.lead,.quick'));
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
  if (folder) mkdirSync(folder,{recursive:true});
  const browser = await chromium.launch({headless:true,executablePath:process.env.CHROMIUM || undefined});
  try {
    for (const width of [1360,390,768,320]) await inspect(browser,readFileSync(file,"utf8"),width,folder);
  } finally {
    await browser.close();
  }
})().catch(e => {console.error(e); process.exitCode = 1;});
