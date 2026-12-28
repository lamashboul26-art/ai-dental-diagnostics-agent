// Automatic product tour for the demo video. Runs only with ?demo=1 (real app, real models, real Gemini).
(() => {
  const P = new URLSearchParams(location.search);
  const IMG = P.get("img") || "", CODE = P.get("code") || "1234", TYPE = P.get("type") || "";
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const t0 = performance.now();
  const mark = name => fetch("/api/demo_mark", {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({name, t: (performance.now() - t0) / 1000})}).catch(() => {});

  // ---- fake cursor with click ripple ----
  const css = document.createElement("style");
  css.textContent = `#dcur{position:fixed;left:0;top:0;width:26px;height:26px;z-index:99999;pointer-events:none;
      transition:transform .9s cubic-bezier(.45,.05,.25,1);filter:drop-shadow(0 2px 3px #0009)}
    .drip{position:fixed;z-index:99998;width:14px;height:14px;margin:-7px 0 0 -7px;border-radius:50%;border:3px solid #37c8ff;
      pointer-events:none;animation:drip .6s ease-out forwards}
    @keyframes drip{to{transform:scale(3.4);opacity:0}}
    .dhl{outline:3px solid #37c8ff !important;outline-offset:3px;border-radius:10px;transition:outline-color .3s}
    *{cursor:none !important}`;
  document.head.appendChild(css);
  const cur = document.createElement("div");
  cur.id = "dcur";
  cur.innerHTML = `<svg viewBox="0 0 24 24" width="26" height="26"><path d="M4 2l15 9-6.5 1.6L16 20l-3 1.4-3.4-7.3L4 18z" fill="#fff" stroke="#0b1430" stroke-width="1.4" stroke-linejoin="round"/></svg>`;
  document.body.appendChild(cur);
  let cx = innerWidth / 2, cy = innerHeight / 2;
  cur.style.transform = `translate(${cx}px,${cy}px)`;

  const el = q => typeof q === "string" ? document.querySelector(q) : q;
  async function moveTo(q, opt = {}) {
    const e = el(q); if (!e) return null;
    if (opt.scroll !== false) { e.scrollIntoView({block: opt.block || "center", behavior: "smooth"}); await sleep(650); }
    const r = e.getBoundingClientRect();
    cx = r.left + r.width * (opt.fx ?? .5); cy = r.top + r.height * (opt.fy ?? .5);
    cur.style.transform = `translate(${cx}px,${cy}px)`;
    await sleep(opt.ms ?? 950);
    return e;
  }
  async function click(q, opt = {}) {
    const e = await moveTo(q, opt); if (!e) return null;
    const d = document.createElement("div"); d.className = "drip"; d.style.left = cx + "px"; d.style.top = cy + "px";
    document.body.appendChild(d); setTimeout(() => d.remove(), 700);
    await sleep(120); e.click(); await sleep(opt.after ?? 500);
    return e;
  }
  async function hover(q, ms = 1600, opt = {}) {
    const e = await moveTo(q, opt); if (!e) return;
    e.classList.add("dhl"); await sleep(ms); e.classList.remove("dhl");
  }
  async function typeInto(q, text, delay = 110) {
    const e = await click(q); if (!e) return;
    e.value = "";
    for (const ch of text) { e.value += ch; e.dispatchEvent(new Event("input", {bubbles: true})); await sleep(delay); }
  }
  async function waitFor(fn, maxMs = 120000) {
    const s = performance.now();
    while (!fn()) { if (performance.now() - s > maxMs) return false; await sleep(300); }
    return true;
  }
  const scrollTop = async () => { window.scrollTo({top: 0, behavior: "smooth"}); await sleep(700); };

  async function tour() {
    window.print = () => {};                          // never open the print dialog during the tour
    await sleep(2500);
    mark("start");

    // Segment 2: interface tour
    mark("seg2_ui");
    await hover("nav", 2200, {block: "nearest"});
    await hover(".steps", 2400, {block: "nearest"});
    await hover("#drop", 2000);
    await hover("#stage", 2000);
    await hover(".tabs", 2200);
    await scrollTop();

    // Segment 3: upload
    mark("seg3_upload");
    await typeInto("#pcode", CODE, 180);
    await sleep(500);
    await moveTo("#drop");
    const blob = await (await fetch("/api/records/" + encodeURIComponent(IMG) + "/image")).blob();
    setFile(new File([blob], "panoramic_xray.jpg", {type: blob.type || "image/jpeg"}));
    $("drop").classList.add("over"); await sleep(900); $("drop").classList.remove("over");
    await sleep(2200);
    if (TYPE) $("itype").value = TYPE;
    await hover("#itype", 2000);
    await click("#run", {after: 300});

    // Segment 4: analysis running (real)
    mark("seg4_running");
    await moveTo("#stage", {ms: 600});
    await waitFor(() => S.analysed && !busy() && (S.report || S.llmError || !S.boxes.length));
    mark("results_ready");
    await sleep(800);

    // Segment 5: results on the image
    mark("seg5_results");
    await moveTo("#stage", {ms: 1200});
    const boxes = [...document.querySelectorAll("#overlay .box")].slice(0, 4);
    for (const b of boxes) await hover(b, 1500, {scroll: false});
    await hover("#legend", 1800);
    await hover(".tooth", 1800);

    // Segment 6: tooth chart and priority
    mark("seg6_chart");
    const teeth = [...document.querySelectorAll("#odonto .t.on")];
    await hover("#odonto", 1500);
    for (const t of teeth.slice(0, 2)) { await click(t, {after: 1800}); }
    await hover(".triage", 2200);

    // Segment 7: zoom and heatmap
    mark("seg7_zoom");
    await click("[data-zoom]", {after: 3200});
    await click("#zIn", {scroll: false, after: 1500});
    await click("#zClose", {scroll: false, after: 600});
    await click("#heatBtn", {after: 400});
    await waitFor(() => !$("heatImg").hidden, 30000);
    await moveTo("#stage", {ms: 3500});
    await click("#heatBtn", {after: 600});

    // Segment 8: Gemini report
    mark("seg8_report");
    await hover(".fcard", 2600);
    await click('[data-tab="explanation"]', {after: 3800});
    await click('[data-tab="recommendations"]', {after: 3800});
    await click('[data-tab="findings"]', {after: 1500});

    // Segment 9: dentist review
    mark("seg9_review");
    await click("#acceptAll", {after: 1500});
    const rej = document.querySelectorAll(".mini.rej");
    const last = rej[rej.length - 1];
    if (last) {
      await click(last, {after: 800});
      const id = last.dataset.id;
      const note = document.querySelector(`.rnote[data-id="${id}"]`);
      if (note) await typeInto(note, "Overlap shadow, not a lesion", 70);
      note && note.dispatchEvent(new Event("change", {bubbles: true}));
    }
    await click("#revise", {after: 400});
    await waitFor(() => !busy(), 90000);
    await sleep(1500);
    await click("#save", {after: 2200});

    // Segment 10: PDF and patient summary
    mark("seg10_summary");
    await hover("#pdf", 2200);
    await click("#psum", {after: 400});
    await waitFor(() => !$("psBody").innerText.includes("Writing"), 60000);
    await moveTo("#psBody", {scroll: false, ms: 5500});
    await click("#psClose", {scroll: false, after: 600});

    // Segment 11: records and compare
    mark("seg11_records");
    await click("#nav-records", {after: 1800});
    const chk = [...document.querySelectorAll("[data-cmp]")].slice(0, 2);
    for (const c of chk) { await moveTo(c.closest("label"), {ms: 700}); c.click(); c.dispatchEvent(new Event("change", {bubbles: true})); await sleep(500); }
    await click("#cmpGo", {after: 2500});
    await moveTo("#cmpImgs", {ms: 2500});
    await hover("#cmpTbl", 3000);

    // Segment 12: reports
    mark("seg12_reports");
    await click("#nav-reports", {after: 1500});
    await hover("#kpis", 3000, {block: "start"});
    await hover("#labelTbl", 3500);

    // Segment 13: dataset and phone
    mark("seg13_data");
    await click("#nav-data", {after: 1500});
    await hover("#modelTbl", 4000);
    await click("#nav-phone", {after: 3500});
    await click("#phoneClose", {scroll: false, after: 600});
    await click("#nav-dash", {after: 1500});
    mark("end");
  }
  window.addEventListener("load", () => setTimeout(() => tour().catch(e => { mark("error: " + e.message); }), 1500));
})();
