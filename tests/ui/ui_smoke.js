// Headless UI smoke test (jsdom). Usage: node ui_smoke.js <baseUrl> <analysisId> [--with-models]
const { JSDOM, ResourceLoader, VirtualConsole } = require("jsdom");
const [base, id] = process.argv.slice(2);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const settle = async (d, max = 6000) => { await sleep(120); for (let t = 0; t < max; t += 50) { if (!d.querySelector("#view .spin")) break; await sleep(50); } await sleep(80); };
class Loader extends ResourceLoader { fetch(url, o) { return url.startsWith(base) ? super.fetch(url, o) : Promise.resolve(Buffer.from("")); } }
(async () => {
  const errors = [], vc = new VirtualConsole();
  vc.on("jsdomError", (e) => errors.push("jsdomError: " + (e.detail || e.message)));
  vc.on("error", (e) => errors.push("console.error: " + e));
  const dom = await JSDOM.fromURL(base + "/", { runScripts: "dangerously", resources: new Loader(), pretendToBeVisual: true, virtualConsole: vc, beforeParse(w) {
    w.fetch = (u, o) => fetch(new URL(u, base), o); w.matchMedia = (q) => ({ matches: false, addEventListener() {}, addListener() {} });
    w.confirm = () => true; w.URL.createObjectURL = () => "blob:x"; w.Element.prototype.scrollIntoView = function () {};
  } });
  const w = dom.window, d = w.document, fails = [];
  await sleep(500);
  const routes = ["home", "analysis", "results/" + id, "results", "journey/" + id, "history", "assistant", "assistant?ctx=1", "performance", "about", "settings"];
  for (const lang of ["en", "ar"]) {
    w.App.setLang(lang); await sleep(100);
    if (d.documentElement.dir !== (lang === "ar" ? "rtl" : "ltr")) fails.push(`${lang}: dir wrong`);
    for (const r of routes) {
      w.location.hash = "#/" + r; await settle(d);
      const v = d.querySelector("#view"), txt = v.textContent;
      if (!txt.trim() || v.querySelector(".spin")) fails.push(`${lang} ${r}: empty or still loading`);
      if (v.querySelector(".notice.bad[role=alert]")) fails.push(`${lang} ${r}: error box: ${v.querySelector("[role=alert]").textContent}`);
      const clone = v.cloneNode(true); clone.querySelectorAll(".ltr,pre,code,.params,dl.kv").forEach((e) => e.remove());
      if (/(^|[\s\u2066-\u2069])(null|undefined|NaN)([\s\u2066-\u2069]|$)|\[object/.test(clone.textContent)) fails.push(`${lang} ${r}: stray null/undefined text`);
      if (r === "about") { const c = [...v.querySelectorAll(".techs .tech")]; if (c.length < 10 || c.some((x) => x.getAttribute("dir") !== "ltr")) fails.push(`${lang} about: technology chips missing or not LTR-isolated`); if (v.querySelector("code") === null) fails.push("about: S5 path not rendered as code"); }
      if (r === "assistant" && lang === "ar" && !v.querySelector(".notice code")) fails.push("assistant: command not rendered as <code>");
      if (r.startsWith("results/") && !v.querySelector("img[src*='original.png']")) fails.push(`${lang} ${r}: no original image`);
      if (r.startsWith("journey/")) {
        if (!v.querySelectorAll(".timeline li").length) fails.push(`${lang} journey: no timeline`);
        if (d.querySelector(".cmp")) fails.push(`${lang} journey: a not-executed step must not show a before/after slider`);
        if (!d.querySelector(".notice.bad")) fails.push(`${lang} journey: not-trained note missing`);
        d.querySelector("#tab-lab").click(); await sleep(60);
        if (d.querySelectorAll(".timeline li").length < 15) fails.push("lab steps missing");
        v.querySelectorAll(".timeline button")[1].click(); await sleep(60);
        const rng = d.querySelector(".cmp input[type=range]"); rng.value = 20; rng.dispatchEvent(new w.Event("input"));
        if (!d.querySelector(".cmp .ov").style.clipPath.includes("80%")) fails.push("slider did not move");
      }
    }
  }
  // every table on the performance page must have a header row (regression: shared <thead> node moved between tables)
  w.location.hash = "#/performance"; await settle(d);
  d.querySelectorAll("#view table.tbl").forEach((t, i) => { if (!t.querySelector("thead th")) fails.push("performance: table " + i + " has no header row"); });
  // theme switch and persistence
  w.App.setTheme("dark"); if (d.documentElement.dataset.theme !== "dark" || w.localStorage.getItem("derma.theme") !== "dark") fails.push("theme not applied");
  w.App.setLang("en"); if (w.localStorage.getItem("derma.lang") !== "en") fails.push("lang not persisted");
  // assistant: send a question, expect an honest 'no index' state
  w.location.hash = "#/assistant"; await sleep(400);
  const ta = d.querySelector(".chat-in textarea"); ta.value = "What is dermoscopy?"; d.querySelector(".chat-in .btn").click(); await sleep(700);
  if (!d.querySelector(".msg.a .notice")) fails.push("assistant gave no state notice");
  const missing = [...w.__missing]; if (missing.length) fails.push("missing translations: " + missing.join(", "));
  if (errors.length) fails.push(...errors.slice(0, 5));
  if (fails.length) { console.log("FAIL\n" + fails.join("\n")); process.exit(1); }
  console.log("UI SMOKE OK: " + routes.length * 2 + " page renders (en+ar), slider, tabs, theme, chat");
  process.exit(0);
})().catch((e) => { console.log("CRASH", e); process.exit(2); });
