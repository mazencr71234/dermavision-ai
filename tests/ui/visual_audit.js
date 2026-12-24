// Real-browser audit (headless Chromium): every page x {en,ar} x {light,dark} x {desktop,mobile}.
// Checks: stray "null/undefined" text, horizontal overflow, WCAG text contrast, font loading, optional screenshots.
// Usage: node visual_audit.js <baseUrl> <analysisId> <outDir> [--shots]
// Needs: npm i puppeteer-core @sparticuz/chromium   (or set CHROME_PATH to a local Chrome/Edge)
const fs = require("fs"), path = require("path");
const puppeteer = require("puppeteer-core");
const [base, id, out] = process.argv.slice(2), shots = process.argv.includes("--shots");
async function exe() {
  if (process.env.CHROME_PATH) return { path: process.env.CHROME_PATH, args: [] };
  const c = require("@sparticuz/chromium"), k = c.default || c;
  return { path: await k.executablePath(), args: k.args || [] };
}
const ROUTES = ["home", "analysis", "results/" + id, "journey/" + id, "history", "assistant", "performance", "about", "settings"];
const inPage = (lang) => {
  const parse = (c) => { const m = c.match(/rgba?\(([^)]+)\)/) || c.match(/color\(srgb ([^)]+)\)/); if (!m) return null; let v = m[1].split(/[ ,\/]+/).filter(Boolean).map(Number); if (c.startsWith("color(")) v = v.map((x, i) => (i < 3 ? x * 255 : x)); return { r: v[0], g: v[1], b: v[2], a: v[3] ?? 1 }; };
  const over = (f, b) => ({ r: f.r * f.a + b.r * (1 - f.a), g: f.g * f.a + b.g * (1 - f.a), b: f.b * f.a + b.b * (1 - f.a), a: 1 });
  const bgOf = (el) => { const st = []; for (let e = el; e; e = e.parentElement) { const c = parse(getComputedStyle(e).backgroundColor); if (c && c.a > 0) { st.push(c); if (c.a >= 1) break; } } let b = { r: 255, g: 255, b: 255, a: 1 }; for (const c of st.reverse()) b = over(c, b); return b; };
  const lum = (c) => { const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }; return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b); };
  const ratio = (a, b) => { const x = lum(a), y = lum(b); return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05); };
  const res = { stray: [], overflow: [], contrast: [], sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth };
  const root = document.querySelector("#view");
  const skipSel = ".ltr,pre,code,.params,.kv,input,textarea";
  const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n; (n = w.nextNode()); ) {
    const tx = n.nodeValue.trim(); if (!tx) continue; const el = n.parentElement; if (!el || el.closest("script,style,svg")) continue;
    if (/^(null|undefined|NaN|\[object \w+\])$/.test(tx) || (!el.closest(skipSel) && /(^|\s)(null|undefined|NaN)(\s|$)/.test(tx))) res.stray.push(tx.slice(0, 60) + " <" + el.tagName.toLowerCase() + "." + el.className + ">");
    const cs = getComputedStyle(el); if (cs.visibility === "hidden" || cs.display === "none" || el.offsetParent === null && cs.position !== "fixed") continue;
    const fg = parse(cs.color); if (!fg) continue; const bg = bgOf(el), f = over(fg, bg), r = ratio(f, bg);
    const size = parseFloat(cs.fontSize), bold = parseInt(cs.fontWeight) >= 700, large = size >= 24 || (size >= 18.66 && bold);
    if (r < (large ? 3 : 4.5)) res.contrast.push({ r: +r.toFixed(2), text: tx.slice(0, 40), cls: el.className || el.tagName.toLowerCase(), size });
  }
  document.querySelectorAll("#view *, .side *, .top *").forEach((el) => { for (const ps of ["::before", "::after"]) { const cs = getComputedStyle(el, ps), c = cs.content; if (!c || c === "none" || c === "normal" || c === '""') continue; if (cs.display === "none" || el.offsetParent === null) continue; const fg = parse(cs.color); if (!fg) continue; const bg = bgOf(el), r = ratio(over(fg, bg), bg), size = parseFloat(cs.fontSize); if (r < (size >= 24 ? 3 : 4.5)) res.contrast.push({ r: +r.toFixed(2), text: ps + " " + c.slice(0, 20), cls: el.className || el.tagName.toLowerCase(), size }); } });
  const vw = document.documentElement.clientWidth;
  document.querySelectorAll("#view *, .top *").forEach((e) => { const b = e.getBoundingClientRect(); if (b.width && (b.right > vw + 1 || b.left < -1) && !e.closest(".scroll,.timeline,.chips,.cmp,pre")) res.overflow.push(e.tagName.toLowerCase() + "." + e.className + " [" + Math.round(b.left) + "," + Math.round(b.right) + "] vw=" + vw); });
  res.fontOk = lang === "ar" ? document.fonts.check('16px "IBM Plex Sans Arabic"', "مرحبا") : document.fonts.check('16px "Plus Jakarta Sans"', "Abc");
  res.fonts = { lang, ok: res.fontOk };
  res.dir = document.documentElement.dir; res.title = document.title; res.empty = !root.textContent.trim();
  return res;
};
(async () => {
  const e = await exe(), b = await puppeteer.launch({ args: [...e.args, "--no-sandbox", "--disable-gpu"], executablePath: e.path, headless: "shell" });
  if (shots) fs.mkdirSync(out, { recursive: true });
  const report = [], uniq = (a) => [...new Set(a)];
  for (const vp of [{ n: "desktop", w: 1280, h: 860 }, { n: "mobile", w: 390, h: 800 }]) for (const lang of ["en", "ar"]) for (const theme of ["light", "dark"]) {
    const page = await b.newPage(); await page.setViewport({ width: vp.w, height: vp.h, deviceScaleFactor: 1 });
    await page.evaluateOnNewDocument((l, t) => { localStorage.setItem("derma.lang", l); localStorage.setItem("derma.theme", t); }, lang, theme);
    const errs = []; page.on("pageerror", (x) => errs.push(String(x))); page.on("requestfailed", (r) => { if (r.url().startsWith(base)) errs.push("failed: " + r.url()); });
    for (const r of ROUTES) {
      await page.goto(base + "/#/" + r, { waitUntil: "networkidle0" }); await page.reload({ waitUntil: "networkidle0" });
      await page.waitForFunction(() => !document.querySelector("#view .spin"), { timeout: 8000 }).catch(() => {}); await new Promise((r) => setTimeout(r, 350));
      const res = await page.evaluate(inPage, lang); res.key = `${vp.n}/${lang}/${theme}/${r.split("/")[0]}`; res.errs = [...errs]; report.push(res);
      if (shots && (vp.n === "desktop" || ["home", "assistant", "about", "results", "journey"].includes(r.split("/")[0]))) await page.screenshot({ path: path.join(out, `${vp.n}-${lang}-${theme}-${r.split("/")[0]}.png`), fullPage: true });
    }
    await page.close();
  }
  await b.close();
  const bad = report.filter((r) => r.stray.length || r.overflow.length || r.contrast.length || r.errs.length || r.empty || r.sw > r.cw + 1 || !r.fontOk);
  const agg = {}; for (const r of report) for (const c of r.contrast) { const k = c.cls + " | " + c.text; (agg[k] = agg[k] || { ratio: c.r, size: c.size, pages: new Set() }).pages.add(r.key.split("/").slice(1).join("/")); }
  console.log(`pages audited: ${report.length}; pages with issues: ${bad.length}`);
  for (const r of bad) { const m = []; if (r.stray.length) m.push("STRAY " + uniq(r.stray).join(" ; ")); if (r.overflow.length) m.push("OVERFLOW " + uniq(r.overflow).slice(0, 3).join(" ; ")); if (r.sw > r.cw + 1) m.push(`H-SCROLL ${r.sw}>${r.cw}`); if (r.errs.length) m.push("ERR " + uniq(r.errs).join(" ; ")); if (r.empty) m.push("EMPTY"); if (!r.fontOk) m.push("FONT not loaded for " + r.fonts.lang); if (r.contrast.length) m.push(`contrast x${r.contrast.length}`); console.log(" -", r.key, "::", m.join(" | ")); }
  console.log("\nLOW-CONTRAST ELEMENTS (aggregated):"); Object.entries(agg).sort((a, b) => a[1].ratio - b[1].ratio).slice(0, 25).forEach(([k, v]) => console.log(`  ${v.ratio}:1  ${k}  (${[...v.pages].slice(0, 3).join(", ")}${v.pages.size > 3 ? ", +" + (v.pages.size - 3) : ""})`));
  fs.writeFileSync(path.join(out || ".", "audit.json"), JSON.stringify(report, null, 1)); process.exit(bad.length ? 1 : 0);
})().catch((e) => { console.log("CRASH", e); process.exit(2); });
