/* Router, navigation, language and theme handling. */
(function () {
const ROUTES = ["home", "analysis", "journey", "results", "history", "assistant", "performance", "about", "settings"];
const ICON = { home: "M4 11l8-7 8 7v9h-5v-6H9v6H4z", analysis: "M12 3v12m0-12l-4 4m4-4l4 4M4 17v3h16v-3", journey: "M5 6h4v4H5zM15 6h4v4h-4zM10 8h4M7 10v4a3 3 0 003 3h4", results: "M5 20V10M12 20V4M19 20v-7", history: "M12 7v5l3 2M4 12a8 8 0 108-8 8 8 0 00-6 2.7M4 4v4h4", assistant: "M4 5h16v11H9l-5 4z", performance: "M4 19h16M7 16v-5M12 16V7M17 16v-8", about: "M12 8h.01M11 12h1v5h1M12 3a9 9 0 100 18 9 9 0 000-18z", settings: "M12 15a3 3 0 100-6 3 3 0 000 6zM19 12l2-1-2-4-2 .5-1.5-1L15 4h-4l-.5 2.5-1.5 1L7 7l-2 4 2 1" };
const $ = (s) => document.querySelector(s);
const parse = () => { const raw = location.hash.replace(/^#\/?/, "") || "home"; const [path, qs] = raw.split("?"); const [name, param] = path.split("/"); return { name: ROUTES.includes(name) ? name : "home", param, q: Object.fromEntries(new URLSearchParams(qs || "")) }; };
function applyLang(l) {
  const d = document.documentElement; d.lang = l; d.dir = LANGS[l].dir; localStorage.setItem("derma.lang", l);
  document.querySelectorAll("[data-i18n]").forEach((e) => (e.textContent = t(e.dataset.i18n)));
}
function nav(cur) {
  $("#nav").replaceChildren(...ROUTES.map((r) => h("a", { href: "#/" + r, "aria-current": r === cur ? "page" : null },
    h("svg", { viewBox: "0 0 24 24", width: 20, height: 20, fill: "none", stroke: "currentColor", "stroke-width": 2, "stroke-linecap": "round", "stroke-linejoin": "round", html: `<path d="${ICON[r]}"/>` }), t("nav_" + r))));
}
async function banner() {
  const b = $("#banner");
  try {
    const s = await api("/api/status"); const smoke = Object.values(s.models).some((m) => m.available && m.smoke_test);
    b.hidden = !smoke; b.textContent = smoke ? t("smoke_warn") : "";
  } catch (e) { b.hidden = false; b.textContent = t("server_down"); }
}
let token = 0;
async function render() {
  const { name, param, q } = parse(), my = ++token, view = $("#view");
  nav(name); $("#pageTitle").textContent = t("nav_" + name); document.title = `${t("nav_" + name)} · DermaVision AI`;
  view.replaceChildren(spinner());
  try { const node = await PAGES[name](param, q); if (my === token) view.replaceChildren(node); }
  catch (e) { if (my === token) view.replaceChildren(errBox(e, render)); }
  closeMenu(); banner();
}
function setLang(l) { applyLang(l); render(); }
function setTheme(v) { localStorage.setItem("derma.theme", v); document.documentElement.dataset.theme = v === "system" ? (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light") : v; if (parse().name === "settings") render(); }
function closeMenu() { $("#side").classList.remove("open"); $("#scrim").hidden = true; $("#menuBtn").setAttribute("aria-expanded", "false"); }
window.App = { render, setLang, setTheme };
document.addEventListener("DOMContentLoaded", () => {
  applyLang(localStorage.getItem("derma.lang") || "en");
  $("#langBtn").onclick = () => setLang(lang() === "en" ? "ar" : "en");
  $("#themeBtn").onclick = () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  $("#menuBtn").onclick = () => { const o = $("#side").classList.toggle("open"); $("#scrim").hidden = !o; $("#menuBtn").setAttribute("aria-expanded", o); };
  $("#scrim").onclick = closeMenu;
  addEventListener("hashchange", () => { render(); $("#view").focus({ preventScroll: true }); });
  matchMedia("(prefers-color-scheme: dark)").addEventListener?.("change", () => { if ((localStorage.getItem("derma.theme") || "system") === "system") setTheme("system"); });
  render();
});
})();
