/* Small DOM + API helpers (no framework). */
window.h = function (tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "html") el.innerHTML = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "dataset") Object.assign(el.dataset, v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  const add = (c) => { if (c == null || c === false) return; if (Array.isArray(c)) c.forEach(add); else el.append(c.nodeType ? c : document.createTextNode(String(c))); };
  kids.forEach(add);
  return el;
};
window.api = async function (path, opts) {
  let r;
  try { r = await fetch(path, opts); } catch (e) { throw { code: "network", message: t("server_down") }; }
  let body = null;
  try { body = await r.json(); } catch (e) {}
  if (!r.ok) throw { status: r.status, ...(body && body.detail ? (typeof body.detail === "string" ? { message: body.detail } : body.detail) : { message: r.statusText }) };
  return body;
};
/* Element.replaceChildren(null) renders the text "null": always filter falsy children (this was the Assistant-page "null" bug). */
window.fill = (el, ...kids) => el.replaceChildren(...kids.flat(Infinity).filter((k) => k != null && k !== false));
/* `code` segments inside translated strings become <code dir=ltr> */
window.rich = (s) => s.split("`").map((p, i) => (i % 2 ? h("code", { class: "ltr" }, p) : p));
window.fileUrl = (id, name) => `/api/analyses/${id}/files/${name}`;
window.className_ = (c) => t("c_" + c);
window.last = { get: () => localStorage.getItem("derma.last"), set: (v) => localStorage.setItem("derma.last", v), clear: () => localStorage.removeItem("derma.last") };
window.spinner = (txt) => h("div", { class: "row muted", role: "status" }, h("span", { class: "spin" }), txt || t("loading"));
window.errBox = (e, retry) => h("div", { class: "notice bad", role: "alert" }, (e && e.message) || t("error"), retry ? [" ", h("button", { class: "btn sm ghost", onclick: retry }, t("retry"))] : null);
window.badge = (cls, txt) => h("span", { class: "pill " + cls }, txt);
