/* Page renderers. Each returns a DOM node (or a promise of one). */
(function () {
const CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"];
const kvList = (obj) => h("dl", { class: "kv ltr" }, Object.entries(obj).flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, typeof v === "object" ? JSON.stringify(v) : String(v))]));

/* ---------------- Home ---------------- */
function contours() {
  const s = 'http://www.w3.org/2000/svg';
  return h("div", { class: "contours-wrap", html: `<svg class="contours" viewBox="0 0 360 330" aria-hidden="true" xmlns="${s}">
  <g fill="none" stroke-linecap="round"><path d="M190 22c70 4 140 50 146 125s-52 150-138 158S34 262 28 178 86 18 190 22z" stroke="rgba(246,247,244,.16)" stroke-width="1.5"/>
  <path d="M188 52c56 4 108 42 112 102s-40 118-108 124S66 240 62 176 108 48 188 52z" stroke="rgba(246,247,244,.22)" stroke-width="1.5"/>
  <path d="M186 84c42 3 76 32 78 76s-30 86-78 90-92-34-92-80 40-90 92-86z" stroke="#D98272" stroke-width="3.5"/>
  <path d="M184 66c52 2 92 38 94 90s-36 104-90 108-106-42-108-96 54-104 104-102z" stroke="#D6AE70" stroke-width="2.2" stroke-dasharray="9 8"/>
  <path d="M60 165h250M185 30v270" stroke="rgba(246,247,244,.12)"/></g><circle cx="186" cy="166" r="5" fill="#D98272"/></svg>` });
}
async function home() {
  const root = h("div", { class: "stack" });
  root.append(h("section", { class: "hero" }, h("div", {}, h("div", { class: "eyebrow" }, t("hero_eyebrow")), h("h1", {}, t("hero_t1") + " ", h("em", {}, t("hero_t2"))), h("p", {}, t("hero_text")),
    h("div", { class: "row" }, h("a", { class: "btn coral", href: "#/analysis" }, t("cta_start")), h("a", { class: "btn ghost", style: "color:#fff;border-color:rgba(255,255,255,.35)", href: "#/assistant" }, t("cta_assistant")))), contours()));
  root.append(h("section", {}, h("h2", {}, t("workflow_title")), h("ol", { class: "steps9" }, [1, 2, 3, 4, 5, 6, 7, 8, 9].map((i) => h("li", {}, h("b", {}, t("st" + i)), h("small", { class: "muted" }, t("st" + i + "d")))))));
  const stat = h("section", { class: "card" }, h("h2", {}, t("status_title")), spinner());
  root.append(stat, h("section", { class: "notice" }, h("b", {}, t("scope_title") + ": "), t("scope_text")));
  api("/api/status").then((s) => {
    const lab = (m) => (!m.available ? ["pill-bad", t("s_none")] : m.smoke_test ? ["pill-warn", t("s_smoke")] : ["pill-good", t("s_ready")]);
    const row = (name, [c, txt]) => h("div", { class: "row" }, h("span", {}, name), h("span", { class: "sp" }), badge(c, txt));
    stat.lastChild.replaceWith(h("div", { class: "grid g3" },
      h("div", { class: "stack" }, h("h3", {}, t("s_models")), row("EfficientNetB0", lab(s.models.efficientnet)), row("SVM", lab(s.models.svm)), row("U-Net", lab(s.models.unet))),
      h("div", { class: "stack" }, h("h3", {}, t("s_rag")), row(t("nav_assistant"), s.rag.available ? ["pill-good", t("s_ready")] : s.rag.index_built ? ["pill-good", t("s_idx")] : ["pill-bad", t("s_noidx")])),
      h("div", { class: "stack" }, h("h3", {}, t("s_surf")), h("p", { class: "muted" }, s.opencv_surf_available ? t("s_surf_ok") : t("s_surf_style")))));
  }).catch((e) => stat.lastChild.replaceWith(errBox(e)));
  return root;
}

/* ---------------- Analysis (upload) ---------------- */
function analysis() {
  let file = null, busy = false;
  const root = h("div", { class: "stack" }), out = h("div", { class: "stack" });
  const input = h("input", { type: "file", accept: ".jpg,.jpeg,.png,.bmp,.tif,.tiff,image/*", hidden: true, id: "file" });
  const drop = h("div", { class: "drop", tabindex: "0", role: "button", "aria-label": t("drop_title") });
  const btn = h("button", { class: "btn", disabled: true }, t("analyze_btn"));
  let maxMb = 15;
  const paint = () => {
    drop.replaceChildren();
    if (file) { drop.append(h("div", { class: "stack" }, h("img", { src: URL.createObjectURL(file), alt: file.name }), h("div", { class: "muted ltr" }, file.name), h("small", {}, t("choose_other")))); }
    else drop.append(h("div", {}, h("div", { class: "big" }, t("drop_title")), h("p", { class: "muted" }, t("drop_hint", { mb: maxMb }))));
    btn.disabled = !file || busy;
  };
  const pick = (f) => { file = f || null; out.replaceChildren(); paint(); };
  drop.onclick = () => input.click(); drop.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } };
  input.onchange = () => pick(input.files[0]);
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => pick(e.dataTransfer.files[0]));
  btn.onclick = async () => {
    busy = true; btn.disabled = true; out.replaceChildren(spinner(t("analyzing")));
    const fd = new FormData(); fd.append("file", file);
    try {
      const r = await api("/api/analyze", { method: "POST", body: fd });
      last.set(r.analysis_id); location.hash = "#/results/" + r.analysis_id;
    } catch (e) {
      out.replaceChildren(e.validation ? validationBox(e.validation) : errBox(e));
    } finally { busy = false; btn.disabled = !file; }
  };
  api("/api/status").then((s) => { maxMb = s.max_upload_mb; paint(); }).catch(() => {});
  paint();
  root.append(h("div", {}, h("h1", { style: "font-size:2rem" }, t("an_title")), h("p", { class: "muted" }, t("an_intro"))), input, drop,
    h("div", { class: "row" }, btn), out, h("div", { class: "notice" }, t("dermo_note")), h("p", { class: "muted" }, h("small", {}, t("privacy_note"))));
  return root;
}
function validationBox(v) {
  const li = [...(v.errors || []).map((c) => h("li", { class: "e" }, t("v_" + c))), ...(v.warnings || []).filter((c) => c !== "modality_not_verified").map((c) => h("li", { class: "w" }, t("v_" + c)))];
  const m = v.metrics || {};
  return h("div", { class: "card stack" }, h("h3", {}, t("validation_title")), li.length ? h("ul", { class: "msgs" }, li) : null,
    m.width ? h("dl", { class: "kv" }, h("dt", {}, t("q_size")), h("dd", { class: "ltr" }, `${m.width}×${m.height}`), h("dt", {}, t("q_sharpness")), h("dd", {}, nf(m.sharpness)), h("dt", {}, t("q_brightness")), h("dd", {}, nf(m.brightness)), h("dt", {}, t("q_contrast")), h("dd", {}, nf(m.contrast)), h("dt", {}, t("q_saturation")), h("dd", {}, nf(m.saturation))) : null);
}

/* ---------------- Results ---------------- */
function modelCard(title, p, withProbs = true) {
  const c = h("div", { class: "card stack" }, h("div", { class: "row" }, h("h3", { style: "margin:0" }, title), h("span", { class: "sp" }), p.smoke_test ? badge("pill-warn", t("smoke")) : null));
  if (!p.available) { c.append(p.remote ? h("div", { class: "notice bad" }, t(p.reason)) : p.reason === "load_error" ? h("div", { class: "notice bad" }, t("load_error"), " ", h("span", { class: "ltr" }, p.detail || "")) : h("p", { class: "muted" }, h("small", {}, t("not_trained")))); return c; }
  if (p.smoke_test) c.append(h("div", { class: "notice bad" }, t("smoke_warn")));
  if (p.remote) c.append(h("p", { class: "muted" }, h("small", {}, t("cloud_note"), " ", h("span", { class: "ltr" }, p.model_version || ""))));
  if (p.abstained) c.append(h("div", { class: "notice" }, t("abstained", { thr: nf(p.abstain_threshold, 2) })));
  c.append(h("div", {}, h("small", { class: "muted" }, t("predicted")), h("div", { class: "big" }, className_(p.label), " ", h("span", { class: "muted ltr", style: "font-size:.9rem" }, `(${p.label})`))),
    h("div", {}, h("div", { class: "row" }, h("small", { class: "muted" }, t("confidence")), h("span", { class: "sp" }), h("b", {}, pct(p.confidence))), h("div", { class: "bar" }, h("i", { style: `width:${p.confidence * 100}%` })), h("small", { class: "muted" }, t("conf_note"))));
  if (withProbs) {
    const top = p.label;
    c.append(h("div", {}, h("small", { class: "muted" }, t("probs")), Object.entries(p.probabilities).sort((a, b) => b[1] - a[1]).map(([k, v]) =>
      h("div", { class: "prob" + (k === top ? " top" : "") }, h("span", { title: className_(k) }, h("b", {}, k)), h("div", { class: "bar" }, h("i", { style: `width:${v * 100}%` })), h("span", { class: "n" }, pct(v))))));
  }
  return c;
}
async function results(id) {
  id = id || last.get();
  if (!id) return h("div", { class: "empty card" }, h("p", {}, t("res_none")), h("a", { class: "btn", href: "#/analysis" }, t("res_goto")));
  const r = await api("/api/analyses/" + id).catch((e) => { if (e.status === 404) { last.clear(); return null; } throw e; });
  if (!r) return h("div", { class: "empty card" }, h("p", {}, t("res_none")), h("a", { class: "btn", href: "#/analysis" }, t("res_goto")));
  const P = r.predictions, root = h("div", { class: "stack" });
  root.append(h("div", { class: "row" }, h("h1", { style: "font-size:2rem;margin:0" }, t("res_title")), h("span", { class: "sp" }), h("span", { class: "muted ltr" }, r.filename)));
  root.append(h("div", { class: "notice" }, r.disclaimer[lang()]));
  const seg = P.unet, figs = [h("figure", {}, h("img", { src: fileUrl(id, "original.png"), alt: t("original") }), h("figcaption", {}, t("original")))];
  if (seg.mask) figs.push(h("figure", {}, h("img", { src: fileUrl(id, seg.overlay), alt: t("overlay") }), h("figcaption", {}, t("overlay"))), h("figure", {}, h("img", { src: fileUrl(id, seg.mask), alt: t("mask") }), h("figcaption", {}, t("mask"))));
  root.append(h("section", { class: "card stack" }, h("div", { class: "row" }, h("h2", { style: "margin:0" }, t("seg_title")), h("span", { class: "sp" }), seg.smoke_test ? badge("pill-warn", t("smoke")) : null),
    seg.mask ? null : h("p", { class: "muted" }, h("small", {}, t("seg_unavailable"))), seg.smoke_test ? h("div", { class: "notice bad" }, t("smoke_warn")) : null, h("div", { class: "imgs" }, figs),
    seg.area_fraction != null ? h("p", {}, t("seg_area") + ": ", h("b", {}, pct(seg.area_fraction))) : null));
  root.append(h("h2", {}, t("cls_title")), h("div", { class: "grid g2" }, modelCard(t("m_eff"), P.efficientnet), modelCard(t("m_svm"), P.svm)));
  if (r.models_agree !== null) root.append(h("div", { class: "notice" + (r.models_agree ? "" : " bad") }, r.models_agree ? t("agree") : t("disagree")));
  const f = r.features;
  root.append(h("div", { class: "grid g2" },
    h("section", { class: "card stack" }, h("h2", {}, t("feats_title")), h("dl", { class: "kv" }, h("dt", {}, t("f_mean")), h("dd", { class: "ltr" }, f.mean_rgb.join(", ")), h("dt", {}, t("f_dim")), h("dd", {}, f.feature_dim),
      Object.entries(f.shape).flatMap(([k, v]) => [h("dt", {}, t("f_" + k)), h("dd", {}, nf(v, 3))])), h("small", { class: "muted" }, t("f_note"))),
    validationBox(r.validation)));
  root.append(h("div", { class: "row" }, h("a", { class: "btn", href: "#/journey/" + id }, t("view_journey")), h("a", { class: "btn ghost", href: "#/assistant?ctx=1" }, t("ask_about"))));
  return root;
}

/* ---------------- Journey ---------------- */
function slider(b, a) {
  const range = h("input", { type: "range", min: 0, max: 100, value: 50, "aria-label": t("j_slider") });
  const ov = h("div", { class: "ov" }, h("img", { src: b, alt: t("j_before"), draggable: "false" })), hd = h("div", { class: "handle" });
  const set = (v) => { ov.style.clipPath = `inset(0 ${100 - v}% 0 0)`; hd.style.left = v + "%"; };
  range.oninput = () => set(+range.value); set(50);
  return h("div", { class: "cmp", dir: "ltr" }, h("img", { src: a, alt: t("j_after"), draggable: "false" }), ov, hd, h("span", { class: "tag l" }, t("j_before")), h("span", { class: "tag r" }, t("j_after")), range);
}
async function journey(id) {
  id = id || last.get();
  const none = h("div", { class: "empty card" }, h("p", {}, t("j_none")), h("a", { class: "btn", href: "#/analysis" }, t("res_goto")));
  if (!id) return none;
  const r = await api("/api/analyses/" + id).catch(() => null);
  if (!r) return none;
  let track = "pipeline", sel = 0, mode = "slider";
  const root = h("div", { class: "stack" }), body = h("div", {});
  const steps = () => r.journey.filter((s) => s.track === track);
  const detail = (s) => {
    const U = (n) => fileUrl(id, n);
    return h("div", { class: "card stack", "aria-live": "polite" },
      h("div", { class: "row" }, h("h2", { style: "margin:0" }, s.name[lang()]), h("span", { class: "sp" }), s.ok ? badge("pill-good", t("executed")) : badge("pill-bad", t("j_skipped"))),
      h("div", { class: "row" }, s.section && s.section !== "—" ? badge("", `${t("j_section")} ${s.section}`) : null, badge("", s.technique)),
      s.note ? h("div", { class: "notice" + (s.ok ? "" : " bad") }, t("note_" + s.note)) : null,
      s.ok ? h("div", { class: "tabs", role: "tablist" }, ["slider", "side"].map((m) => h("button", { role: "tab", "aria-selected": mode === m, onclick: () => { mode = m; draw(); } }, t(m === "slider" ? "j_slider" : "j_side")))) : null,
      !s.ok ? null : mode === "slider" ? slider(U(s.before), U(s.after)) : h("div", { class: "sbs" }, h("figure", {}, h("img", { src: U(s.before), alt: "" }), h("figcaption", {}, t("j_before"))), h("figure", {}, h("img", { src: U(s.after), alt: "" }), h("figcaption", {}, t("j_after")))),
      h("div", { class: "grid g2" }, h("div", {}, h("h3", {}, t("j_what")), h("p", {}, s.what[lang()])), h("div", {}, h("h3", {}, t("j_why")), h("p", {}, s.why[lang()]))),
      h("div", {}, h("h3", {}, t("j_params")), h("div", { class: "params" }, Object.entries(s.params).length ? Object.entries(s.params).map(([k, v]) => h("code", {}, `${k}: ${JSON.stringify(v)}`)) : h("span", { class: "muted" }, "—"))),
      h("div", {}, h("h3", {}, t("j_result")), kvList(s.result)));
  };
  const draw = () => {
    const list = steps(); sel = Math.min(sel, list.length - 1);
    const tl = h("ol", { class: "timeline", "aria-label": t("j_title") }, list.map((s, i) => h("li", { class: s.ok ? "" : "nx", "aria-current": i === sel ? "step" : null },
      h("button", { onclick: () => { sel = i; draw(); }, onmouseenter: () => { if (matchMedia("(hover:hover)").matches && i !== sel) { sel = i; draw(); } } }, h("b", {}, `${i + 1}. ${s.name[lang()]}`), h("small", {}, s.section !== "—" ? h("span", {}, s.section) : null, h("span", { class: "ltr" }, s.technique))))));
    body.replaceChildren(h("div", { class: "jlayout" }, h("div", {}, tl), list.length ? detail(list[sel]) : null));
    const cur = tl.querySelector("[aria-current]"); if (cur && cur.scrollIntoView) cur.scrollIntoView({ block: "nearest", inline: "nearest" });
  };
  root.append(h("div", {}, h("h1", { style: "font-size:2rem" }, t("j_title")), h("p", { class: "muted" }, t("j_intro") + " " + t("j_hint"))),
    h("div", { class: "tabs", role: "tablist" }, ["pipeline", "lab"].map((k) => h("button", { role: "tab", "aria-selected": track === k, id: "tab-" + k, onclick: (e) => { track = k; sel = 0; root.querySelectorAll("[id^=tab-]").forEach((b) => b.setAttribute("aria-selected", b.id === "tab-" + k)); desc.textContent = t(k === "pipeline" ? "j_pipeline_d" : "j_lab_d"); draw(); } }, t(k === "pipeline" ? "j_pipeline" : "j_lab")))));
  const desc = h("p", { class: "muted" }, t("j_pipeline_d")); root.append(desc, body); draw();
  root.addEventListener("keydown", (e) => { if (e.target.closest(".timeline") && ["ArrowDown", "ArrowUp", "ArrowRight", "ArrowLeft"].includes(e.key)) { const d = e.key === "ArrowDown" || e.key === (lang() === "ar" ? "ArrowLeft" : "ArrowRight") ? 1 : -1; sel = Math.max(0, Math.min(steps().length - 1, sel + d)); draw(); const b = root.querySelectorAll(".timeline button")[sel]; b && b.focus(); e.preventDefault(); } });
  return root;
}

/* ---------------- History ---------------- */
async function history() {
  const rows = await api("/api/analyses"), root = h("div", { class: "stack" });
  root.append(h("div", { class: "row" }, h("h1", { style: "font-size:2rem;margin:0" }, t("h_title")), h("span", { class: "sp" }), rows.length ? h("button", { class: "btn ghost sm", onclick: async () => { if (confirm(t("h_confirm_all"))) { for (const r of rows) await api("/api/analyses/" + r.analysis_id, { method: "DELETE" }); last.clear(); App.render(); } } }, t("h_delete_all")) : null));
  if (!rows.length) { root.append(h("div", { class: "empty card" }, h("p", {}, t("h_empty")), h("a", { class: "btn", href: "#/analysis" }, t("nav_analysis")))); return root; }
  const lbl = (v) => (v ? v : "—");
  root.append(h("div", { class: "card scroll" }, h("table", { class: "tbl" }, h("thead", {}, h("tr", {}, [t("h_file"), t("h_date"), "EfficientNetB0", "SVM", t("h_seg"), ""].map((x) => h("th", {}, x)))),
    h("tbody", {}, rows.map((r) => h("tr", {}, h("td", { class: "ltr" }, r.filename, r.smoke ? [" ", badge("pill-warn", t("smoke"))] : null), h("td", { class: "ltr" }, r.created_at.replace("T", " ")), h("td", {}, lbl(r.efficientnet)), h("td", {}, lbl(r.svm)), h("td", {}, r.segmented ? t("yes") : t("no")),
      h("td", { class: "row" }, h("button", { class: "btn sm", onclick: () => { last.set(r.analysis_id); location.hash = "#/results/" + r.analysis_id; } }, t("open")),
        h("button", { class: "btn sm ghost", onclick: async () => { if (confirm(t("confirm_delete"))) { await api("/api/analyses/" + r.analysis_id, { method: "DELETE" }); if (last.get() === r.analysis_id) last.clear(); App.render(); } } }, t("delete")))))))));
  return root;
}

/* ---------------- Assistant ---------------- */
function assistant(_, q) {
  const KEY = "derma.chat", load = () => { try { return JSON.parse(sessionStorage.getItem(KEY) || "[]"); } catch (e) { return []; } };
  let msgs = load; msgs = load(); const save = () => sessionStorage.setItem(KEY, JSON.stringify(msgs.slice(-40)));
  const log = h("div", { class: "chat-log", "aria-live": "polite" }), ta = h("textarea", { rows: 1, placeholder: t("a_placeholder"), "aria-label": t("a_placeholder"), dir: "auto" });
  const send = h("button", { class: "btn" }, t("a_send")), ctx = h("input", { type: "checkbox", id: "ctx" }); ctx.checked = !!(q && q.ctx) && !!last.get();
  const info = h("div", {});
  const cites = (cs) => cs && cs.length ? h("details", { class: "cites" }, h("summary", { class: "muted", style: "cursor:pointer;font-size:.82rem;font-weight:600" }, `${t("a_sources")} (${cs.length})`),
    h("div", { class: "stack", style: "margin-top:8px" }, cs.map((c) => h("div", { class: "cite" },
      h("div", { style: "font-weight:600;font-size:.82rem" }, h("bdi", {}, `[${c.id}]`), " ", h("bdi", { dir: "ltr" }, c.publisher ? `${c.publisher} – ${c.title}` : c.title)),
      c.url ? h("a", { href: c.url, target: "_blank", rel: "noopener noreferrer", class: "ltr", style: "font-size:.78rem" }, c.url) : null)))) : null;
  const bubble = (m) => {
    if (m.role === "user") return h("div", { class: "msg u", dir: "auto" }, m.content);
    const kids = [];
    if (m.mode === "no_index" || m.mode === "embedding_unavailable" || m.mode === "index_error" || m.mode === "retrieval_error") {
      kids.push(h("div", { class: "notice" }, t("a_no_index")));
    } else if (m.mode === "insufficient") {
      kids.push(h("div", { class: "notice" }, t("a_insufficient")));
    } else if (m.mode === "error") {
      kids.push(h("div", { class: "notice bad" }, m.content || t("a_err")));
    } else {
      kids.push(h("div", { dir: "auto", style: "line-height:1.72" }, m.content));
    }
    kids.push(cites(m.citations));
    return h("div", { class: "msg a" }, kids);
  };
  const paint = () => { log.replaceChildren(...(msgs.length ? msgs.map(bubble) : [h("div", { class: "empty" }, t("a_empty"), h("div", { class: "chips", style: "justify-content:center;margin-top:14px" }, [1, 2, 3, 4].map((i) => h("button", { class: "chip", onclick: () => ask(t("a_q" + i)) }, t("a_q" + i)))))])); log.scrollTop = log.scrollHeight; };
  async function ask(text) {
    text = (text || ta.value).trim(); if (!text) return;
    ta.value = ""; send.disabled = true;
    const history = msgs.filter((m) => m.role === "user" || (m.role === "assistant" && (m.mode === "llm" || m.mode === "grounded") && m.content)).map((m) => ({ role: m.role, content: m.content }));
    msgs.push({ role: "user", content: text }); paint(); log.append(h("div", { class: "msg a" }, spinner(t("a_thinking")))); log.scrollTop = log.scrollHeight;
    try {
      const r = await api("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: text, history, lang: lang(), analysis_id: ctx.checked ? last.get() : null }) });
      msgs.push({ role: "assistant", content: r.answer, mode: r.mode, citations: r.citations, uncited: r.uncited, llm_error: r.llm_error });
    } catch (e) { msgs.push({ role: "assistant", mode: "error", content: e.message || t("a_err") }); }
    save(); paint(); send.disabled = false; ta.focus();
  }
  send.onclick = () => ask(); ta.onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); ask(); } };
  api("/api/status").then((s) => { fill(info, !s.rag.index_built ? h("div", { class: "notice" }, t("a_no_index")) : null); }).catch(() => {});
  paint();
  return h("div", { class: "stack" }, h("div", {}, h("h1", { style: "font-size:2rem" }, t("a_title")), h("p", { class: "muted" }, t("a_intro"))), info,
    h("div", { class: "card chat" }, log, h("div", { class: "chat-in" }, ta, send)),
    h("div", { class: "row" }, h("label", { class: "row" }, ctx, t("a_use_ctx")), h("span", { class: "sp" }), h("button", { class: "btn ghost sm", onclick: () => { msgs = []; save(); paint(); } }, t("a_clear"))));
}

/* ---------------- Performance ---------------- */
function stateBadge(m) { return m.state === "not_evaluated" ? badge("pill-bad", t("p_not_eval")) : m.state === "smoke_test" ? badge("pill-warn", t("smoke")) : m.state === "validation_only" ? badge("pill-warn", t("p_val_only")) : badge("pill-good", t("p_evaluated")); }
function clsCard(title, m) {
  const c = h("section", { class: "card stack" }, h("div", { class: "row" }, h("h2", { style: "margin:0" }, title), h("span", { class: "sp" }), stateBadge(m)));
  if (m.state === "not_evaluated") {
    c.append(h("table", { class: "tbl" }, h("thead", {}, h("tr", {}, h("th", {}, t("p_met")), h("th", {}, t("p_val")), h("th", {}, t("p_test")))), h("tbody", {}, ["accuracy", "precision_macro", "recall_macro", "macro_f1", "balanced_accuracy"].map((k) => h("tr", {}, h("td", {}, t(k)), h("td", {}, "—"), h("td", {}, "—"))))));
    return c;
  }
  if (m.state === "smoke_test") c.append(h("div", { class: "notice bad" }, t("p_smoke_warn")));
  const keys = ["accuracy", "precision_macro", "recall_macro", "f1_weighted", "macro_f1", "balanced_accuracy"], V = m.val, T = m.test;
  c.append(h("div", { class: "muted" }, `${t("p_trained_on")}: ${nf(m.n_train, 0)} · ${t("p_val")}: ${nf(m.n_val, 0)}${T ? " · " + t("p_test") + ": " + nf(T.n, 0) : ""}`),
    h("table", { class: "tbl" }, h("thead", {}, h("tr", {}, h("th", {}, t("p_met")), h("th", {}, t("p_val")), T ? h("th", {}, t("p_test")) : null)), h("tbody", {}, keys.map((k) => h("tr", {}, h("td", {}, t(k)), h("td", {}, nf(V[k], 4)), T ? h("td", {}, nf(T[k], 4)) : null)))));
  const S = T || V;
  c.append(h("div", {}, h("h3", {}, `${t("per_class_recall")} (${T ? t("p_test") : t("p_val")})`), Charts.hbars(CLASSES.map((k) => ({ label: k, title: className_(k), value: S.per_class_recall[k] ?? 0 })), { max: 1, fmt: (v) => nf(v, 2) })),
    h("div", {}, h("h3", {}, t("confusion")), Charts.confusion(S.confusion_matrix, S.classes)));
  return c;
}
function segCard(m) {
  const c = h("section", { class: "card stack" }, h("div", { class: "row" }, h("h2", { style: "margin:0" }, "U-Net"), h("span", { class: "sp" }), stateBadge(m)));
  const keys = ["dice", "iou", "pixel_precision", "pixel_recall"];
  if (m.state === "not_evaluated") { c.append(h("table", { class: "tbl" }, h("thead", {}, h("tr", {}, h("th", {}, t("p_met")), h("th", {}, t("p_val")), h("th", {}, t("p_test")))), h("tbody", {}, keys.map((k) => h("tr", {}, h("td", {}, t(k)), h("td", {}, "—"), h("td", {}, "—")))))); return c; }
  if (m.state === "smoke_test") c.append(h("div", { class: "notice bad" }, t("p_smoke_warn")));
  const S = m.test || m.val, row = (name, x) => h("tr", {}, h("td", {}, name), keys.map((k) => h("td", {}, nf(x[k], 4))), h("td", {}, nf(x.n, 0)));
  const head = () => h("thead", {}, h("tr", {}, h("th", {}, ""), keys.map((k) => h("th", {}, t(k))), h("th", {}, t("n_images"))));   // a fresh node per table (a DOM node can live in one place only)
  c.append(h("div", { class: "muted" }, `${t("p_trained_on")}: ${nf(m.n_train, 0)} · ${m.test ? t("p_test") : t("p_val")}: ${nf(S.vs_consensus.n, 0)} ${t("n_images")}`),
    h("h3", {}, t("vs_consensus")), h("div", { class: "scroll" }, h("table", { class: "tbl" }, head(), h("tbody", {}, row(m.test ? t("p_test") : t("p_val"), S.vs_consensus)))),
    h("h3", {}, t("vs_annotator")), h("div", { class: "scroll" }, h("table", { class: "tbl" }, head(), h("tbody", {}, Object.entries(S.vs_each_annotator).map(([k, v]) => row(k, v))))));
  return c;
}
function datasetPanel(D) {
  const root = h("section", { class: "card stack" }, h("h2", {}, t("d_title")), h("p", { class: "muted" }, t("d_intro")));
  if (!D.db_built) root.append(h("div", { class: "notice bad" }, rich(t("d_not_built"))));
  const num = (v) => nf(v ?? 0, 0);
  for (const [name, d] of Object.entries(D.datasets)) {
    const box = h("div", { class: "stack", style: "border-top:1px solid var(--line);padding-top:14px" }, h("div", { class: "row" }, h("h3", { style: "margin:0" }, name === "imapp" ? "IMA++" : "HAM10000"), d.task ? badge("", t(d.task === "segmentation" ? "d_task_seg" : "d_task_cls")) : null));
    if (!d.images_in_metadata) { box.append(h("div", { class: "notice bad" }, name === "ham10000" ? t("d_ham_missing") : t("d_not_built"))); root.append(box); continue; }
    const none = !d.images_on_disk;
    box.append(h("div", { class: "grid g3" }, h("div", {}, h("small", { class: "muted" }, t("d_images")), h("div", {}, `${t("d_meta")}: `, h("b", {}, num(d.images_in_metadata))), h("div", {}, `${t("d_disk")}: `, h("b", { style: none ? "color:var(--bad)" : "" }, num(d.images_on_disk)))),
      d.masks_in_metadata ? h("div", {}, h("small", { class: "muted" }, t("d_masks")), h("div", {}, `${t("d_meta")}: `, h("b", {}, num(d.masks_in_metadata))), h("div", {}, `${t("d_disk")}: `, h("b", { style: !d.masks_on_disk ? "color:var(--bad)" : "" }, num(d.masks_on_disk)))) : null,
      h("div", {}, h("small", { class: "muted" }, t("d_splits")), h("div", { class: "ltr" }, [d.splits.train, d.splits.val, d.splits.test].map((x) => num(x)).join(" / "))),
      h("div", {}, h("small", { class: "muted" }, t("d_lic")), h("div", { class: "ltr" }, Object.entries(d.licences || {}).map(([k, v]) => `${k}: ${num(v)}`).join(" · ")))));
    if (none) box.append(h("div", { class: "notice" }, t("d_only_meta")));
    if (d.leakage_free === true) box.append(h("div", { class: "notice" }, t("d_leak_ok")));
    if (d.labels && Object.keys(d.labels).length) box.append(Charts.hbars(Object.entries(d.labels).map(([k, v]) => ({ label: k, title: className_(k), value: v }))));
    root.append(box);
  }
  if (D.preparation) root.append(h("div", { class: "stack", style: "border-top:1px solid var(--line);padding-top:14px" }, h("h3", {}, t("d_prep")), h("div", { class: "row" }, Object.entries(D.preparation.steps).map(([k, v]) => badge(v.state === "ok" ? "pill-good" : v.state === "failed" ? "pill-bad" : "", `${k}: ${t("d_state_" + v.state)}`)))));
  if (D.source_access) {
    const rows = Object.entries(D.source_access.results).map(([k, v]) => h("tr", {}, h("td", { class: "ltr" }, k), h("td", {}, v.reachable && v.http < 400 ? badge("pill-good", t("d_reach")) : badge("pill-bad", t("d_blocked")))));
    root.append(h("div", { class: "stack", style: "border-top:1px solid var(--line);padding-top:14px" }, h("h3", {}, t("d_access")), h("div", { class: "scroll" }, h("table", { class: "tbl" }, h("tbody", {}, rows)))));
  }
  if (D.provenance.length) root.append(h("details", {}, h("summary", {}, `${t("d_prov")} (${D.provenance.length})`), h("div", { class: "scroll" }, h("table", { class: "tbl" }, h("tbody", {}, D.provenance.map((p) => h("tr", {}, h("td", { class: "ltr" }, p.file), h("td", { class: "ltr muted" }, p.sha256.slice(0, 16) + "…"))))))));
  return root;
}
async function performance() {
  const [r, DS] = await Promise.all([api("/api/metrics"), api("/api/datasets")]), root = h("div", { class: "stack" }), M = r.models, D = r.dataset;
  root.append(h("div", {}, h("h1", { style: "font-size:2rem" }, t("p_title")), h("p", { class: "muted" }, t("p_intro"))),
    h("h2", {}, t("p_cls")), h("div", { class: "grid g2" }, clsCard("EfficientNetB0", M.efficientnet), clsCard("SVM", M.svm)), h("h2", {}, t("p_seg")), segCard(M.unet));
  root.append(datasetPanel(DS));
  const ds = h("section", { class: "card stack" }, h("h2", {}, t("p_dataset")));
  if (D.dataset_statistics) {
    ds.append(h("h3", {}, t("p_class_dist")), Charts.hbars(CLASSES.map((k) => ({ label: k, title: className_(k), value: D.dataset_statistics.class_counts[k] || 0 }))));
    if (D.leakage_check) ds.append(h("div", { class: "notice" + (D.leakage_check.leakage_free ? "" : " bad") }, D.leakage_check.leakage_free ? t("p_leak_ok") : t("p_leak_bad")));
  } else ds.append(h("p", { class: "muted" }, rich(t("p_no_dataset"))));
  root.append(ds, h("section", { class: "card stack" }, h("h3", {}, t("p_howto")), h("pre", { class: "ltr", style: "overflow:auto;background:var(--surface2);padding:12px;border-radius:12px" },
    "python scripts/download_data.py ham10000\npython scripts/download_data.py imapp\npython scripts/audit_datasets.py ham10000\npython scripts/train_svm.py --evaluate-test\npython scripts/train_efficientnet.py --evaluate-test\npython scripts/train_unet.py --evaluate-test")));
  return root;
}

/* ---------------- About / Settings ---------------- */
function about() {
  const ul = (...k) => h("ul", { class: "clean" }, k.map((x) => h("li", {}, t(x))));
  const TECH = ["Python", "OpenCV", "NumPy", "Pandas", "scikit-learn", "PyTorch", "torchvision", "FastAPI", "FAISS", "Sentence-Transformers", "PyMuPDF", "BeautifulSoup", "HTML / CSS / JavaScript"];
  return h("div", { class: "stack" }, h("h1", { style: "font-size:2rem" }, t("ab_title")), h("p", {}, t("ab_intro")),
    h("div", { class: "grid g2" }, h("section", { class: "card" }, h("h2", {}, t("ab_scope")), ul("ab_scope1", "ab_scope2", "ab_scope3", "ab_scope4")),
      h("section", { class: "card" }, h("h2", {}, t("ab_data")), ul("ab_data1", "ab_data2", "ab_data3"), h("small", { class: "muted" }, t("ab_license"))),
      h("section", { class: "card" }, h("h2", {}, t("ab_models")), ul("ab_models1", "ab_models2", "ab_models3")),
      h("section", { class: "card" }, h("h2", {}, t("ab_rag")), ul("ab_rag1")),
      h("section", { class: "card", style: "grid-column:1/-1" }, h("h2", {}, t("ab_tech")), h("ul", { class: "techs", role: "list" }, TECH.map((x) => h("li", { class: "tech", dir: "ltr" }, x))))),
    h("section", { class: "notice" }, h("b", { class: "ltr" }, t("ab_s5")), " ", rich(t("ab_s5_text"))));
}
function settings() {
  const seg = (items, cur, on) => h("div", { class: "opts" }, items.map(([v, l]) => h("button", { "aria-pressed": cur === v, onclick: () => on(v) }, l)));
  return h("div", { class: "stack" }, h("h1", { style: "font-size:2rem" }, t("s_title")),
    h("section", { class: "card" }, h("div", { class: "field" }, h("label", {}, t("s_language")), seg(Object.entries(LANGS).map(([k, v]) => [k, v.label]), lang(), (v) => App.setLang(v))),
      h("div", { class: "field" }, h("label", {}, t("s_theme")), seg([["light", t("theme_light")], ["dark", t("theme_dark")], ["system", t("theme_system")]], localStorage.getItem("derma.theme") || "system", (v) => App.setTheme(v))),
      h("div", { class: "field" }, h("label", {}, t("s_chat")), h("div", {}, h("button", { class: "btn ghost", onclick: (e) => { sessionStorage.removeItem("derma.chat"); e.target.textContent = t("s_deleted"); } }, t("s_chat_clear")))),
      h("div", { class: "field" }, h("label", {}, t("s_data")), h("div", {}, h("a", { class: "btn ghost", href: "#/history" }, t("nav_history")))), h("small", { class: "muted" }, t("s_prefs"))));
}
window.PAGES = { home, analysis, results, journey, history, assistant, performance, about, settings };
})();
