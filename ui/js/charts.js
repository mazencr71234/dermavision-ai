/* Dependency-free charts (CSS/DOM based so they follow theme, fonts and RTL). */
window.Charts = {
  hbars(items, { max, fmt = (v) => nf(v, 0), top = null } = {}) {
    const m = max ?? Math.max(1, ...items.map((i) => i.value));
    return h("div", { class: "hbars", role: "list" }, items.map((i) => h("div", { class: "hbar", role: "listitem" },
      h("span", { title: i.title || i.label }, i.label), h("div", { class: "bar" }, h("i", { style: `width:${Math.max(0, Math.min(100, (i.value / m) * 100))}%;${i.color ? "background:" + i.color : ""}` })), h("span", { class: "n" }, fmt(i.value)))));
  },
  confusion(cm, classes) {
    const n = classes.length, rowMax = cm.map((r) => Math.max(1, r.reduce((a, b) => a + b, 0)));
    const g = h("div", { class: "cm", style: `grid-template-columns:auto repeat(${n},1fr)` });
    g.append(h("div", { class: "h" }, ""));
    classes.forEach((c) => g.append(h("div", { class: "h" }, c)));
    cm.forEach((row, i) => {
      g.append(h("div", { class: "h" }, classes[i]));
      row.forEach((v, j) => {
        const a = v / rowMax[i];
        g.append(h("div", { style: `background:rgba(45,119,117,${(0.08 + a * 0.85).toFixed(2)});color:${a > 0.5 ? "#fff" : "inherit"};${i === j ? "outline:1px solid var(--gold)" : ""}`, title: `${classes[i]} → ${classes[j]}: ${v}` }, v));
      });
    });
    return h("div", { class: "scroll" }, g);
  },
};
