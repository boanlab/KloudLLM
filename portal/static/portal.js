(() => {
  const prefix = document.body.dataset.prefix || "/portal";
  const LABEL = { ok: "정상", busy: "바쁨", saturated: "포화", down: "중지", unknown: "정보 없음" };
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const gib = (b) => (b / 2 ** 30).toFixed(b >= 100 * 2 ** 30 ? 0 : 1);

  // Copy buttons
  document.addEventListener("click", async (e) => {
    const btn = e.target.closest("button.copy, .copyable");
    if (!btn) return;
    const text = btn.dataset.copy || (btn.classList.contains("copyable") ? btn.textContent : $("pre", btn.parentElement)?.innerText) || "";
    try { await navigator.clipboard.writeText(text); } catch { return; }
    if (btn.tagName === "BUTTON") {
      const old = btn.textContent; btn.textContent = "복사됨"; btn.classList.add("done");
      setTimeout(() => { btn.textContent = old; btn.classList.remove("done"); }, 1200);
    }
  });

  // Tabs
  $$(".tabs").forEach((tabs) => {
    tabs.addEventListener("click", (e) => {
      const b = e.target.closest("[data-tab]");
      if (!b) return;
      $$("[data-tab]", tabs).forEach((x) => x.classList.toggle("on", x === b));
      $$("[data-pane]", tabs).forEach((p) => p.classList.toggle("on", p.dataset.pane === b.dataset.tab));
    });
  });

  // Model list filters
  const table = $("#models");
  if (table && $("#filters")) {
    const rows = $$("tbody tr", table);
    const state = { where: "" };
    const apply = () => {
      const q = $("#q").value.trim().toLowerCase();
      const kind = $("#kind").value, prov = $("#provider").value;
      const tools = $("#tools").checked, free = $("#free").checked;
      let n = 0;
      rows.forEach((r) => {
        const d = r.dataset;
        const show = (!q || d.name.toLowerCase().includes(q))
          && (!state.where || (state.where === "local") === (d.local === "1"))
          && (!kind || d.kind === kind) && (!prov || d.provider === prov)
          && (!tools || d.tools === "1") && (!free || d.free === "1");
        r.hidden = !show; if (show) n++;
      });
      $("#count").textContent = `${n}개 모델`;
      const p = new URLSearchParams();
      if (q) p.set("q", q); if (state.where) p.set("where", state.where); if (kind) p.set("kind", kind);
      if (prov) p.set("provider", prov); if (tools) p.set("tools", "1"); if (free) p.set("free", "1");
      history.replaceState(null, "", p.toString() ? `?${p}` : location.pathname);
    };
    const params = new URLSearchParams(location.search);
    $("#q").value = params.get("q") || "";
    $("#kind").value = params.get("kind") || ""; $("#provider").value = params.get("provider") || "";
    $("#tools").checked = params.get("tools") === "1"; $("#free").checked = params.get("free") === "1";
    state.where = params.get("where") || "";
    $$(".seg button").forEach((b) => b.classList.toggle("on", b.dataset.v === state.where));
    $(".seg").addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      state.where = b.dataset.v; $$(".seg button").forEach((x) => x.classList.toggle("on", x === b)); apply();
    });
    ["#q", "#kind", "#provider", "#tools", "#free"].forEach((s) => $(s).addEventListener("input", apply));
    apply();
  }

  // Live status
  const paintBadge = (el, s) => {
    el.className = `st ${s ? s.state : "unknown"}`;
    let text = s ? LABEL[s.state] : "정보 없음";
    if (s && s.partial) text += ` (${s.up}/${s.servers})`;
    $("span", el).textContent = text;
    if (s) el.title = `처리 중 ${s.running}${s.capacity ? "/" + s.capacity : ""}, 대기 ${s.waiting}`;
  };
  const paintStatusPage = (data) => {
    const body = $("#status-models tbody");
    if (body) {
      const names = Object.keys(data.models).sort();
      body.innerHTML = names.length ? names.map((n) => {
        const s = data.models[n];
        const kv = s.kv == null ? "–" : `${Math.round(s.kv * 100)}%`;
        return `<tr><td><a class="mname" href="${prefix}/models/${esc(n)}">${esc(n)}</a></td>
          <td><span class="st ${s.state}"><i class="dot"></i><span>${LABEL[s.state]}${s.partial ? ` (${s.up}/${s.servers})` : ""}</span></span></td>
          <td class="num">${s.running}${s.capacity ? ` / ${s.capacity}` : ""}</td><td class="num">${s.waiting}</td>
          <td class="num">${kv}</td><td>${esc(s.nodes.join(", ")) || `<span class="sub">${s.state === "unknown" ? "–" : `${s.up}/${s.servers}`}</span>`}</td></tr>`;
      }).join("") : `<tr><td colspan="6" class="empty">로컬 모델이 없다.</td></tr>`;
    }
    const nodes = $("#nodes");
    if (nodes) {
      nodes.innerHTML = data.nodes.length ? data.nodes.map((n) => {
        const kinds = [...new Set(n.gpus.map((g) => g.name).filter(Boolean))];
        const bar = (v, hot) => `<div class="bar ${hot ? "hot" : ""}"><i style="width:${Math.max(0, Math.min(100, v))}%"></i></div>`;
        const gpus = n.gpus.length ? `<table class="gpus"><thead><tr><th>GPU</th><th>사용률</th><th>메모리 (GiB)</th><th class="num">온도</th><th class="num">전력</th></tr></thead><tbody>${n.gpus.map((g) => {
          const mem = g.mem_total ? g.mem_used / g.mem_total : null;
          return `<tr><td>${esc(g.gpu)}</td>
            <td><span class="pct">${Math.round(g.util ?? 0)}%</span>${bar(g.util ?? 0, false)}</td>
            <td>${mem != null ? `<span class="pct wide">${gib(g.mem_used)} / ${gib(g.mem_total)}</span>${bar(mem * 100, mem > 0.95)}` : "–"}</td>
            <td class="num">${g.temp != null ? Math.round(g.temp) + "°C" : "–"}</td>
            <td class="num">${g.power != null ? Math.round(g.power) + " W" : "–"}</td></tr>`;
        }).join("")}</tbody></table>` : "";
        const ram = n.mem_total ? `<div class="sub">시스템 메모리 ${gib(n.mem_total - (n.mem_available ?? 0))} / ${gib(n.mem_total)} GiB</div>` : "";
        // no exporter answer: down only when no model answers there either
        const dot = n.up ? "ok" : n.models.length ? "unknown" : "down";
        return `<div class="node"><h3><span class="st ${dot}"><i class="dot"></i></span>${esc(n.node)}<span class="sub">${esc(kinds.join(", "))}${n.gpus.length ? ` × ${n.gpus.length}` : ""}</span></h3>
          ${n.up ? gpus || `<p class="sub">GPU 정보 없음</p>` : `<p class="sub">gpu-exporter 응답 없음${n.models.length ? " (모델은 응답 중)" : ""}</p>`}${ram}
          ${n.models.length ? `<div class="sub">모델: ${n.models.map(esc).join(", ")}</div>` : ""}</div>`;
      }).join("") : `<p class="empty">GPU 노드 정보가 없다.</p>`;
    }
    const upd = $("#updated");
    if (upd) upd.textContent = `마지막 갱신 ${new Date(data.at * 1000).toLocaleTimeString("ko-KR")}`;
    const err = $("#status-error");
    if (err) { err.hidden = !data.error; err.textContent = data.error || ""; }
  };
  const refresh = async () => {
    let data;
    try {
      const r = await fetch(`${prefix}/api/status`, { cache: "no-store" });
      if (!r.ok) throw new Error(r.status);
      data = await r.json();
    } catch {
      const h = $("#health"); h.className = "health down"; $("span", h).textContent = "포털 상태 확인 실패";
      return;
    }
    const h = $("#health");
    h.className = `health ${data.litellm ? "ok" : "down"}`;
    $("span", h).textContent = data.litellm ? "API 정상" : "API 응답 없음";
    $$(".st[data-model]").forEach((el) => paintBadge(el, data.models[el.dataset.model]));
    $$("[data-nodes]").forEach((el) => {
      const s = data.models[el.dataset.nodes]; el.textContent = s && s.nodes.length ? `(${s.nodes.join(", ")})` : "";
    });
    paintStatusPage(data);
  };
  refresh();
  setInterval(() => { if (!document.hidden) refresh(); }, 10000);
})();
