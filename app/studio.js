"use strict";
const $ = (id) => document.getElementById(id);
const canvas = $("canvas"),
  ctx = canvas.getContext("2d");
const requestedSession = new URL(location.href).searchParams.get("session");
let sid = /^[a-f0-9]{32}$/.test(requestedSession || "") ? requestedSession : localStorage.getItem("ve.session"),
  state = {},
  current = 0,
  points = [],
  brush = [],
  gestures = [];
let bitmap = null,
  token = 0,
  drawing = false,
  lastPoint = null,
  pending = false,
  uploading = false;
let refreshTimer, refreshVersion = 0, uploadURL = "", previewSource = "", previewError = false;
let lastGpuCheck = 0;
let viewKey = "",
  lastOutput = "",
  loadedOriginal = "",
  lastError = "";
const base = () => "/api/sessions/" + sid;
const tool = () => document.querySelector('input[name="tool"]:checked').value;
const chosenFilter = () => $("preprocessing").value;
const filterChanged = () => chosenFilter() !== (state.preprocessing || "none");
function say(message) {
  $("error").textContent = message || "";
  $("error").hidden = !message;
}
async function api(path, method = "GET", data) {
  const payload = { method };
  if (data instanceof FormData) payload.body = data;
  else if (data !== undefined) {
    payload.body = JSON.stringify(data);
    payload.headers = { "Content-Type": "application/json" };
  }
  const r = await fetch(path, payload);
  if (!r.ok) {
    let msg;
    try {
      msg = (await r.json()).detail;
    } catch {
      msg = r.statusText;
    }
    const err = new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
    err.status = r.status;
    throw err;
  }
  return r.json();
}
function clearDraft(restore = true) {
  const a = state.anchors?.[String(current)];
  $("contour").value = (restore && a?.contour) || "auto";
  points = restore && a ? a.points.map((p) => p.slice()) : [];
  brush = [];
  gestures = [];
  drawing = false;
  $("append").checked = false;
  $("absent").checked = false;
}
function paint() {
  if (!bitmap) return;
  ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  points.forEach(([x, y, s]) => {
    ctx.beginPath();
    ctx.arc(x, y, Math.max(3, canvas.width / 120), 0, 2 * Math.PI);
    ctx.fillStyle = s ? "#91f369" : "#ff785e";
    ctx.fill();
    ctx.lineWidth = 1.3;
    ctx.strokeStyle = "#14251a";
    ctx.stroke();
  });
  ctx.save();
  ctx.globalAlpha = 0.65;
  brush.forEach(([x, y, s, r]) => {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, 2 * Math.PI);
    ctx.fillStyle = s ? "#71df79" : "#ff6350";
    ctx.fill();
  });
  ctx.restore();
}
async function showFrame() {
  if (!state.meta) return;
  const version = ++token;
  const img = new Image();
  img.src =
    base() +
    "/frame/" +
    current +
    "?final=" +
    $("finalMask").checked +
    "&overlay=" + !filterChanged() +
    "&preprocessing=" + ($("showFiltered").checked ? chosenFilter() : "none") +
    "&v=" +
    encodeURIComponent(viewKey);
  try {
    await img.decode();
  } catch {
    if (version === token) say("Impossible de décoder cette image.");
    return;
  }
  if (version !== token) return;
  bitmap = img;
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  fitCanvas();
  canvas.hidden = false;
  $("empty").hidden = true;
  paint();
}
function pick(i) {
  if (!state.meta || pending || state.busy) return;
  current = Math.max(0, Math.min(state.meta.count - 1, i));
  $("frame").value = current;
  $("position").textContent = current + 1 + " / " + state.meta.count;
  clearDraft();
  showFrame();
}
function jumps(id, label, items) {
  const box = $(id);
  box.replaceChildren(document.createTextNode(label + " · "));
  if (!items.length) {
    box.append("—");
    return;
  }
  for (const i of items.slice(0, 12)) {
    const b = document.createElement("button");
    b.textContent = i + 1;
    b.onclick = () => pick(i);
    box.append(b);
  }
  if (items.length > 12) box.append(" +" + (items.length - 12));
}
function clearUploadURL() {
  if (uploadURL) URL.revokeObjectURL(uploadURL);
  uploadURL = "";
}
function importView() {
  const ready = !uploading && !!state.meta;
  const source = ready ? "" : uploadURL || (state.source_available ? base() + "/video/original" : "");
  const notice = $("importStatus"), player = $("ingest"), poster = $("importPoster");
  if (source !== previewSource) {
    previewSource = source;
    previewError = false;
    player.pause();
    if (source) player.src = source;
    else player.removeAttribute("src");
    player.load();
  }
  if (ready) clearUploadURL();
  player.hidden = !source || previewError;
  const canShowPoster = !!source && previewError && !uploading && state.poster_available;
  poster.hidden = !canShowPoster;
  if (canShowPoster && poster.getAttribute("src") !== base() + "/poster") poster.src = base() + "/poster";
  if (!canShowPoster) poster.removeAttribute("src");
  if (!ready) {
    canvas.hidden = true;
    $("empty").hidden = !!source;
    $("position").textContent = "0 / 0";
    $("scene").textContent = source ? "Vidéo importée" : "Aucune vidéo";
  }
  notice.hidden = ready || !source;
  const retry = !uploading && !ready && state.source_available && !state.busy;
  $("retryImport").hidden = !retry;
  $("retryImport").disabled = pending;
  const progress = state.progress;
  const phase = progress?.label || "Préparation des images";
  const count = progress?.done ? " · " + progress.done + (progress.total ? " / " + progress.total : "") + " images" : "";
  $("importText").textContent = uploading ? "Transfert du fichier…" :
    retry ? "L’original est disponible. La préparation est arrêtée." :
    (previewError ? "Lecture directe indisponible. " : "") + phase + count;
}
$("ingest").onerror = () => {
  if (previewSource && $("ingest").error) {
    previewError = true;
    importView();
  }
};
function rememberSession(id) {
  const url = new URL(location.href);
  if (id) {
    localStorage.setItem("ve.session", id);
    url.searchParams.set("session", id);
  } else {
    if (localStorage.getItem("ve.session") === sid) localStorage.removeItem("ve.session");
    url.searchParams.delete("session");
  }
  history.replaceState(null, "", url);
}
function drawState() {
  importView();
  const m = uploading ? null : state.meta,
    busy = pending || !!state.busy;
  $("file").disabled = busy;
  $("demo").disabled = busy;
  for (const id of ["seg", "prev", "next", "frame", "undo", "clear"])
    $(id).disabled = busy || !m;
  $("preprocessing").disabled = busy || !m;
  $("showFiltered").disabled = busy || !m;
  $("sync").disabled = !state.render;
  $("finalMask").disabled = !state.render && !state.preview;
  $("cancel").hidden = !state.busy;
  const p = state.progress;
  $("task").textContent = state.busy
    ? p?.label || "Initialisation"
    : state.render
      ? "Export vérifié"
      : state.accepted
        ? "Suivi validé"
        : state.track
          ? "Suivi prêt à vérifier"
          : m
            ? "Prêt pour l’édition"
            : "En attente d’une vidéo";
  if (state.busy && p?.total) {
    $("progress").max = p.total;
    $("progress").value = p.done;
    $("counts").textContent = p.done + " / " + p.total;
  } else if (state.busy) {
    $("progress").removeAttribute("value");
    $("counts").textContent = "";
  } else {
    $("progress").max = 1;
    $("progress").value = state.render ? 1 : 0;
    $("counts").textContent = "";
  }
  if (m) {
    $("scene").textContent =
      m.width +
      " × " +
      m.height +
      " · " +
      m.fps.toFixed(2) +
      " i/s · " +
      m.seconds.toFixed(2) +
      " s";
    $("frame").max = m.count - 1;
    $("referenceFrame").max = m.count;
    $("position").textContent = current + 1 + " / " + m.count;
    if (loadedOriginal !== sid) {
      loadedOriginal = sid;
      $("original").src = base() + "/video/original";
    }
  }
  if (!m && $("original").hasAttribute("src")) {
    $("original").removeAttribute("src");
    $("original").load();
    loadedOriginal = "";
  }
  const key = [
    sid,
    state.media,
    state.track,
    state.render,
    state.preview,
    state.preprocessing,
    JSON.stringify(state.anchors),
  ].join("|");
  if (!uploading && key !== viewKey) {
    viewKey = key;
    $("preprocessing").value = state.preprocessing || "none";
    clearDraft();
    showFrame();
    jumps(
      "anchors",
      "Images clés",
      Object.keys(state.anchors || {}).map(Number),
    );
    jumps("warnings", "À vérifier", state.flags || []);
  }
  const changed = filterChanged();
  $("track").disabled = busy || changed || !Object.keys(state.anchors || {}).length;
  $("accept").disabled = busy || changed || !state.track || state.accepted;
  $("preview").disabled = busy || changed || !state.track;
  $("render").disabled = busy || changed || !state.accepted;
  $("preprocessingHelp").textContent = changed
    ? "Aperçu du filtre. Recalcule le masque avec un clic positif pour appliquer ce réglage au suivi."
    : "Appliqué à la sélection et au suivi SAM. La reconstruction conserve les images de la source.";
  const output = state.render || "";
  if (output !== lastOutput || (!output && $("output").hasAttribute("src"))) {
    lastOutput = output;
    if (output) {
      $("output").src = base() + "/video/result?v=" + output;
      $("download").href = base() + "/video/download?v=" + output;
    } else {
      $("output").removeAttribute("src");
      $("output").load();
    }
  }
  $("download").hidden = !output;
  const stats = state.metrics?.render;
  $("metrics").textContent = stats
    ? [
        state.verified.frames + " images vérifiées",
        state.verified.audio_tracks + " piste(s) audio",
        "Calcul " + stats.reconstruction_s.toFixed(1) + " s",
        stats.fps_processing.toFixed(2) + " i/s",
        "Export " + stats.export_s.toFixed(1) + " s",
        "Import " + state.metrics.import.import_s.toFixed(1) + " s",
        "Pic RAM worker " + stats.peak_ram_mib.toFixed(0) + " Mio",
        stats.reserved_gib == null
          ? "Calcul CPU"
          : "Réservation GPU max. " + stats.reserved_gib.toFixed(2) + " Gio",
      ].join("  ·  ")
    : "Les mesures apparaîtront après le traitement.";
  if (state.last_error && state.last_error !== lastError) say(state.last_error);
  lastError = state.last_error;
}
async function refresh() {
  clearTimeout(refreshTimer);
  if (!sid || uploading) return;
  const version = ++refreshVersion;
  let retryNetwork = false;
  const requested = sid;
  try {
    const s = await api(base());
    if (sid === requested && version === refreshVersion) {
      state = s;
      drawState();
      if (s.busy && Date.now() - lastGpuCheck > 10000) gpu();
    }
  } catch (e) {
    if (sid !== requested || version !== refreshVersion) return;
    retryNetwork = !e.status || e.status >= 500;
    if (e.status === 404) {
      rememberSession(null);
      sid = null;
      state = {};
      drawState();
    }
    say(e.message);
  } finally {
    if (sid === requested && version === refreshVersion && !document.hidden && (state.busy || retryNetwork))
      refreshTimer = setTimeout(refresh, retryNetwork ? 4000 : 1500);
  }
}
async function upload(file) {
  if (!file || pending || state.busy) return;
  pending = uploading = true;
  clearTimeout(refreshTimer);
  ++refreshVersion;
  ++token;
  clearUploadURL();
  uploadURL = URL.createObjectURL(file);
  drawState();
  say("");
  $("task").textContent = "Transfert de la vidéo…";
  try {
    const fd = new FormData();
    fd.append("video", file);
    const res = await api("/api/sessions", "POST", fd);
    sid = res.id;
    rememberSession(sid);
    uploading = false;
    current = 0;
    $("referenceFrame").value = "";
    $("frame").value = 0;
    state = { source_available: true, busy: res.job };
    viewKey = "";
    bitmap = null;
    canvas.hidden = true;
    drawState();
    await refresh();
  } catch (e) {
    clearUploadURL();
    viewKey = "";
    say(e.message);
  } finally {
    pending = uploading = false;
    drawState();
    $("file").value = "";
  }
}
async function launch(which, data) {
  if (pending || state.busy || !sid) return;
  pending = true;
  say("");
  drawState();
  try {
    await api(base() + "/" + which, "POST", data);
    await refresh();
  } catch (e) {
    say(e.message);
  } finally {
    pending = false;
    drawState();
  }
}
function coord(e) {
  const r = canvas.getBoundingClientRect();
  return [
    Math.min(
      canvas.width - 1,
      Math.max(0, Math.floor(((e.clientX - r.left) * canvas.width) / r.width)),
    ),
    Math.min(
      canvas.height - 1,
      Math.max(0, Math.floor(((e.clientY - r.top) * canvas.height) / r.height)),
    ),
  ];
}
function stroke(xy) {
  if (brush.length >= 11900) return;
  const r = Math.max(1, Math.min(64, +$("radius").value || 6)),
    start = lastPoint || xy;
  const d = Math.hypot(xy[0] - start[0], xy[1] - start[1]),
    steps = Math.max(1, Math.ceil(d / Math.max(1, r / 2)));
  for (let j = 1; j <= steps; j++)
    brush.push([
      Math.round(start[0] + ((xy[0] - start[0]) * j) / steps),
      Math.round(start[1] + ((xy[1] - start[1]) * j) / steps),
      +(tool() === "paint"),
      r,
    ]);
  lastPoint = xy;
  paint();
}
canvas.onpointerdown = (e) => {
  if (!bitmap || state.busy || pending) return;
  gestures.push([points.length, brush.length]);
  const xy = coord(e);
  if (["pos", "neg"].includes(tool())) {
    points.push([...xy, +(tool() === "pos")]);
    paint();
  } else {
    drawing = true;
    lastPoint = null;
    canvas.setPointerCapture(e.pointerId);
    stroke(xy);
  }
};
canvas.onpointermove = (e) => {
  if (drawing) stroke(coord(e));
};
canvas.onpointerup = canvas.onpointercancel = () => {
  drawing = false;
  lastPoint = null;
};
$("undo").onclick = () => {
  const g = gestures.pop();
  if (g) {
    points.length = g[0];
    brush.length = g[1];
    paint();
  }
};
$("clear").onclick = () => {
  clearDraft(false);
  paint();
};
$("file").onchange = (e) => upload(e.target.files[0]);
$("demo").onclick = async () => {
  try {
    const r = await fetch("/demo.mp4");
    if (!r.ok) throw new Error("Exemple absent.");
    await upload(new File([await r.blob()], "demo.mp4", { type: "video/mp4" }));
  } catch (e) {
    say(e.message);
  }
};
$("prev").onclick = () => pick(current - 1);
$("next").onclick = () => pick(current + 1);
$("frame").oninput = (e) => pick(+e.target.value);
$("seg").onclick = () =>
  launch("segment", {
    frame: current,
    contour: $("contour").value,
    preprocessing: chosenFilter(),
    points,
    brush,
    append: $("append").checked,
    absent: $("absent").checked,
  });
$("preprocessing").onchange = () => {
  drawState();
  showFrame();
};
$("showFiltered").onchange = showFrame;
$("track").onclick = () => launch("track");
$("accept").onclick = () => launch("accept");
function settings() {
  return {
    engine: $("engine").value,
    reference_frame: $("engine").value === "reference" && $("referenceFrame").value
      ? Number($("referenceFrame").value) - 1 : null,
    mode: $("mode").value,
    method: $("method").value,
    fixed: +$("fixed").value,
    max_radius: +$("radiusMax").value,
    erosion: +$("erosion").value,
    native: $("size").value === "native",
    refine: $("refine").checked,
  };
}
$("engine").onchange = () => {
  const plate = $("engine").value === "reference";
  $("referenceWrap").hidden = !plate;
  $("profileWrap").hidden = plate;
};
$("render").onclick = () => {
  const options = settings();
  if (options.engine === "reference" &&
      (!Number.isInteger(options.reference_frame) || options.reference_frame < 0 || options.reference_frame >= state.meta.count)) {
    say("Indique le numéro d’une image où le sujet et son ombre ont entièrement quitté le plan.");
    $("referenceFrame").focus();
    return;
  }
  launch("render", options);
};
$("preview").onclick = () => {
  $("finalMask").checked = true;
  launch("preview", settings());
};

$("method").onchange = () => {
  $("fixedWrap").hidden = $("method").value !== "fixed";
  $("maxWrap").hidden = $("method").value !== "adaptive";
};
$("cancel").onclick = async () => {
  try {
    await api(base() + "/cancel", "POST");
    await refresh();
  } catch (e) {
    say(e.message);
  }
};
$("finalMask").onchange = showFrame;
$("sync").onclick = async () => {
  try {
    const a = $("original"),
      b = $("output");
    a.pause();
    b.pause();
    a.currentTime = b.currentTime = 0;
    await Promise.all([a.play(), b.play()]);
  } catch (e) {
    say(e.message);
  }
};
$("original").addEventListener("pause", () => {
  if (!$("output").paused) $("output").pause();
});
async function gpu() {
  lastGpuCheck = Date.now();
  try {
    const d = await api("/api/device");
    $("gpu").textContent =
      d.name +
      (d.used_mib === null
        ? ""
        : " · " + d.used_mib + " / " + d.total_mib + " Mio");
  } catch {}
}
drawState();
refresh();
gpu();
document.addEventListener("visibilitychange", () => {
  if (document.hidden) clearTimeout(refreshTimer);
  else {
    refresh();
    gpu();
  }
});
$("retryImport").onclick = () => launch("prepare");

$("original").onerror = () => {
  if (sid && state.meta && $("original").currentSrc.endsWith(base() + "/video/original")) {
    $("original").src = base() + "/video/preview";
  }
};

$("append").onchange = () => {
  if ($("append").checked) {
    points = [];
    gestures = [];
    paint();
  }
};

function fitCanvas() {
  if (!bitmap) return;
  const viewport = canvas.parentElement;
  const ratio = bitmap.naturalWidth / bitmap.naturalHeight;
  canvas.style.width =
    Math.min(viewport.clientWidth, viewport.clientHeight * ratio) + "px";
}
new ResizeObserver(fitCanvas).observe(canvas.parentElement);
