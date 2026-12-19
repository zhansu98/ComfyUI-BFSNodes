/**
 * BFS Shot Planner: split a long video into model-sized shots on a timeline, give each shot its own
 * reference image and prompt, and run the rest of the graph once per shot.
 *
 * All state lives in the hidden `plan` STRING widget (JSON) so a workflow saves, reloads and shares
 * exactly what you set up. The panel is a Vue app mounted into a DOM widget; the server does the video
 * work (probe, thumbnails, PySceneDetect cuts, split) through /bfs/shotloop/* routes.
 *
 * This file holds the state and the actions; the views (one per tab) live in ./shotloop/.
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { showGuide } from "./bfs_md_view.js";
import { wheelToCanvas } from "./bfs_wheel.js";
import { createApp, ref, reactive, computed, watch, nextTick, onMounted, onBeforeUnmount } from "./vendor/vue.esm-browser.prod.mjs";
import { h, rawH, t, uiLanguage, setUiLanguage, DEFAULTS, MASK_DEFAULTS, VLM_DEFAULTS, snapUp, snapDown, segKey, hasMask, pill,
         MAX_REFS, refList, shotRefNames, MARK_PALETTE, pictureColor, markRegions, AUTO_DEFAULTS } from "./shotloop/common.js";
import { styles } from "./shotloop/styles.js";
import { runJob } from "./shotloop/job.js";
import { queueNextOnce, inWorkflow, panelLife } from "./shotloop/requeue.js";
// history lengths H3's VAE encodes whole (17k+5); old plans saved 17/34/51, read as the next valid one up
const historyLen = n => (n = Number(n) || 22) <= 5 ? 5 : 5 + Math.ceil((n - 5) / 17) * 17;
import { timelineCard } from "./shotloop/view_timeline.js";
import { videoTab } from "./shotloop/view_video.js";
import { shotsTab } from "./shotloop/view_shots.js";
import { peopleTab } from "./shotloop/view_people.js";
import { promptsTab } from "./shotloop/view_prompts.js";
import { runTab } from "./shotloop/view_run.js";
import { busyBar, pointsModal, tourModal } from "./shotloop/view_modal.js";

// 🤖 Auto prompt: the pictures of `names` with "use my description" on and a description, as [[name, text], ...] in
// names order (bfs_shot_loop.kept_picture_details; only ASCII whitespace is trimmed, the same on both sides)
function keptPictureDetails(plan, names) {
  const out = new Map(), own = (o, n) => (o && Object.hasOwn(o, n) ? o[n] : undefined);
  for (const n of names) {
    const t = String(own(plan.picture_details, n) || "").replace(/^[ \t\n\r\f\v]+|[ \t\n\r\f\v]+$/g, "");
    if (!out.has(n) && own(plan.picture_cfg, n)?.keep && t) out.set(n, t);
  }
  return [...out];
}

// 🤖 Auto prompt: the shot's written prompt when "use my prompt" locks it, else "" (bfs_shot_loop.locked_prompt: a
// lock without text, only ASCII whitespace, is no lock)
function lockedPrompt(plan, key) {
  const got = plan.auto_prompts && Object.hasOwn(plan.auto_prompts, key) ? plan.auto_prompts[key] : null;
  if (!got || typeof got !== "object" || got.lock !== true || typeof got.text !== "string") return "";
  return got.text.replace(/^[ \t\n\r\f\v]+|[ \t\n\r\f\v]+$/g, "") ? got.text : "";
}

// 🤖 Auto prompt: what the VLM said it saw in the shot's source frames when it last wrote this prompt (the entry's
// "seen", from bfs_shot_loop.auto_prompt_shot), or null: {text, frames, width, height, times} for the large key frames
// and, when the motion look ran (1.125.0), the same five under `motion` for the small frames (plus error / left_out /
// unused when something went wrong with it). An empty text is a look
// that answered nothing; a number that is missing or not positive is 0.
function sourceLook(entry) {
  const s = entry && typeof entry === "object" ? entry.seen : null;
  if (!s || typeof s !== "object" || typeof s.text !== "string") return null;
  const n = v => (Number.isFinite(v) && v > 0 ? v : 0);
  const one = x => ({ text: x.text, frames: n(x.frames), width: n(x.width), height: n(x.height),
                      times: Array.isArray(x.times) ? x.times.filter(Number.isFinite) : [] });
  // only when they apply: the motion look failed (error), how many sentences were not given to the writer
  // (left_out), the writer got none of the motion notes (unused), the key frames were then looked at again in full and
  // how that ended (again: "used" | "empty" | "failed", with again_error)
  const more = x => ({ ...(typeof x.error === "string" && x.error ? { error: x.error } : {}),
                       ...(n(x.left_out) ? { left_out: n(x.left_out) } : {}), ...(x.unused === true ? { unused: true } : {}),
                       ...(["used", "empty", "failed"].includes(x.again) ? { again: x.again } : {}),
                       ...(typeof x.again_error === "string" && x.again_error ? { again_error: x.again_error } : {}) });
  const m = s.motion;
  return m && typeof m === "object" && typeof m.text === "string" ? { ...one(s), motion: { ...one(m), ...more(m) } } : one(s);
}

// what to say, outside the collapsed block, about a shot whose motion look gave the writer nothing ("" otherwise):
// `look` is sourceLook's answer, and its frames are the key frames the prompt was written from
function motionSaid(look) {
  const m = look && look.motion;
  if (!m || m.unused !== true) return "";
  const n = look.frames, tail = " 🤖 Write again to try it again; the reason is under 'What the VLM saw'.";
  if (m.again === "used") return `⚠ The motion look gave nothing usable for this shot, so its prompt was written from a second look at ${n} key frames, as with Motion frames off.${tail}`;
  if (m.again === "empty") return `⚠ The motion look gave nothing usable for this shot and a second look at more key frames answered nothing: its prompt was written from the first ${n} key frames only, fewer than Motion frames off uses.${tail}`;
  if (m.again === "failed") return `⚠ The motion look gave nothing usable for this shot and a second look at more key frames failed: its prompt was written from the first ${n} key frames only, fewer than Motion frames off uses.${tail}`;
  return `⚠ The motion look gave nothing usable for this shot: its prompt was written from its ${n} key frames alone.${tail}`;
}

// 🤖 Auto prompt: what the looks at the source are made with now (bfs_shot_loop.look_settings and the two notes, as
// auto_prompt_shot records them in a written prompt's `look`): the settings of plan.auto_look, with the Key frames
// stored before 1.125.0 (auto_prompt.frames) until the new control is used, this shot's note, and how much of the
// observations the writer puts into the prompt (writer: "full", or "brief" as before 1.126.0), and the most tokens
// each answer may have (1.127.0: 0 = auto, else within the server's range). A limit is read as look_settings reads it:
// a number (cut to a whole one) or a text of 1 to 9 digits and nothing else; all the rest is auto
const tokenLimit = (v, lowest, highest) => {
  const n = typeof v === "number" && Number.isFinite(v) ? Math.trunc(v)
    : typeof v === "string" && /^[0-9]{1,9}$/.test(v) ? parseInt(v, 10) : 0;
  return n > 0 ? Math.max(lowest, Math.min(highest, n)) : 0;
};
function lookNow(plan, note) {
  const L = plan.auto_look && typeof plan.auto_look === "object" ? plan.auto_look : {};
  return { motion: L.motion == null || L.motion === "" ? "auto" : String(L.motion),
           detail: (L.detail != null ? L.detail : plan.auto_prompt?.frames) || 0, side: parseInt(L.side) || 0,
           video: typeof L.instruction === "string" ? L.instruction : "", shot: typeof note === "string" ? note : "",
           writer: L.writer === "brief" ? "brief" : "full",
           write_tokens: tokenLimit(L.write_tokens, 256, 8192), detail_tokens: tokenLimit(L.detail_tokens, 128, 4096),
           motion_tokens: tokenLimit(L.motion_tokens, 128, 4096) };
}
// true when a written prompt was made with other look settings or notes: a soft hint, never the "older" state (a
// prompt written before 1.125.0 records none and gets no hint; one written with 1.125.0 records no `writer`, which
// is then not compared: nothing the user set has changed; one written before 1.127.0 records no token limit and
// was written with them on auto, 0: a limit set since then is a change)
function lookChanged(entry, plan, note) {
  const made = entry && typeof entry === "object" ? entry.look : null;
  if (!made || typeof made !== "object") return false;
  const now = lookNow(plan, note);
  return ["motion", "detail", "side", "video", "shot", "writer"].some(
    k => (k !== "writer" || made.writer != null) && String(made[k] ?? "") !== String(now[k] ?? ""))
    || ["write_tokens", "detail_tokens", "motion_tokens"].some(k => String(made[k] ?? 0) !== String(now[k]));
}

const viewUrl = name => {
  if (!name) return "";
  const i = name.lastIndexOf("/");
  const sub = i >= 0 ? name.slice(0, i) : "", file = i >= 0 ? name.slice(i + 1) : name;
  return api.apiURL(`/view?filename=${encodeURIComponent(file)}&subfolder=${encodeURIComponent(sub)}&type=input`);
};
const store = {   // per-browser UI conveniences (never the plan itself)
  get: (k, d) => { try { const v = localStorage.getItem(k); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set: (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } },
};
// how many active BFS Shot LoRA Strength nodes the workflow has (the root graph, the graph on screen, the planner's
// own graph and their subgraphs), for the check on a shot that has its own LoRA strength; -1 when it cannot be told
function loraNodesIn(app, node) {
  try {
    const seen = new Set(); let count = 0;
    const visit = g => {
      if (!g || seen.has(g)) return;
      seen.add(g);
      for (const n of g.nodes ?? g._nodes ?? []) {
        if (!n || n.mode === 2 || n.mode === 4) continue;   // muted or bypassed: not in the queued workflow
        if ((n.comfyClass ?? n.type) === "BFSShotLoraStrength") count++;
        if (n.subgraph) visit(n.subgraph);
      }
    };
    visit(app.rootGraph); visit(app.graph); visit(node?.graph);
    return seen.size ? count : -1;
  } catch { return -1; }
}
// the loader wired to this planner's vlm input, as ComfyUI would run it ({class_type, inputs, slot}), so the server can
// load the VLM for the panel's buttons before the workflow has run once; null when nothing (active) is connected.
// Read from this node's own link, not by serializing the whole graph (other widgets' hooks would run on every click);
// only a virtual hop (Reroute, Set/Get) needs the serialized graph, and only for a planner in the root graph, where
// its id is unambiguous. Errors are thrown so the button shows them instead of using a VLM loaded earlier.
async function vlmSourceOf(node) {
  const slot = (node.inputs || []).findIndex(x => x.name === "vlm");
  const linkId = slot >= 0 ? node.inputs[slot].link : null;
  if (linkId == null) return null;
  const graph = node.graph;
  const linkOf = id => graph?.getLink?.(id) ?? (graph?.links instanceof Map ? graph.links.get(id) : graph?.links?.[id]);
  const link = linkOf(linkId);
  const origin = link ? graph.getNodeById(link.origin_id) : null;
  if (origin && !origin.isVirtualNode) {
    if (origin.mode === 2 || origin.mode === 4) return null;   // muted / bypassed loader: not run, like a queue
    const inputs = {};
    const widgets = origin.widgets || [];
    for (let i = 0; i < widgets.length; i++) {   // what a queue sends: the widget's serializeValue when it has one
      const w = widgets[i];
      if (!w.name || w.options?.serialize === false) continue;
      const v = w.serializeValue ? await w.serializeValue(origin, i) : w.value;
      inputs[w.name] = Array.isArray(v) ? { __value__: v } : v;
    }
    for (const inp of origin.inputs || []) {   // a linked input: the server refuses to load it alone
      const l = inp.link != null ? linkOf(inp.link) : null;
      if (l) inputs[inp.widget?.name ?? inp.name] = [String(l.origin_id), l.origin_slot];
    }
    return { class_type: origin.comfyClass ?? origin.type, inputs, slot: link.origin_slot };
  }
  const root = app.rootGraph ?? app.graph;
  if (graph && root && graph !== root)
    throw new Error("The VLM loader of a Shot Planner inside a subgraph must be wired straight to its vlm input for the panel to load it. Run the workflow once instead.");
  const { output } = await app.graphToPrompt();
  const me = output?.[String(node.id)];
  if (me?.class_type !== "BFSShotPlanner") return null;
  const via = me.inputs?.vlm;
  if (!Array.isArray(via)) return null;
  const src = output[String(via[0])];
  return src ? { class_type: src.class_type, inputs: src.inputs, slot: via[1] } : null;
}
const DEFAULT_W = 1180, MIN_W = 1040, MIN_H = 1000;   // node size: wide enough for the four-column settings
const TABS = [["video", "🎞 Video"], ["shots", "🎬 Shots"], ["people", "👥 People / Filters / Masks"], ["prompts", "📝 Prompts & refs"], ["run", "▶ Run"]];

function Panel(io) {
  const plan = reactive({ ...DEFAULTS });
  const files = reactive({ videos: [], images: [] });
  const an = ref(null);          // analysis from the server
  const cuts = ref([]);
  const detectorUsed = ref("");
  const size = reactive({ w: 0, h: 0 });
  const busy = ref(""); const error = ref("");
  // loading bar: what the server reports (stage, done/total) and how long it has been busy
  const status = reactive({ stage: "", done: 0, total: 0 });
  const busySince = ref(0); const now = ref(Date.now());
  const upPct = ref(-1);
  watch(busy, v => { if (v) { busySince.value = Date.now(); Object.assign(status, { stage: "", done: 0, total: 0 }); } else { busySince.value = 0; upPct.value = -1; } });
  const sel = ref(0); const zoom = ref(1);
  const rootEl = ref(null);
  // keep the selected shot's card in view in the sideways strip
  watch(sel, () => nextTick(() => rootEl.value?.querySelector(".shots .sc.sel")?.scrollIntoView({ block: "nearest", inline: "nearest" })));
  const hover = ref(null);       // {frame, x}
  const prog = reactive({ done: 0, count: 0 });
  const cache = reactive({ ok: [], stored: [], mb: 0, folder: "", temp: false, combined: null });
  // what the server learned about memory on this GPU (BFS Shot Join records every shot it receives)
  const vram = reactive({ gpu: "", total_gb: 0, free_gb: 0, max_tokens: 0, max_peak_gb: 0, runs: 0, ram_free_gb: 0 });
  async function refreshVram() {
    try { const r = await api.fetchApi("/bfs/shotloop/vram"); const j = await r.json(); if (!j.error) Object.assign(vram, j); } catch { /* optional */ }
  }
  const tlEl = ref(null);
  const stats = ref([]);         // per-shot content stats from /bfs/shotloop/filters
  const people = ref([]);        // cast from /bfs/shotloop/cast: [{id, thumb, share, first, last}]
  const maskPrev = ref({});      // "start-end" -> {frames, box, coverage, empty} from /bfs/shotloop/mask
  const showMasks = ref(true);   // overlay the mask preview on the shot cards
  const vlmSug = ref({});        // "start-end" -> {segment, shot, people, recommend, reason} from the VLM
  const modal = reactive({ open: false, idx: -1, key: 0, points: [], text: "", region: 1, groups: {}, prev: null, busy: "" });
  // a long request runs as a server job (see shotloop/job.js): its progress also comes with each poll
  const job = (url, init) => runJob(api, url, init, { onStatus: s => { if (busy.value || modal.busy) Object.assign(status, s); } });
  const segPeople = ref({});     // "start-end" -> {people, main} from /bfs/shotloop/plan
  const targetCrop = ref({});    // "start-end" -> data URL of the subject the description was made from
  const tab = ref(store.get("bfs.shotloop.tab", "shots"));
  watch(tab, v => store.set("bfs.shotloop.tab", v));
  // BFS Shot LoRA Strength nodes in the workflow (-1: not known), read when the plan is edited or a tab is opened
  const loraNodes = ref(-1);
  const refreshLoraNodes = () => { try { loraNodes.value = io.loraNodes ? io.loraNodes() : -1; } catch { loraNodes.value = -1; } };
  watch(tab, refreshLoraNodes);
  const tour = ref(0); // opened only by the user's Tour button; never shown automatically
  // what "Copy to other shots" copies (remembered per browser)
  const copyOpts = reactive(store.get("bfs.shotloop.copy", { ref: true, prompt: false, mask_text: false, points: false, crop: false,
                                                              target: false, chain: false, color_guide: false, scope: "all" }));
  watch(copyOpts, v => store.set("bfs.shotloop.copy", { ...v }), { deep: true });

  // one description per picture: picture_details, plus the ones plans before 1.113 saved per reference set in
  // ref_details ("a|b" -> {details, details2}, or one text for a); same rule as bfs_shot_loop.saved_picture_details
  const pictureDetailsOf = p => {
    const out = {};
    Object.entries(p.ref_details || {}).forEach(([key, v]) => {
      const [a, b] = key.split("|");
      const pairs = v && typeof v === "object" ? [[a, v.details || v.legacy], [b, v.details2]] : [[a, v]];
      pairs.forEach(([name, text]) => { if (name && text && !(name in out)) out[name] = String(text); });
    });
    Object.entries(p.picture_details || {}).forEach(([name, text]) => { if (text) out[name] = text; });
    return out;
  };
  const load = () => {
    let p = {};
    try { p = JSON.parse(io.getPlan() || "{}"); } catch { p = {}; }
    Object.assign(plan, DEFAULTS, p);
    plan.filters = { ...DEFAULTS.filters, ...(p.filters || {}) };
    plan.cast = { ...(p.cast || {}) };
    plan.mask_cfg = { ...MASK_DEFAULTS, ...(p.mask_cfg || {}) };
    plan.vlm_cfg = { ...VLM_DEFAULTS, ...(p.vlm_cfg || {}) };
    plan.ref_details = { ...(p.ref_details || {}) };
    plan.picture_details = { ...pictureDetailsOf(p) };
    plan.picture_cfg = { ...(p.picture_cfg || {}) };
    plan.auto_prompt = { ...AUTO_DEFAULTS, ...(p.auto_prompt || {}) };
    plan.auto_prompts = { ...(p.auto_prompts || {}) };
    // the looks at the source (1.125.0): their own key, never merged into auto_prompt or vlm_cfg, which every stored
    // shot's signature hashes whole
    plan.auto_look = { ...(p.auto_look || {}) };
    if (!Array.isArray(plan.bounds)) plan.bounds = [];
    if (!Array.isArray(plan.segs)) plan.segs = [];
    // plans before 1.113 had two references (ref / ref2): now a list of up to MAX_REFS pictures
    plan.global_refs = refList(p.global_refs, p.global_ref, p.global_ref2);
    plan.segs.forEach(m => { if (m) m.refs = refList(m.refs, m.ref, m.ref2); });
    // Colored Mark: a color per picture (was: two marker colors), regions tied to a picture (was: region 2)
    if (!Array.isArray(p.picture_colors)) plan.picture_colors = [p.global_color_guide_ref1 || MARK_PALETTE[0][0], p.global_color_guide_ref2 || MARK_PALETTE[1][0]];
    plan.segs.forEach(m => {
      if (!m) return;
      m.color_guide_regions = markRegions(m);
      ["color_guide_text2", "color_guide_points2", "color_guide_key2", "color_guide_color", "color_guide_color2"].forEach(k => delete m[k]);
    });
    Object.values(plan.cast).forEach(person => { if (person && typeof person === "object") { delete person.ref; delete person.ref2; delete person.guide_color; } });
    plan.segs.forEach(meta => { if (meta) { delete meta.color_guide_person; delete meta.color_guide_person2; } });
  };
  // any change of the plan (a new video, a prompt, a setting...) is a new loop run on the server: show its progress
  let progTimer = 0;
  // ref / ref2 (and global_ref / global_ref2) keep pictures 1 and 2 for older readers of the plan
  const syncRefs = () => {
    plan.global_refs = refList(plan.global_refs); [plan.global_ref = "", plan.global_ref2 = ""] = plan.global_refs;
    plan.global_color_guide_ref1 = pictureColor(plan, 1); plan.global_color_guide_ref2 = pictureColor(plan, 2);
    plan.segs.forEach(m => { if (m) { m.refs = refList(m.refs); [m.ref = "", m.ref2 = ""] = m.refs; } });
  };
  const save = () => { syncRefs(); io.setPlan(JSON.stringify(plan)); refreshLoraNodes(); clearTimeout(progTimer); progTimer = setTimeout(() => progress(), 400); };

  const n = computed(() => (an.value ? an.value.n : 0));      // the whole video on the timeline
  // the part the plan works on [lo, hi): start / end (0 = the end), then "max total seconds" counted from the start
  const range = computed(() => {
    const N = n.value; if (!N) return { lo: 0, hi: 0 };
    // frames (older plans saved seconds)
    const a = plan.start_f != null ? +plan.start_f : Math.round((+plan.start_s || 0) * plan.fps);
    const b = plan.end_f != null ? +plan.end_f : (+plan.end_s > 0 ? Math.round(+plan.end_s * plan.fps) : 0);
    const lo = Math.max(0, Math.min(N - 1, a));
    let hi = b > 0 ? Math.max(lo + 1, Math.min(N, b)) : N;
    if (+plan.max_total_s > 0) hi = Math.min(hi, lo + Math.max(1, Math.round(+plan.max_total_s * plan.fps)));
    return { lo, hi };
  });
  const maxLen = computed(() => snapDown(Math.round(plan.max_s * plan.fps), plan.grid));
  const segs = computed(() => {
    const N = n.value; if (!N) return [];
    const { lo, hi } = range.value;
    const b = [lo, ...plan.bounds.filter(x => x > lo && x < hi), hi].sort((a, c) => a - c);
    const cs = new Set(cuts.value);
    let out = [];
    for (let i = 0; i < b.length - 1; i++) {
      if (b[i + 1] <= b[i]) continue;
      const m = plan.segs[out.length] || {};
      out.push({ start: b[i], end: b[i + 1], len: b[i + 1] - b[i], gen: snapUp(b[i + 1] - b[i], plan.grid),
                 cut: cs.has(b[i]), enabled: m.enabled !== false, refs: refList(m.refs, m.ref, m.ref2), prompt: m.prompt || "",
                 force: m.force || "auto", chain: m.chain || "head", chainFrame: m.chain_frame || "first", chainHistory: historyLen(m.chain_history),
                 color_guide: !!m.color_guide, color_guide_picture: +m.color_guide_picture || 1,
                 color_guide_opacity: m.color_guide_opacity ?? 0.35, regions: markRegions(m),
                 crop: !!m.crop, inpaint: !!m.inpaint, paste: !!m.paste, pasteText: m.paste_text || "", strength: m.strength ?? 1, mask: m.mask || {}, target: m.target || "",
                 look_note: m.look_note || "", look_note_for: m.look_note_for || "",
                 lora_strength: m.lora_strength ?? null,   // its own LoRA strength (BFS Shot LoRA Strength); null: the loader's
                 extMask: !!plan.mask_video || !!(plan.track?.points?.length), trackMask: !!(plan.track?.points?.length) });
    }
    out.forEach(s => { s.names = shotRefNames(s.refs, plan.global_refs); [s.ref = "", s.ref2 = ""] = s.refs; });
    if (plan.max_parts > 0) out = out.slice(0, plan.max_parts);
    return out;
  });
  // shots on the timeline before "Max shots" keeps the first ones: more than segs means some are left out
  const allSegCount = computed(() => {
    if (!n.value) return 0;
    const { lo, hi } = range.value;
    const b = [lo, ...plan.bounds.filter(x => x > lo && x < hi), hi].sort((a, c) => a - c);
    return b.reduce((k, x, i) => k + (i && x > b[i - 1] ? 1 : 0), 0);
  });
  const whoIn = s => segPeople.value[segKey(s)] || null;
  const castOf = id => plan.cast[String(id)] || {};
  const included = id => !!personOf(id) && !castOf(id).ignore;
  const personOf = id => people.value.find(p => p.id === id) || null;
  const statFor = s => stats.value.find(x => x.start === s.start && x.end === s.end) || null;
  const filtersOn = computed(() => { const f = plan.filters; return !!(f.person || f.face || f.skip_dark || f.skip_static || f.max_persons > 0 || f.min_frames > 0); });
  const skipWhy = s => {
    if (!s.enabled) return "disabled";
    if (s.force === "run") return "";
    if (s.force === "skip") return "skipped by hand";
    const why = filtersOn.value ? (statFor(s)?.skip_reason || "") : "";
    if (why) return why;
    const who = whoIn(s);
    if (plan.cast_only && who && !who.people.some(p => included(p))) return "no detected person";
    return "";
  };
  const active = computed(() => segs.value.filter(s => !skipWhy(s)));
  const pxPerFrame = computed(() => {
    const w = (tlEl.value?.clientWidth || 600) - 2;
    return Math.max(0.2, (w / Math.max(1, n.value)) * zoom.value);
  });
  const tlWidth = computed(() => Math.max(1, Math.round(n.value * pxPerFrame.value)));

  // how a shot is generated: crop (the planner crops, the join pastes back) x inpaint (only the mask is regenerated,
// read by BFS Shot H3 Conditioning with inpaint = per shot)
// [key, name, crop, inpaint, paste]; paste = the whole frame is generated and BFS Shot Join pastes only the person back
const MODES = [["frame", "Full frame", false, false, false], ["paste", "Frame + paste", false, false, true], ["mask", "Mask only", false, true, false],
               ["crop", "Crop", true, false, false], ["cropmask", "Crop + mask", true, true, false]];
const modeOf = s => (MODES.find(m => m[2] === !!s.crop && m[3] === !!s.inpaint && m[4] === (!!s.paste && !s.crop && !s.inpaint))
                     || MODES[0])[0];
const modeName = s => MODES.find(m => m[0] === modeOf(s))[1];

const meta = i => { while (plan.segs.length <= i) plan.segs.push({}); return plan.segs[i]; };
  // the pictures a shot uses: "ref" = <Picture 1>, "ref2" = <Picture 2> (its own or the global ones)
  const refOf = (s, k) => s.names[k === "ref2" ? 1 : 0] || "";
  const promptOf = s => s.prompt || plan.global_prompt || "";
  // the pictures a prompt describes ({details} = 1, {details2} = 2, {details@Picture n}) all have a description
  const detailsOf = (s, prompt) => {
    const want = new Set();
    if (prompt.includes("{details}")) want.add(1);
    if (prompt.includes("{details2}")) want.add(2);
    for (const m of prompt.matchAll(/\{details@Picture\s*(\d+)\}/g)) want.add(+m[1]);
    return [...want].every(k => !s.names[k - 1] || plan.picture_details?.[s.names[k - 1]]);
  };

  // things worth fixing before a run, per shot (only shots that run)
  // ---- memory status: each shot's size (latent tokens = generated frames x resolution) against the biggest shot that
  // already ran on this GPU. Not a GB figure: ComfyUI offloads weights as needed, so only what ran here is a reference.
  const H3G = "H3 (17n+5)";
  const headOf = (s, i) => plan.run !== "auto" && s.chain === "head" && i > 0 && !s.cut && (plan.grid || H3G) === H3G
    ? Math.min(s.chainHistory || 22, 39) : 0;
  const shotTokens = (s, i) => {
    const hd = headOf(s, i), gen = hd ? snapUp(s.len + hd, plan.grid) : s.gen;
    const steps = (plan.grid || H3G) === H3G ? 5 * Math.ceil(gen / 17) - 3 : Math.ceil(gen / 4);
    return Math.max(1, steps) * Math.ceil((size.h || 0) / 16) * Math.ceil((size.w || 0) / 16);
  };
  const memory = computed(() => {
    const list = segs.value.map((s, i) => ({ i, tok: skipWhy(s) ? 0 : shotTokens(s, i), gen: s.gen + headOf(s, i) })).filter(x => x.tok > 0);
    const top = list.reduce((a, b) => (b.tok > a.tok ? b : a), { i: -1, tok: 0, gen: 0 });
    const ratio = vram.max_tokens ? top.tok / vram.max_tokens : 0;
    const level = !top.tok || !size.w ? "" : !vram.max_tokens ? "info" : ratio <= 1.05 ? "ok" : ratio <= 1.3 ? "note" : "warn";
    return { list, top, ratio, level };
  });
  // the final video as images (BFS Shot Join, save_to = images) is held in RAM whole: about 12 bytes per pixel per frame,
  // ~3.5x more with the comparison. Long videos should be written straight to a file instead.
  const joinRam = computed(() => {
    const frames = segs.value.reduce((t, s) => t + (skipWhy(s) && plan.skip_fill === "drop" ? 0 : s.len), 0);
    const gb = frames * (size.w || 0) * (size.h || 0) * 12 / 2 ** 30;
    return { frames, gb, long: vram.ram_free_gb > 0 && gb * 3.5 > 0.6 * vram.ram_free_gb };
  });
  const checks = computed(() => {
    const out = [];
    if (joinRam.value.long && active.value.length)
      out.push({ lvl: "warn", shot: 0, text: `long video: as images the final video needs ~${joinRam.value.gb.toFixed(1)} GB of RAM `
        + `(~${(joinRam.value.gb * 3.5).toFixed(1)} GB with the comparison) and ${vram.ram_free_gb} GB is free. Set BFS Shot Join `
        + `save_to = mp4 file: it writes the video straight to disk, shows it on the node and still gives the result to the next nodes` });
    segs.value.forEach((s, i) => {
      if (skipWhy(s)) return;
      const add = (lvl, text) => out.push({ lvl, shot: i, text });
      const p = promptOf(s);
      if (s.len > maxLen.value) add(plan.mode === "single" ? "note" : "warn", plan.mode === "single"
        ? `one shot of ${s.len} frames (${(s.len / plan.fps).toFixed(1)} s), longer than Max seconds / shot: the model may not hold it`
        : `longer than ${maxLen.value} frames: split it`);
      if ((s.crop || s.inpaint || s.paste) && !hasMask(s)) add("warn", `${modeName(s)} needs a mask (text, points or a mask video; or the planner's mask input)`);
      if (hasMask(s) && maskPrev.value[segKey(s)]?.empty) add("warn", "the mask preview found nothing");
      if (/\{target\}/.test(p) && !s.target) add("warn", "the prompt uses {target} but the shot has no target description");
      if (s.lora_strength != null && loraNodes.value === 0) add("warn", "has its own LoRA strength, but the workflow has no BFS Shot LoRA Strength node: the value is not used (add the node after your LoRA loaders)");
      if (/\{details/.test(p) && !detailsOf(s, p) && !plan.vlm_cfg?.enabled) add("info", "the prompt uses {details} but its pictures have no description yet");
      if (/\{details2?\}/.test(p) && (plan.vlm_cfg?.describe_preset || "short") !== "short")
        add("warn", "{details} sits inside a sentence of the prompt: use the 'short' describe preset (Prompts & refs), the other presets write a paragraph");
      if (!p) add("info", "no prompt (fine when the node's prompt input is connected)");
      if (!refOf(s, "ref")) add("info", "no reference picture");
      if (vram.max_tokens && shotTokens(s, i) > 1.3 * vram.max_tokens)
        add("warn", "much bigger than any shot that ran on this GPU (over 1.3×): it may run out of memory. Lower Megapixels or Max seconds / shot, use head 5, or set Between shots = free memory (Run tab)");
      if (i > 0 && plan.run === "auto" && (s.chain === "head" || s.chain === "history") && !s.cut)
        add("warn", `continuity '${s.chain}' does not work in the auto loop (the previous result does not exist yet): use Run = one run, shot by shot`);
    });
    return out;
  });
  const checksFor = i => checks.value.filter(c => c.shot === i);

  async function refreshFiles() {
    try { const r = await api.fetchApi("/bfs/shotloop/files"); const j = await r.json(); files.videos = j.videos || []; } catch (e) { /* ignore */ }
  }
  async function analyze() {
    an.value = null; error.value = "";
    if (!plan.video) return;
    busy.value = "Analysing video…";
    try {
      const j = await job(`/bfs/shotloop/analyze?video=${encodeURIComponent(plan.video)}&fps=${plan.fps}`);
      an.value = j;
      await autoSplit(plan.bounds.length === 0);
      people.value = []; segPeople.value = {};
      if (Object.keys(plan.cast).length || plan.cast_split || plan.cast_only) await findPeople(false);   // restore the cast of a saved plan
    } catch (e) { error.value = String(e.message || e); }
    busy.value = "";
  }
  async function autoSplit(apply = true) {
    if (!plan.video) return;
    busy.value = "Detecting cuts…"; error.value = "";
    try {
      // every detected boundary is kept (Max shots only picks how many shots run): asked for without the limit, the
      // last kept shot would otherwise have no end and run to the end of the range
      const body = { plan: { ...plan, bounds: apply ? [] : plan.bounds, max_parts: apply ? 0 : plan.max_parts } };
      const j = await job("/bfs/shotloop/plan", { method: "POST", body: JSON.stringify(body) });
      cuts.value = j.cuts || []; detectorUsed.value = j.detector || ""; size.w = j.width; size.h = j.height;
      segPeople.value = Object.fromEntries(j.segs.filter(s => s.main !== undefined && (s.people.length || people.value.length))
        .map(s => [`${s.start}-${s.end}`, { people: s.people, main: s.main }]));
      if (apply) {
        plan.bounds = j.segs.slice(1).map(s => s.start);
        const keep = plan.segs; plan.segs = j.segs.map((_, i) => ({ enabled: true, refs: refList(keep[i]?.refs), prompt: keep[i]?.prompt || "",
          chain: keep[i]?.chain || "head", chain_frame: keep[i]?.chain_frame || "first", chain_history: historyLen(keep[i]?.chain_history),
          crop: !!keep[i]?.crop, inpaint: !!keep[i]?.inpaint, paste: !!keep[i]?.paste, paste_text: keep[i]?.paste_text || "", strength: keep[i]?.strength ?? 1, mask: keep[i]?.mask || {}, target: keep[i]?.target || "",
          // your note about the shot's source stays with the shot's number, like its request, with the frames it was
          // typed for (the panel marks a note whose shot now covers other frames)
          look_note: keep[i]?.look_note || "", look_note_for: keep[i]?.look_note_for || "",
          ...(keep[i]?.lora_strength != null ? { lora_strength: keep[i].lora_strength } : {}),
          color_guide: !!keep[i]?.color_guide, color_guide_picture: keep[i]?.color_guide_picture || 1, color_guide_opacity: keep[i]?.color_guide_opacity ?? 0.35,
          color_guide_regions: (keep[i]?.color_guide_regions || []).map(r => ({ ...r })) }));
        sel.value = 0; save();
      }
    } catch (e) { error.value = String(e.message || e); }
    busy.value = "";
  }
  async function analyzeContent() {
    if (!plan.video) return;
    busy.value = "Detecting people and faces…"; error.value = "";
    try {
      const j = await job("/bfs/shotloop/filters", { method: "POST", body: JSON.stringify({ plan: { ...plan } }) });
      stats.value = j.segs.map(x => ({ ...x.stats, start: x.start, end: x.end, skip_reason: x.skip_reason }));
    } catch (e) { error.value = String(e.message || e); }
    busy.value = "";
  }
  async function findPeople(resplit = true) {
    if (!plan.video) return;
    busy.value = "Finding people by face…"; error.value = "";
    try {
      const j = await job("/bfs/shotloop/cast", { method: "POST", body: JSON.stringify({ plan: { ...plan } }) });
      people.value = j.people || [];
    } catch (e) { error.value = String(e.message || e); busy.value = ""; return; }
    busy.value = "";
    await autoSplit(resplit && !!plan.cast_split);
  }
  const setCast = (id, k, v) => {
    plan.cast = { ...plan.cast, [String(id)]: { ...castOf(id), [k]: v } };
    save();
  };
  async function describeTarget(i) {
    const s = segs.value[i]; if (!s) return;
    busy.value = "Selecting the person (SAM 3) and describing them (VLM)…"; busySince.value = Date.now(); error.value = "";
    try {
      const j = await job("/bfs/shotloop/target", { method: "POST", body: JSON.stringify({ plan: { ...plan }, index: i, vlm_source: await io.vlmSource?.() }) });
      targetCrop.value = { ...targetCrop.value, [segKey(s)]: j.crop };
      if (j.desc) setMeta(i, "target", j.desc);
      else if (j.vlm_error) error.value = `${j.vlm_error} (The SAM 3 cutout is shown below; you can type the target description yourself.)`;
      else if (!j.no_vlm) error.value = "The SAM 3 target cutout was created (shown below), but the VLM returned no description. Click Describe target again, try another describe preset or the 8B model, or type the target description yourself.";
      else error.value = "The SAM 3 target cutout was created (shown below), but no VLM is connected to describe it. Connect Qwen3-VL to the Shot Planner's vlm input; then click Describe target again. You can also type the target description yourself.";
    } catch (e) { error.value = String(e.message || e); }
    busy.value = "";
  }
  async function previewMask(i, spec, intoModal = false) {
    const s = segs.value[i]; if (!s) return;
    const label = "Segmenting with SAM 3… (the first time downloads/loads the model)";
    if (intoModal) { modal.busy = label; busySince.value = Date.now(); Object.assign(status, { stage: "", done: 0, total: 0 }); } else busy.value = label;
    error.value = "";
    try {
      const j = await job("/bfs/shotloop/mask", { method: "POST", body: JSON.stringify({ plan: { ...plan }, index: i, mask: spec || null }) });
      if (intoModal) modal.prev = j; else maskPrev.value = { ...maskPrev.value, [segKey(s)]: j };
    } catch (e) { error.value = String(e.message || e); }
    if (intoModal) modal.busy = ""; else busy.value = "";
  }
  const setMask = (i, k, v) => {
    const m = meta(i); if ((m.mask || {})[k] === v) return;
    m.mask = { ...(m.mask || {}), [k]: v }; save();
    const s = segs.value[i];   // the old preview no longer matches
    if (s && maskPrev.value[segKey(s)]) { const mp = { ...maskPrev.value }; delete mp[segKey(s)]; maskPrev.value = mp; }
  };
  const setMaskCfg = (k, v) => { plan.mask_cfg = { ...plan.mask_cfg, [k]: v }; save(); maskPrev.value = {}; };
  // Colored Mark regions in the points window: 1 = the shot's own selection (its mask), 2.. = its extra regions
  const openPoints = (i, region = 1) => {
    const s = segs.value[i]; if (!s) return;
    const g1 = { key: s.mask.key ?? Math.floor(s.len / 2), points: [...(s.mask.points || [])], text: s.mask.text || "" };
    const groups = { 1: g1 };
    if (s.color_guide) s.regions.forEach((r, j) => { groups[j + 2] = { key: r.key ?? g1.key, points: [...(r.points || [])], text: r.text || "" }; });
    const g = groups[region] || g1;
    Object.assign(modal, { open: true, idx: i, region: groups[region] ? region : 1, groups, key: g.key, points: [...g.points],
      text: g.text, prev: null, busy: "" });
  };
  const switchPointRegion = region => {
    modal.groups[modal.region] = { key: modal.key, points: [...modal.points], text: modal.text };
    const next = modal.groups[region] || { key: modal.key, points: [], text: "" };
    modal.region = region; modal.points = [...next.points]; modal.text = next.text; modal.prev = null;
  };
  const commitPointGroups = i => {
    modal.groups[modal.region] = { key: modal.key, points: [...modal.points], text: modal.text };
    const m = meta(i), g1 = modal.groups[1];
    m.mask = { ...(m.mask || {}), points: [...g1.points], key: g1.key, text: g1.text };
    if (segs.value[i]?.color_guide) {
      m.color_guide_regions = markRegions(m).map((r, j) => {
        const g = modal.groups[j + 2];
        return g ? { ...r, points: [...g.points], key: g.key, text: g.text } : r;
      });
    }
  };
  // the picture a region becomes (region 1 = the shot's own selection) and the extra regions
  const setMarkPicture = (i, region, k) => {
    const m = meta(i);
    if (region === 1) m.color_guide_picture = k;
    else m.color_guide_regions = markRegions(m).map((r, j) => (j === region - 2 ? { ...r, picture: k } : r));
    save();
  };
  const addMarkRegion = i => {
    const m = meta(i), used = new Set([+m.color_guide_picture || 1, ...markRegions(m).map(r => r.picture)]);
    const n = Math.max(2, segs.value[i]?.names.length || 0);
    let k = 1; while (used.has(k) && k < n) k++;
    m.color_guide_regions = [...markRegions(m), { picture: k, text: "", points: [], key: 0 }]; save();
  };
  const setMarkRegion = (i, j, field, v) => {
    const m = meta(i); m.color_guide_regions = markRegions(m).map((r, q) => (q === j ? { ...r, [field]: v } : r)); save();
  };
  const removeMarkRegion = i => j => { const m = meta(i); m.color_guide_regions = markRegions(m).filter((_, q) => q !== j); save(); };
  const setPictureColor = (k, color) => {
    const list = [...(plan.picture_colors || [])];
    while (list.length < k) list.push(pictureColor(plan, list.length + 1));
    list[k - 1] = color; plan.picture_colors = list; save();
  };
  const savePoints = () => {
    const i = modal.idx; commitPointGroups(i); save();
    if (modal.prev) maskPrev.value = { ...maskPrev.value, [segKey(segs.value[modal.idx])]: modal.prev };
    modal.open = false;
  };
  const targets = (scope, from) => segs.value.map((_, i) => i).filter(i => i !== from && (scope === "all" || i > from));
  // the same selection on other shots (a subject that stays in place): each shot gets the points on its frame at the
  // same relative position as the key frame here
  const pointsTo = (points, key, text, fromIdx, scope = "all") => {
    const src = segs.value[fromIdx]; const rel = src ? key / Math.max(1, src.len - 1) : 0.5;
    [fromIdx, ...targets(scope, fromIdx)].forEach(i => {
      const x = segs.value[i], m = meta(i);
      m.mask = { ...(m.mask || {}), points: points.map(p => ({ ...p })), key: Math.round(rel * Math.max(0, x.len - 1)), text: text ?? (m.mask || {}).text };
    });
    maskPrev.value = {}; save();
  };
  const savePointsAll = () => {
    if (segs.value[modal.idx]?.color_guide) { commitPointGroups(modal.idx); save(); }
    else pointsTo(modal.points, modal.key, modal.text, modal.idx);
    modal.open = false;
  };
  // one selection tracked by SAM 3 through the whole video (or range): every shot without its own selection takes its
  // part of that track, so the subject is found wherever it moves (copied points can fall on the background)
  const saveTrack = () => {
    const s0 = segs.value[modal.idx]; if (!s0 || !modal.points.length) return;
    const own = segs.value.filter((x, i) => i !== modal.idx && (x.mask.text || (x.mask.points || []).length)).length;
    if (own && !window.confirm(`${own} other shot(s) have their own mask text or points, which would win over the track. Clear them so every shot uses the track?`)) {
      // keep them: those shots keep their own selection
    } else {
      segs.value.forEach((_, i) => { const m = meta(i); if (m.mask) { m.mask = { ...m.mask, points: [], text: "" }; } });
    }
    const m = meta(modal.idx); m.mask = { ...(m.mask || {}), points: [], text: "" };
    plan.track = { points: modal.points.map(p => ({ ...p })), frame: s0.start + modal.key, text: modal.text || "",
                   threshold: plan.mask_cfg?.threshold ?? 0.5 };
    maskPrev.value = {}; save(); modal.open = false;
  };
  const clearTrack = () => { plan.track = null; maskPrev.value = {}; save(); };
  const clearMask = i => {
    const m = meta(i); m.mask = {}; m.color_guide_regions = [];
    m.crop = false; m.inpaint = false; m.paste = false;
    const k = segs.value[i] ? segKey(segs.value[i]) : null;
    if (k) { const mp = { ...maskPrev.value }; delete mp[k]; maskPrev.value = mp; }
    save();
  };
  // copy the chosen settings of shot `from` to the other shots (all of them, or the ones after it)
  const COPY_FIELDS = { ref: "references", prompt: "prompt", mask_text: "mask text", points: "mask points", mask_video: "mask video", crop: "mode",
                        target: "{target}", chain: "continuity", color_guide: "Colored Mark" };
  const copyFrom = (from, fields = copyOpts, scope = copyOpts.scope) => {
    const src = segs.value[from]; if (!src) return 0;
    const to = targets(scope, from);
    to.forEach(i => {
      const m = meta(i), x = segs.value[i];
      if (fields.ref) m.refs = [...src.refs];
      if (fields.prompt) m.prompt = src.prompt;
      if (fields.mask_text) m.mask = { ...(m.mask || {}), text: src.mask.text || "" };
      if (fields.mask_video) m.mask = { ...(m.mask || {}), video: src.mask.video || "" };
      if (fields.crop && (hasMask(x) || src.mask.text || fields.mask_text)) { m.crop = src.crop; m.inpaint = src.inpaint; m.paste = src.paste; m.paste_text = src.pasteText; m.strength = src.strength; }
      if (fields.target) m.target = src.target;
      if (fields.color_guide) {
        m.color_guide = src.color_guide; m.color_guide_picture = src.color_guide_picture;
        m.color_guide_opacity = src.color_guide_opacity;
        m.color_guide_regions = src.regions.map(r => ({ ...r, points: [...(r.points || [])] }));
      }
      if (fields.chain && i > 0) { m.chain = src.chain; m.chain_frame = src.chainFrame; m.chain_history = src.chainHistory; }
    });
    if (fields.points && (src.mask.points || []).length) pointsTo(src.mask.points, src.mask.key ?? Math.floor(src.len / 2), undefined, from, scope);
    if (fields.mask_text || fields.points || fields.mask_video) maskPrev.value = {};
    save();
    return to.length;
  };
  const mergeSug = list => { const o = { ...vlmSug.value }; for (const x of list || []) o[`${x.start}-${x.end}`] = x; vlmSug.value = o; };
  async function analyseVLM() {
    busy.value = "Asking the VLM about every shot…"; error.value = "";
    try {
      const j = await job("/bfs/shotloop/vlm", { method: "POST", body: JSON.stringify({ plan: { ...plan }, vlm_source: await io.vlmSource?.() }) });
      mergeSug(j.segs);
    } catch (e) { error.value = String(e.message || e); }
    busy.value = "";
  }
  // reference sets used by the plan (global and per shot): one description each
  // every picture the plan uses, once, with where it is <Picture n>: one description each ({details@Picture n})
  const pictures = computed(() => {
    const out = new Map();
    const add = (name, where) => { if (!name) return; if (!out.has(name)) out.set(name, []); out.get(name).push(where); };
    plan.global_refs.forEach((x, k) => add(x, `global ${k + 1}`));
    segs.value.forEach((x, i) => x.names.forEach((name, k) => { if (x.refs[k] === name) add(name, `#${i + 1}: ${k + 1}`); }));
    return [...out.entries()].map(([name, where]) => ({ name, where }));
  });
  // names: the pictures to describe (by default all of them, except the ones that keep their own description)
  const describable = computed(() => pictures.value.map(x => x.name).filter(n => !plan.picture_cfg?.[n]?.keep));
  async function describePictures(names = describable.value) {
    if (!names.length) return;
    busy.value = "Describing the pictures with the VLM…"; error.value = "";
    try {
      const j = await job("/bfs/shotloop/describe", { method: "POST",
        body: JSON.stringify({ plan: { ...plan }, pictures: names, vlm_source: await io.vlmSource?.() }) });
      plan.picture_details = { ...plan.picture_details, ...j.pictures }; save();
    } catch (e) { error.value = String(e.message || e); }
    busy.value = "";
  }
  const setPictureDetail = (name, v) => { plan.picture_details = { ...plan.picture_details, [name]: v }; save(); };
  // a picture's own describe preset ("" = the card's) and custom instruction
  // 🤖 Auto prompt: what a shot's written prompt was made from (same string as bfs_shot_loop.auto_prompt_for), so the
  // panel shows when the request, pictures, marks or mode changed after it was written
  const autoFor = s => {
    const marks = s.color_guide ? [[s.color_guide_picture, pictureColor(plan, s.color_guide_picture)],
      ...s.regions.filter(r => String(r.text || "").trim() || (r.points || []).length).map(r => [r.picture, pictureColor(plan, r.picture)])] : [];
    const kept = keptPictureDetails(plan, s.names);
    return JSON.stringify([s.prompt || plan.global_prompt || "", s.names, marks, modeOf(s), s.mask?.text || "", s.target || "",
      plan.auto_prompt?.template || "", plan.auto_prompt?.style || "h3", plan.auto_prompt?.trigger ?? "motion_transfer", "fitted-picture-details-v8",
      ...(kept.length ? [kept] : [])]);
  };
  const writtenOf = s => plan.auto_prompts?.[segKey(s)] || null;
  // 🔒 use my prompt: the shot's written prompt is sent as written, never dated or rewritten
  const lockedOf = s => lockedPrompt(plan, segKey(s));
  const setAuto = (k, v) => { plan.auto_prompt = { ...plan.auto_prompt, [k]: v }; save(); };
  // the looks at the source: Key frames, Motion frames, Key frame size, the answers' token limits and your
  // instruction (plan.auto_look), and
  // your note about one shot's source (in the shot's own settings, so no write, edit, lock or run can lose it)
  const setLook = (k, v) => { plan.auto_look = { ...(plan.auto_look || {}), [k]: v }; save(); };
  const setLookNote = (i, v) => {
    const s = segs.value[i];   // the frames the note is typed for: only the panel reads it (never the server)
    Object.assign(meta(i), { look_note: v, look_note_for: v && s ? segKey(s) : "" }); save();
  };
  const lookChangedOf = s => lookChanged(writtenOf(s), plan, s.look_note);
  // an edit keeps what the VLM saw in the source and what the looks were made with; forgetting the prompt (✕, an
  // emptied box) forgets both
  const setWritten = (s, text) => {
    const k = segKey(s), { seen, look, ...cur } = plan.auto_prompts[k] || {};
    plan.auto_prompts = { ...plan.auto_prompts, [k]: { ...cur, text, for: cur.for ?? autoFor(s), ...(text && seen ? { seen } : {}), ...(text && look ? { look } : {}) } }; save();
  };
  const seenOf = s => sourceLook(writtenOf(s));
  // the motion look gave the writer nothing (it failed, answered nothing, or only named times): written as with one look
  const motionFailedOf = s => !!seenOf(s)?.motion?.unused;
  const motionSaidOf = s => motionSaid(seenOf(s));
  const setLock = (s, on) => {
    const k = segKey(s), { lock, ...cur } = plan.auto_prompts[k] || {};
    plan.auto_prompts = { ...plan.auto_prompts, [k]: on ? { text: "", ...cur, lock: true } : cur }; save();
  };
  // prompts the VLM wrote: a shot locked meanwhile keeps its own
  const mergeWritten = prompts => {
    const out = { ...plan.auto_prompts };
    for (const [k, v] of Object.entries(prompts || {})) if (!lockedPrompt(plan, k)) out[k] = v;
    plan.auto_prompts = out;
  };
  // the VLM writes the prompts of these shots (all by default), never a locked one
  async function writePrompts(indices = segs.value.map((_, i) => i)) {
    indices = indices.filter(i => segs.value[i] && !lockedOf(segs.value[i]));
    if (!indices.length) return;   // (the server reads an empty list as every shot)
    busy.value = `Writing ${indices.length} prompt(s) with the VLM…`; error.value = "";
    try {
      const j = await job("/bfs/shotloop/autoprompt", { method: "POST", body: JSON.stringify({ plan: { ...plan }, indices, vlm_source: await io.vlmSource?.() }) });
      mergeWritten(j.prompts); save();
    } catch (e) { error.value = String(e.message || e); }
    busy.value = "";
  }
  const setPictureCfg = (name, k, v) => {
    plan.picture_cfg = { ...plan.picture_cfg, [name]: { ...(plan.picture_cfg[name] || {}), [k]: v } }; save();
  };
  const setVlmCfg = (k, v) => { plan.vlm_cfg = { ...plan.vlm_cfg, [k]: v }; save(); };
  const applySug = (i, what) => {
    const s = segs.value[i], g = s && vlmSug.value[segKey(s)]; if (!g) return;
    if (what === "segment" && g.segment) setMask(i, "text", g.segment);
    if (what === "skip") setMeta(i, "force", g.recommend === "skip" ? "skip" : "auto");
  };
  const applyAllSug = () => {
    segs.value.forEach((s, i) => {
      const g = vlmSug.value[segKey(s)]; if (!g) return;
      const m = meta(i);
      if (g.segment && !(m.mask?.text || (m.mask?.points || []).length)) m.mask = { ...(m.mask || {}), text: g.segment };
      if (g.recommend === "skip" && (m.force || "auto") === "auto") m.force = "skip";
    });
    save();
  };
  const setCastOpt = (k, v) => { plan[k] = v; save(); if (k === "cast_split") autoSplit(true); };
  const setFilter = (k, v) => { plan.filters = { ...plan.filters, [k]: v }; save(); if (stats.value.length) analyzeContent(); };
  const setPlan = (k, v, after) => { plan[k] = v; save(); after && after(); };
  // the range changed: split again inside it (the per-shot settings stay with the shot at the same position)
  // start / end in timeline frames (end 0 = the end of the video); the old seconds fields are cleared
  const setRange = (k, v) => { plan[k] = Math.max(0, Math.round(+v || 0)); plan.start_s = 0; plan.end_s = 0; save(); autoSplit(true); };
  const setGlobalMaskVideo = v => { plan.mask_video = v; save(); maskPrev.value = {}; };
  // XHR instead of fetch: big videos show how much has been sent
  const postWithProgress = (url, body, onPct) => new Promise((resolve, reject) => {
    const x = new XMLHttpRequest();
    x.open("POST", api.apiURL(url));
    if (api.user) x.setRequestHeader("Comfy-User", api.user);
    x.upload.onprogress = e => { if (e.lengthComputable) onPct(e.loaded / e.total); };
    x.onload = () => (x.status >= 200 && x.status < 300) ? resolve(JSON.parse(x.responseText || "{}")) : reject(new Error(`HTTP ${x.status}`));
    x.onerror = () => reject(new Error("network error"));
    x.send(body);
  });
  // big files go in 8 MB pieces: ComfyUI refuses any single request over --max-upload-size (100 MB by default)
  const CHUNK = 8 * 1024 * 1024, CHUNKED_FROM = 32 * 1024 * 1024;
  async function uploadChunked(file, onPct) {
    const id = `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 12)}`;
    for (let off = 0; off < file.size; off += CHUNK) {
      const piece = file.slice(off, Math.min(file.size, off + CHUNK));
      for (let tries = 0; ; tries++) {          // a dropped piece is sent again (it is written at its offset)
        try {
          await postWithProgress(`/bfs/upload/chunk?id=${id}&offset=${off}`, piece,
                                 f => onPct((off + f * piece.size) / file.size));
          break;
        } catch (e) { if (tries >= 3) throw e; await new Promise(r => setTimeout(r, 1000 * (tries + 1))); }
      }
    }
    const r = await fetch(api.apiURL("/bfs/upload/finish"), { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id, name: file.name, size: file.size }) });
    const j = await r.json();
    if (!r.ok || j.error) throw new Error(j.error || `HTTP ${r.status}`);
    return j.name;
  }
  async function upload(file, cb) {
    const mb = (file.size / 1e6).toFixed(1);
    busy.value = `Uploading ${file.name} (${mb} MB)…`; upPct.value = 0;
    try {
      let name;
      if (file.size >= CHUNKED_FROM) name = await uploadChunked(file, f => { upPct.value = f; });
      else {
        const fd = new FormData(); fd.append("image", file); fd.append("type", "input"); fd.append("overwrite", "true");
        const j = await postWithProgress("/upload/image", fd, f => { upPct.value = f; });
        name = j.subfolder ? `${j.subfolder}/${j.name}` : j.name;
      }
      await refreshFiles();
      cb(name);
    } catch (e) { error.value = `Upload failed: ${e}`; }
    busy.value = "";
  }
  const pickFile = (accept, cb) => {
    const inp = document.createElement("input"); inp.type = "file"; inp.accept = accept;
    inp.onchange = () => inp.files[0] && upload(inp.files[0], cb); inp.click();
  };
  // several files: uploaded one after the other, cb gets the names in order
  const uploadAll = async (files, cb) => {
    const names = [];
    for (const f of files) await upload(f, name => names.push(name));
    if (names.length) cb(names);
  };
  const pickFiles = (accept, cb) => {
    const inp = document.createElement("input"); inp.type = "file"; inp.accept = accept; inp.multiple = true;
    inp.onchange = () => uploadAll([...inp.files], cb); inp.click();
  };
  async function progress(reset = false) {
    if (!plan.video || plan.run === "auto") { prog.done = 0; prog.count = 0; Object.assign(cache, { ok: [], stored: [], mb: 0 }); return; }
    try {
      const r = await api.fetchApi("/bfs/shotloop/progress", { method: "POST", body: JSON.stringify({ plan: { ...plan }, plan_raw: io.getPlan(), reset }) });
      const j = await r.json();
      if (!j.error) { prog.done = j.done; prog.count = j.count || active.value.length; Object.assign(cache, j); }
    } catch { /* ignore */ }
  }
  // ---- stored shots: redo some, or combine what is stored into an MP4 (low memory, on the server)
  async function redo(shots, cascade = true, cancel = false) {
    try {
      const r = await api.fetchApi("/bfs/shotloop/redo", { method: "POST", body: JSON.stringify({ plan: { ...plan }, shots, cascade, cancel }) });
      const j = await r.json(); if (j.error) error.value = j.error; else { Object.assign(cache, j); prog.done = j.done; }
    } catch (e) { error.value = `${e}`; }
  }
  async function combine() {
    busy.value = "Combining the stored shots into an MP4";
    try {
      const j = await job("/bfs/shotloop/combine", { method: "POST", body: JSON.stringify({ plan: { ...plan },
        crossfade: plan.combine_crossfade ?? 4, crf: plan.combine_crf ?? 17 }) });
      cache.combined = { ...j, url: api.apiURL(`/view?filename=${encodeURIComponent(j.filename)}&subfolder=${encodeURIComponent(j.subfolder)}&type=output`) };
    } catch (e) { error.value = String(e.message || e); }
    busy.value = "";
  }
  // a shot of the panel (any, skipped ones too) -> its cache state: "ok" stored and up to date, "run" runs next time
  const cacheOf = s => { const k = active.value.indexOf(s); return k < 0 || !cache.ok.length ? "" : cache.ok[k] ? "ok" : "run"; };

  // ---- editing
  const setVideo = v => {
    const other = v !== plan.video;
    plan.video = v; plan.bounds = []; plan.segs = [];
    if (v) {
      // the instruction for the looks describes the source video (the look settings beside it do not): not this one's
      if (other && plan.auto_look?.instruction) plan.auto_look = { ...plan.auto_look, instruction: "" };
      // A new source starts as one manageable clip. The user can widen the range or ask for an automatic split later;
      // do not surprise them with a wall of detected shots on first load.
      plan.mode = "single";
      plan.start_f = 0;
      plan.end_f = Math.round(15 * plan.fps);
      plan.start_s = 0; plan.end_s = 0; plan.max_total_s = 0;
      tab.value = "video";
    }
    save(); analyze();
  };
  const splitAt = f => {
    const { lo, hi } = range.value; f = Math.round(f);
    if (f <= lo || f >= hi || plan.bounds.includes(f)) return;
    const i = segs.value.findIndex(s => f > s.start && f < s.end);
    // a split you make by hand always shows: "Max shots" (e.g. 1 in a one-shot workflow) only limits detected shots
    if (plan.max_parts > 0 && allSegCount.value >= plan.max_parts) plan.max_parts = allSegCount.value + 1;
    plan.bounds = [...plan.bounds, f].sort((a, c) => a - c);
    plan.segs.splice(i + 1, 0, { ...(plan.segs[i] || {}) });
    sel.value = i + 1; save();
  };
  const mergeNext = i => {
    const s = segs.value[i]; if (!s || i >= segs.value.length - 1) return;
    plan.bounds = plan.bounds.filter(b => b !== s.end); plan.segs.splice(i + 1, 1); save();
  };
  // Delete / Backspace on a selected shot: remove the cut at its start (merge into the previous shot;
  // the first shot merges with the next one)
  const removeCut = i => {
    const S = segs.value, s = S[i]; if (!s || S.length < 2) return;
    if (i === 0) { mergeNext(0); sel.value = 0; return; }
    plan.bounds = plan.bounds.filter(b => b !== s.start); plan.segs.splice(i, 1);
    sel.value = i - 1; save();
  };
  const select = i => { if (i >= 0 && i < segs.value.length) sel.value = i; };
  const onKey = e => {
    const t = e.target, tag = (t?.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select" || t?.isContentEditable) return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {     // previous / next shot
      e.preventDefault(); e.stopPropagation(); select(sel.value + (e.key === "ArrowLeft" ? -1 : 1)); return;
    }
    if (e.key !== "Delete" && e.key !== "Backspace") return;
    e.preventDefault(); e.stopPropagation();   // keep ComfyUI from deleting the node
    removeCut(sel.value);
  };
  const setMeta = (i, k, v) => { meta(i)[k] = v; save(); };
  // a shot's own LoRA strength: the key exists only when set (a plan that does not use it never gets it)
  const setLoraStrength = (i, v) => { const x = typeof v === "string" && !v.trim() ? NaN : Number(v ?? NaN); if (!Number.isFinite(x)) delete meta(i).lora_strength; else meta(i).lora_strength = Math.round(Math.min(2, Math.max(0, x)) * 100) / 100; save(); };
  const setMode = (i, mode) => { const m = MODES.find(x => x[0] === mode); Object.assign(meta(i), { crop: m[2], inpaint: m[3], paste: m[4] }); save(); };
  const drag = (k, ev) => {
    ev.preventDefault(); ev.stopPropagation();
    const handle = ev.currentTarget, pointerId = ev.pointerId;
    handle?.setPointerCapture?.(pointerId);
    const box = tlEl.value.getBoundingClientRect();
    const move = e => {
      const x = e.clientX - box.left + tlEl.value.scrollLeft;
      const f = Math.round(x / pxPerFrame.value);
      const lo = (plan.bounds[k - 1] ?? range.value.lo) + 1, hi = (plan.bounds[k + 1] ?? range.value.hi) - 1;
      plan.bounds[k] = Math.max(lo, Math.min(hi, f));
      hover.value = { frame: plan.bounds[k], x };
    };
    const up = () => {
      handle?.releasePointerCapture?.(pointerId);
      window.removeEventListener("pointermove", move, true); window.removeEventListener("pointerup", up, true);
      window.removeEventListener("pointercancel", up, true); window.removeEventListener("blur", up, true); save();
    };
    // Capture phase plus pointer capture keeps the drag alive beyond the node's small visible panel.
    window.addEventListener("pointermove", move, true); window.addEventListener("pointerup", up, true);
    window.addEventListener("pointercancel", up, true); window.addEventListener("blur", up, true);
  };
  const frameAt = e => { const box = tlEl.value.getBoundingClientRect(); const x = e.clientX - box.left + tlEl.value.scrollLeft; return { frame: Math.max(0, Math.min(n.value - 1, Math.round(x / pxPerFrame.value))), x }; };
  const thumbFor = f => { const t = an.value?.thumbs; if (!t?.length) return ""; let b = t[0]; for (const x of t) { if (x.f <= f) b = x; else break; } return b.src; };

  // ---- preview player
  const vid = ref(null);
  const play = reactive({ mode: "", idx: -1, frame: 0, loop: false });
  const stopAt = () => { const s = segs.value[play.idx]; return s ? s.end / plan.fps : Infinity; };
  const tick = () => {
    const v = vid.value; if (!v) return;
    play.frame = Math.floor(v.currentTime * plan.fps + 1e-3);
    if (!play.mode) return;
    if (play.mode === "all") {
      const i = segs.value.findIndex(s => play.frame >= s.start && play.frame < s.end);
      if (i >= 0 && skipWhy(segs.value[i])) {            // jump over shots that will not run
        const nxt = segs.value.slice(i + 1).find(s => !skipWhy(s));
        if (nxt) v.currentTime = nxt.start / plan.fps + 1e-3; else { v.pause(); play.mode = ""; }
        return;
      }
      if (i >= 0) play.idx = i;
      if (play.frame >= n.value) { v.pause(); play.mode = ""; }
    } else if (v.currentTime >= stopAt() - 1e-3) {
      const s = segs.value[play.idx];
      if (play.loop && s) v.currentTime = s.start / plan.fps + 1e-3; else { v.pause(); play.mode = ""; v.currentTime = stopAt() - 0.5 / plan.fps; }
    }
  };
  let raf = 0;
  const loop = () => { tick(); raf = requestAnimationFrame(loop); };
  const playShot = i => {
    const v = vid.value, s = segs.value[i]; if (!v || !s) return;
    sel.value = i; play.idx = i; play.mode = "shot";
    v.currentTime = s.start / plan.fps + 1e-3; v.play();
  };
  const playAll = () => {
    const v = vid.value; if (!v) return;
    play.mode = "all"; const first = segs.value.find(s => !skipWhy(s)) || segs.value[0];
    play.idx = segs.value.indexOf(first); v.currentTime = (first?.start || 0) / plan.fps + 1e-3; v.play();
  };
  const stop = () => { vid.value?.pause(); play.mode = ""; };
  const seek = f => {
    play.frame = Math.max(0, Math.min(n.value - 1, Math.round(f)));
    const v = vid.value; if (v) v.currentTime = play.frame / plan.fps + 1e-3;
  };

  // ---- queue loop events. Every panel in the tab hears them: one whose node is not in the workflow on screen (a copy
  // the frontend made and never added, a node an older frontend left behind in a subgraph) does not answer; when that
  // cannot be told (null) it answers (shotloop/requeue.js)
  const here = fn => e => { if (!io.live || io.live() !== false) fn(e); };
  const showProg = e => { prog.done = e.detail.done; prog.count = e.detail.count; refreshVram(); };
  const onProg = here(showProg);
  const onStatus = here(e => { if (busy.value || modal.busy) Object.assign(status, e.detail || {}); });
  let clock = 0;
  const onVlm = here(e => { if (e.detail?.video === plan.video) mergeSug(e.detail.segs); });
  // prompts the planner's VLM wrote while running (shots that had none): kept in the plan, so they stay the same
  const onAutoPrompt = here(e => {
    const d = e.detail; if (d?.video !== plan.video) return;
    const tpl = typeof d.template === "string" && d.template !== (plan.auto_prompt.template || "");
    if (tpl) plan.auto_prompt = { ...plan.auto_prompt, template: d.template };   // the prompt input of the last run
    if (tpl || Object.keys(d.prompts || {}).length) { mergeWritten(d.prompts); save(); }
  });
  // a shot was stored and more are left: one job for the next shot, whatever the number of panels that hear of it
  const onNext = here(e => { showProg(e); queueNextOnce(e, { plan, live: io.live, queue: () => app.queuePrompt(0, 1) }); });
  onMounted(() => {
    load(); refreshFiles(); analyze(); progress(); refreshVram(); refreshLoraNodes(); raf = requestAnimationFrame(loop);
    setTimeout(refreshLoraNodes, 1500);   // the planner may be created before the other nodes of a workflow being loaded
    if (!plan.video) tab.value = "video";
    api.addEventListener("bfs-shotloop-progress", onProg); api.addEventListener("bfs-shotloop-next", onNext);
    api.addEventListener("bfs-shotloop-vlm", onVlm);
    api.addEventListener("bfs-shotloop-autoprompt", onAutoPrompt);
    api.addEventListener("bfs-shotloop-status", onStatus);
    clock = setInterval(() => { if (busy.value || modal.busy) now.value = Date.now(); }, 500);
  });
  onBeforeUnmount(() => { cancelAnimationFrame(raf); api.removeEventListener("bfs-shotloop-progress", onProg); api.removeEventListener("bfs-shotloop-next", onNext); api.removeEventListener("bfs-shotloop-vlm", onVlm); api.removeEventListener("bfs-shotloop-autoprompt", onAutoPrompt); api.removeEventListener("bfs-shotloop-status", onStatus); clearInterval(clock); });
  io.expose({ reload: () => { load(); analyze(); progress(); refreshLoraNodes(); } });   // after a workflow loaded: its nodes exist now

  // 🧠 the memory status at the top: the plan's biggest shot against the biggest one that ran on this GPU
  const kTok = n => (n >= 1000 ? `${(n / 1000).toFixed(n >= 100000 ? 0 : 1)}k` : `${n}`);
  function memTip(m) {
    const gpu = vram.gpu ? `${vram.gpu} · ${vram.total_gb} GB (${vram.free_gb} GB free now)` : "no CUDA GPU seen by the server";
    const top = m.top.i >= 0 ? `Biggest shot in this plan: #${m.top.i + 1}, ${m.top.gen} frames at ${size.w}×${size.h} = ${kTok(m.top.tok)} tokens` : "";
    const ref = vram.max_tokens
      ? `Biggest shot that ran on this GPU: ${kTok(vram.max_tokens)} tokens, peak ${vram.max_peak_gb} GB (${vram.runs} run(s) recorded)`
      : "No shot has run on this GPU yet: after the first one, this status compares every shot with what already ran here.";
    const say = { ok: "✓ Every shot is within what already ran on this GPU.",
      note: "A bit bigger than anything that ran here: it will probably fit (ComfyUI offloads weights), maybe slower.",
      warn: "⚠ Much bigger than anything that ran here: it may run out of memory. Lower Megapixels or Max seconds / shot, use head 5, or set Between shots = free memory (Run tab).",
      info: "" }[m.level];
    return [gpu, top, ref, say, "Size = generated frames (with the continuity head) × resolution; skipped shots are not counted."].filter(Boolean).join("\n");
  }
  function memPill() {
    const m = memory.value;
    if (!m.level) return null;
    const text = { ok: "🧠 memory ✓", note: `🧠 ${m.ratio.toFixed(2)}× biggest run`, warn: `🧠 ⚠ ${m.ratio.toFixed(1)}× biggest run · may OOM`,
      info: "🧠 no memory data yet" }[m.level];
    return h("span", { class: ["pill", { ok: "ok", warn: "warn" }[m.level] || ""], style: "cursor:pointer", title: memTip(m),
      onClick: () => { tab.value = "run"; refreshVram(); } }, text);
  }

  // ---- references
  // the last 10 references picked, remembered across workflows (per browser)
  const RECENT_KEY = "bfs.shotloop.recentRefs";
  const isColorValue = name => typeof name === "string" && /^#[0-9a-f]{6}$/i.test(name);
  const savedRecent = store.get(RECENT_KEY, []);
  const recent = ref((Array.isArray(savedRecent) ? savedRecent : []).filter(name => typeof name === "string" && !isColorValue(name)));
  if (recent.value.length !== (Array.isArray(savedRecent) ? savedRecent.length : 0)) store.set(RECENT_KEY, recent.value);
  const remember = name => {
    if (!name || typeof name !== "string" || isColorValue(name)) return;
    recent.value = [name, ...recent.value.filter(x => x !== name)].slice(0, 10);
    store.set(RECENT_KEY, recent.value);
  };
  // target: shot index or "global"; k: the picture's slot (0 = <Picture 1>). "" removes it: a global picture is taken
  // out of the list (the next ones move up), a shot's own picture falls back to the global one at that slot
  const refsOf = target => (target === "global" ? plan.global_refs : (meta(target).refs ||= []));
  const setRef = (target, k, name) => {
    if (isColorValue(name)) return; // colors belong to Colored Mark settings, never to image references
    const list = refsOf(target);
    if (name) { while (list.length < k) list.push(""); list[k] = name; }
    else if (target === "global" || k >= plan.global_refs.length) list.splice(k, 1);
    else list[k] = "";
    remember(name); save();
  };
  // pictures put in from slot k on (k = the list's end: added), never past 12
  const putRefs = (target, k, names) => {
    const list = refsOf(target);
    names.slice(0, Math.max(0, MAX_REFS - k)).forEach((name, j) => { while (list.length < k + j) list.push(""); list[k + j] = name; remember(name); });
    save();
  };
  const uploadRef = (target, k, many = false) => many
    ? pickFiles("image/*", names => putRefs(target, k, names))
    : pickFile("image/*", name => setRef(target, k, name));
  // a drop on slot k replaces it (more files go on the next slots); k = null (the box): added at the end. A recent
  // thumbnail dragged in carries its name, image files are uploaded
  const dropRefs = (target, k, e) => {
    const at = k ?? refsOf(target).length;
    const name = e.dataTransfer?.getData("text/bfs-ref");
    if (name) { putRefs(target, at, [name]); return; }
    const files = [...(e.dataTransfer?.files || [])].filter(f => f.type.startsWith("image/"));
    if (files.length) uploadAll(files, names => putRefs(target, at, names));
  };
  const clearRecent = () => { recent.value = []; store.set(RECENT_KEY, []); };
  // everything: the recent list and every reference this plan uses (global and per shot)
  const clearAllRefs = () => {
    if (!confirm("Remove every reference picture from this plan (global, every shot) and forget the recent list?")) return;
    clearRecent();
    plan.global_refs = [];
    plan.segs.forEach(m => { if (m) m.refs = []; });
    save();
  };
  const usedRefs = computed(() => {
    const set = new Set([...recent.value, ...plan.global_refs, ...plan.segs.flatMap(m => m?.refs || [])].filter(Boolean));
    return [...set].slice(0, 10);
  });

  // everything the views need
  const c = {
    api, plan, files, an, cuts, detectorUsed, size, busy, error, status, busySince, now, upPct, sel, zoom, hover, prog, tlEl,
    stats, people, maskPrev, showMasks, vlmSug, modal, segPeople, targetCrop, tab, copyOpts, COPY_FIELDS, vid, play, recent, clearRecent, clearAllRefs,
    n, range, setRange, maxLen, segs, allSegCount, active, pxPerFrame, tlWidth, filtersOn, usedRefs, checks, tour, memory, vram, refreshVram, cache, cacheOf, redo, combine,
    MODES, modeOf, modeName, viewUrl, save, meta, setMeta, setMode, setPlan, whoIn, castOf, included, personOf, statFor, skipWhy, refOf, promptOf, checksFor,
    refreshFiles, analyze, autoSplit, analyzeContent, findPeople, setCast, describeTarget, previewMask, setMask, setMaskCfg,
    openPoints, switchPointRegion, savePoints, savePointsAll, saveTrack, clearTrack, pointsTo, clearMask, copyFrom, analyseVLM, setVlmCfg,
    applySug, applyAllSug, setCastOpt, setGlobalMaskVideo, setFilter, pickFile, progress, setVideo, splitAt, mergeNext, removeCut, select, drag,
    frameAt, thumbFor, playShot, playAll, stop, seek, setRef, putRefs, uploadRef, dropRefs, pictures, describable, keptPictureDetails, describePictures, setPictureDetail, setPictureCfg,
    setMarkPicture, addMarkRegion, setMarkRegion, removeMarkRegion, setPictureColor,
    autoFor, writtenOf, lockedOf, seenOf, setAuto, setWritten, setLock, writePrompts, setLook, setLookNote, lookChangedOf, motionFailedOf, motionSaidOf,
    setLoraStrength, loraNodes,
  };

  return () => {
    const S = segs.value, N = n.value, fps = plan.fps;
    const warns = checks.value.filter(x => x.lvl === "warn").length;
    const guideUrl = new URL("./docs/BFSShotPlanner.md", import.meta.url).href;
    const header = h("div", { class: "hdr" }, [
      h("span", { class: "ttl" }, "🎬 Shot Planner"),
      an.value ? pill(`${active.value.length}/${S.length} shots · ${((range.value.hi - range.value.lo) / fps).toFixed(1)}s`
        + (range.value.lo > 0 || range.value.hi < N ? " (range)" : ""), "ok") : null,
      warns ? h("span", { class: "pill warn", style: "cursor:pointer", title: "open the checks (Run tab)", onClick: () => { tab.value = "run"; } }, `⚠ ${warns}`) : null,
      h("span", { class: "grow" }),
      h("label", { class: "langpick", title: t("Language") }, [
        h("span", { class: "hint" }, "🌐"),
        h("select", { value: uiLanguage.value, "aria-label": t("Language"), onChange: e => setUiLanguage(e.target.value) }, [
          rawH("option", { value: "en" }, "English"), rawH("option", { value: "pt" }, "Português"),
          rawH("option", { value: "es" }, "Español"), rawH("option", { value: "zh" }, "中文"),
        ]),
      ]),
      memPill(),
      pill({ queue: "queue loop", recursive: "shot by shot" }[plan.run] || "auto loop"),
      h("button", { title: t("Shot Planner tour"), onClick: () => { tour.value = 1; tab.value = "video"; } }, t("🧭 Tour")),
      h("button", { title: "Open the full guide (every setting explained, with examples)", onClick: () => showGuide(guideUrl) }, "📖 Guide"),
    ]);
    const counts = { shots: S.length || null, people: people.value.length || null };
    const tabs = h("div", { class: "tabs" }, TABS.map(([k, label]) => h("button", {
      class: ["tab", tab.value === k && "on"], disabled: k !== "video" && !an.value, onClick: () => { tab.value = k; } }, [
      label, counts[k] ? h("span", { class: "n" }, counts[k]) : null, k === "run" && warns ? h("span", { class: "dot", title: `${warns} warning(s)` }) : null,
    ])));
    const views = { video: videoTab, shots: shotsTab, people: peopleTab, prompts: promptsTab, run: runTab };
    const cur = an.value || tab.value === "video" ? tab.value : "video";
    return h("div", { class: "bsl root", ref: rootEl, tabindex: 0, onKeydown: onKey }, [
      header, tabs,
      busy.value ? busyBar(c, busy.value) : null,
      error.value ? h("div", { class: "err" }, [h("span", { class: "grow" }, error.value), h("button", { class: "ghost", onClick: () => { error.value = ""; } }, "✕")]) : null,
      an.value ? timelineCard(c) : null,
      views[cur](c),
      pointsModal(c),
      tourModal({ tour, tab }),
    ]);
  };
}

// A workflow saved before 1.113 keeps the old slots of these nodes (ComfyUI restores a node's saved slots): the
// planner's ref_image / ref_image_2 inputs are gone, the planner's and Unpack's ref_image / ref_image_2 outputs are now
// refs / ref_count, and what fed Repack's ref_image now feeds its refs input.
// Saved widget orders of the conditioning nodes (ComfyUI restores values by position): use_ref_2 (always second) left
// in 1.114 and the Advanced node's duet widgets in 1.113, so older values are put back by name
const OLD_ADVANCED_WIDGETS = ["guide_mode", "use_ref_2", "first_frame", "ref_image_size", "with_audio", "duet",
  "panel_position", "panel_size", "panel_noise", "rope_gap", "task", "instruction", "setting_ref", "inpaint", "mask_guide",
  "source_blur", "source_blur_strength", "source_blur_segmenter", "source_blur_effect", "mask_guide_look", "mask_ref_size"];
const ADVANCED_1113 = ["guide_mode", "use_ref_2", "first_frame", "ref_image_size", "with_audio", "setting_ref", "inpaint",
  "mask_guide", "source_blur", "source_blur_strength", "source_blur_segmenter", "source_blur_effect", "mask_guide_look", "mask_ref_size"];
const OLD_SIMPLE_WIDGETS = ["guide_mode", "use_ref_2", "ref_image_size", "with_audio", "inpaint", "source_blur",
  "source_blur_strength", "source_blur_segmenter", "source_blur_effect"];
const NO_BLUR_PICKERS = n => n !== "source_blur_segmenter" && n !== "source_blur_effect";   // added later
function oldWidgetNames(cls, v) {
  if (typeof v[1] !== "boolean") return null;          // already without use_ref_2
  if (cls === "BFSShotH3ConditioningSimple") return v.length >= 9 ? OLD_SIMPLE_WIDGETS : OLD_SIMPLE_WIDGETS.filter(NO_BLUR_PICKERS);
  if (["off", "canvas", "shifted RoPE"].includes(v[5]) && ["left", "right", "top", "bottom"].includes(v[6]))
    return v.length >= 21 ? OLD_ADVANCED_WIDGETS : OLD_ADVANCED_WIDGETS.filter(NO_BLUR_PICKERS);
  return v.length >= 14 ? ADVANCED_1113 : ADVANCED_1113.filter(NO_BLUR_PICKERS);
}
function upgradeConditioningWidgets(node, info) {
  const v = info?.widgets_values;
  const names = Array.isArray(v) && oldWidgetNames(node.comfyClass, v);
  if (!names) return;
  names.forEach((name, k) => { const w = node.widgets?.find(x => x.name === name); if (w && k < v.length) w.value = v[k]; });
  // widgets the saved workflow did not have got a shifted value: back to their default (a list's first choice)
  node.widgets?.forEach(w => {
    const choices = w.options?.values;
    if (!names.includes(w.name) && Array.isArray(choices) && !choices.includes(w.value)) w.value = w.options.default ?? choices[0];
  });
}

function upgradeLegacySlots(node, info) {
  const cls = node.comfyClass;
  if (cls === "BFSShotH3Conditioning" || cls === "BFSShotH3ConditioningSimple") {
    upgradeConditioningWidgets(node, info);
    // 1.115.9 appends MODEL routing to Simple; preserve all existing slot indices/links.
    if (cls === "BFSShotH3ConditioningSimple") {
      if (!node.inputs?.some(x => x.name === "model")) node.addInput("model", "MODEL");
      if (!node.outputs?.some(x => x.name === "model")) node.addOutput("model", "MODEL");
    }
    return;
  }
  // ref_image / ref_image_2 outputs at slots `at`, at+1 -> refs (list) / ref_count
  const listOutputs = at => {
    const a = node.outputs?.[at], b = node.outputs?.[at + 1];
    if (a?.name === "ref_image") Object.assign(a, { name: "refs", label: undefined, localized_name: "refs", shape: 6 });
    if (b?.name === "ref_image_2") { node.disconnectOutput(at + 1); Object.assign(b, { name: "ref_count", label: undefined, localized_name: "ref_count", type: "INT", shape: undefined }); }
  };
  if (cls === "BFSShotPlanner") {
    for (const name of ["ref_image", "ref_image_2"]) {
      const k = node.inputs?.findIndex(x => x.name === name) ?? -1;
      if (k >= 0) node.removeInput(k);
    }
    listOutputs(8);
  } else if (cls === "BFSShotUnpack") {
    listOutputs(1);
  } else if (cls === "BFSShotRepack") {
    // what fed ref_image now feeds refs; ref_image / ref_image_2 go away
    const at = name => node.inputs?.findIndex(x => x.name === name) ?? -1;
    for (const name of ["ref_image", "ref_image_2"]) {
      const k = at(name); if (k < 0) continue;
      const lid = node.inputs[k].link, l = lid == null ? null : (node.graph?.links?.get?.(lid) ?? node.graph?.links?.[lid]);
      const origin = l ? node.graph.getNodeById(l.origin_id) : null;
      node.removeInput(k);
      const to = at("refs");
      if (name === "ref_image" && origin && to >= 0 && node.inputs[to].link == null) origin.connect(l.origin_slot, node, to);
    }
  } else return;
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "BFSNodes.ShotPlanner",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!["BFSShotPlanner", "BFSShotUnpack", "BFSShotRepack", "BFSShotH3Conditioning", "BFSShotH3ConditioningSimple"].includes(nodeData.name)) return;
    const prev = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function (info) {
      const r = prev?.apply(this, arguments);
      upgradeLegacySlots(this, info);
      return r;
    };
  },
  async nodeCreated(node) {
    if (node.comfyClass !== "BFSShotPlanner") return;
    styles();
    const planWidget = node.widgets?.find(w => w.name === "plan");
    if (planWidget) {   // the JSON plan stays a widget (saved with the workflow) but is never shown, in both node renderers
      planWidget.type = "hidden"; planWidget.hidden = true; planWidget.computeSize = () => [0, -4];
      planWidget.options = { ...(planWidget.options || {}), hidden: true };
    }
    const host = document.createElement("div");
    // the panel is absolutely positioned inside the host and scrolls by itself, so switching tabs never resizes the
    // node (Vue nodes mode sizes widgets by their content); min-width keeps it from collapsing to its content width
    host.style.cssText = "position:relative;width:100%;height:100%;min-width:900px;min-height:640px";
    node.addDOMWidget("bfs_shot_planner", "div", host, { serialize: false, hideOnZoom: false });
    wheelToCanvas(host);   // the wheel zooms the canvas over the panel too, except on something that scrolls
    const handle = {};
    // the panel lives as long as its node: shut down when the node is removed (its listeners and timers with it),
    // since a workflow loaded again creates the node, and a panel, anew (shotloop/requeue.js)
    panelLife(node, () => {
      const panel = createApp({
        setup: () => Panel({
          getPlan: () => planWidget?.value ?? "{}",
          setPlan: v => { if (planWidget) planWidget.value = v; node.graph?.setDirtyCanvas(true); },
          expose: o => Object.assign(handle, o),
          vlmSource: () => vlmSourceOf(node),
          loraNodes: () => loraNodesIn(app, node),
          live: () => inWorkflow(app, node),
        }),
      });
      panel.mount(host);
      return () => { for (const k of Object.keys(handle)) delete handle[k]; panel.unmount(); };
    });
    if (planWidget) {
      planWidget.options = planWidget.options || {};
      planWidget.options.serialize = true;
      planWidget.serializeValue = () => planWidget.value;
    }
    const prev = node.onConfigure;
    node.onConfigure = function () {
      const r = prev?.apply(this, arguments);
      setTimeout(() => handle.reload?.(), 0);
      if (this.size[0] < MIN_W) this.setSize([MIN_W, Math.max(this.size[1], MIN_H)]);   // older workflows: too narrow
      return r;
    };
    node.size = [Math.max(node.size[0], DEFAULT_W), Math.max(node.size[1], MIN_H)];
  },
});
