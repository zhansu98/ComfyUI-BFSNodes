// The Shot Planner panel's loraNodesIn and setLoraStrength (web/js/bfs_shot_loop.js): whether the workflow has a
// BFS Shot LoRA Strength node (for the check on a shot with its own LoRA strength), and what the panel stores.
// Run: node tests/test_lora_nodes.mjs   (no browser; the functions are lifted out of the panel file)
import fs from "node:fs";
import { fileURLToPath } from "node:url";
const src = fs.readFileSync(process.argv[2] ?? fileURLToPath(new URL("../web/js/bfs_shot_loop.js", import.meta.url)), "utf8");
const a = src.indexOf("function loraNodesIn"), b = src.indexOf("// the loader wired to this planner's vlm input");
if (a < 0 || b < a) { console.log("FAIL loraNodesIn not found before the vlm loader comment"); process.exit(1); }
const loraNodesIn = new Function(src.slice(a, b) + "; return loraNodesIn;")();
const check = (name, got, want) => { const ok = JSON.stringify(got) === JSON.stringify(want); console.log(ok ? "ok  " : "FAIL", name, ok ? "" : JSON.stringify(got)); if (!ok) process.exitCode = 1; };
const lora = (mode = 0, extra = {}) => ({ type: "BFSShotLoraStrength", comfyClass: "BFSShotLoraStrength", mode, ...extra });
const other = { type: "LoraLoaderModelOnly", comfyClass: "LoraLoaderModelOnly", mode: 0 };
const G = nodes => ({ nodes });
let g = G([other]);
check("none", loraNodesIn({ graph: g, rootGraph: g }, { graph: g }), 0);
g = G([other, lora()]);
check("one in the root graph", loraNodesIn({ graph: g, rootGraph: g }, { graph: g }), 1);
check("the same graph three times counts once", loraNodesIn({ graph: g, rootGraph: g }, { graph: g }), 1);
check("muted", loraNodesIn({ graph: G([lora(2)]) }, null), 0);
check("bypassed", loraNodesIn({ graph: G([lora(4)]) }, null), 0);
check("only the type is known", loraNodesIn({ graph: G([{ type: "BFSShotLoraStrength", mode: 0 }]) }, null), 1);
const sub = G([lora()]);
check("inside a subgraph", loraNodesIn({ rootGraph: G([other, { type: "uuid", mode: 0, subgraph: sub }]) }, null), 1);
check("inside a bypassed subgraph", loraNodesIn({ rootGraph: G([{ type: "uuid", mode: 4, subgraph: sub }]) }, null), 0);
const root = G([other]);
check("the planner's own graph (a subgraph being edited)", loraNodesIn({ rootGraph: root, graph: root }, { graph: sub }), 1);
check("a graph that keeps its nodes in _nodes", loraNodesIn({ graph: { _nodes: [lora(), lora()] } }, null), 2);
check("two", loraNodesIn({ graph: G([lora(), other, lora()]) }, null), 2);
check("no graph at all: unknown", loraNodesIn({}, null), -1);
check("a graph that throws: unknown", loraNodesIn({ get graph() { throw new Error("x"); } }, null), -1);
// the setter: empty or junk removes the key (a plan that does not use the feature never gets it), a number is kept
// in range with two decimals
const line = src.split("\n").find(l => l.trim().startsWith("const setLoraStrength = "));
if (!line) { console.log("FAIL setLoraStrength not found"); process.exit(1); }
const segs = [{}, { prompt: "x" }];
let saved = 0;
const setLoraStrength = new Function("meta", "save", line + "; return setLoraStrength;")(i => segs[i], () => { saved++; });
const set = v => { setLoraStrength(1, v); return JSON.stringify(segs[1]); };
check("a number", set("0.8"), '{"prompt":"x","lora_strength":0.8}');
check("two decimals", set("0.8349"), '{"prompt":"x","lora_strength":0.83}');
check("above the range", set(7), '{"prompt":"x","lora_strength":2}');
check("below the range", set(-3), '{"prompt":"x","lora_strength":0}');
check("zero is a value", set("0"), '{"prompt":"x","lora_strength":0}');
check("empty removes it", set(""), '{"prompt":"x"}');
set(1.25); check("junk removes it", set("abc"), '{"prompt":"x"}');
set(1.25); check("null removes it", set(null), '{"prompt":"x"}');
set(1.25); check("NaN removes it", set(NaN), '{"prompt":"x"}');
check("the other shot is untouched", JSON.stringify(segs[0]), "{}");
check("every change is saved", saved, 12);
// the editor's section, built with the real helpers of common.js (h, section, hint) and the vendored Vue (no DOM)
const { fileURLToPath: toPath, pathToFileURL } = await import("node:url");
const repo = toPath(new URL("..", import.meta.url));
const common = await import(pathToFileURL(repo + "web/js/shotloop/common.js").href);
const view = fs.readFileSync(repo + "web/js/shotloop/view_shots.js", "utf8");
const va = view.indexOf("  // this shot's own strength for one LoRA"), vb = view.indexOf("  const copy = section(\"Copy to other shots\"");
if (va < 0 || vb < va) { console.log("FAIL the editor's LoRA strength section was not found"); process.exit(1); }
const build = new Function("h", "section", "hint", "cur", "c", "i", view.slice(va, vb) + "; return lora;");
const flat = v => v == null ? [] : typeof v === "string" || typeof v === "number" ? [String(v)] : Array.isArray(v) ? v.flatMap(flat)
  : [...(v.props ? [v.props.title, v.props.placeholder].filter(Boolean) : []), ...flat(v.children)];
const find = (v, type) => v == null || typeof v !== "object" ? [] : Array.isArray(v) ? v.flatMap(x => find(x, type))
  : [...(v.type === type ? [v] : []), ...find(v.children, type)];
const calls = [];
const panel = n => ({ setLoraStrength: (i, v) => calls.push([i, v]), loraNodes: { value: n } });
const editor = (value, nodes) => {
  const v = build(common.h, common.section, common.hint, { lora_strength: value }, panel(nodes), 3);
  const input = find(v, "input")[0], button = find(v, "button")[0];
  return { v, input, button, open: v.props.open, value: input.props.value, disabled: button.props.disabled,
           warned: /No BFS Shot LoRA Strength node/.test(flat(v).join(" | ")) };
};
let e = editor(null, 1);
check("not set: empty, closed, nothing to clear, no warning", [e.value, e.open, e.disabled, e.warned], ["", false, true, false]);
e = editor(0.8, 1);
check("set: shown, open, can be cleared", [e.value, e.open, e.disabled, e.warned], [0.8, true, false, false]);
e = editor(0, 1);
check("0 is a value: shown, open, can be cleared", [e.value, e.open, e.disabled], [0, true, false]);
check("a value and no node: the warning", editor(0.8, 0).warned, true);
check("a value and an unknown count: no warning", editor(0.8, -1).warned, false);
check("no value and no node: no warning", editor(null, 0).warned, false);
e = editor(0.8, 1); e.input.props.onChange({ target: { value: "1.2" } }); e.button.props.onClick();
check("the input and the button call the setter for this shot", calls, [[3, "1.2"], [3, ""]]);
// every text of the section, the badge and the check has its pt / es / zh translation
const texts = [...view.slice(va, vb).matchAll(/"((?:[^"\\\n]|\\.)*)"/g)].map(m => JSON.parse('"' + m[1] + '"')).filter(s => s.length >= 12 && !/^display:|^width:/.test(s));
texts.push(view.match(/"(LoRA strength for this shot only[^"]*)"/)[1], src.match(/add\("warn", "(has its own LoRA strength[^"]*)"\)/)[1],
  "LoRA strength", "the loader's", "✕ use the loader's");
for (const lang of ["pt", "es", "zh"]) {
  common.uiLanguage.value = lang;
  check(lang + ": every text is translated", texts.filter(s => common.t(s) === s), []);
}
common.uiLanguage.value = "en";
check("the texts found", texts.length >= 8, true);
if (!process.exitCode) console.log("all ok");
