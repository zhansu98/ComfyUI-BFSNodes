// The Shot Planner panel's hand-over to the next shot in the queue loop (web/js/shotloop/requeue.js): one job per
// stored shot however many panels listen, no job from a panel whose node left the workflow, and a panel that is shut
// down with its node. Run: node tests/test_shot_requeue.mjs   (no browser; mock nodes, graphs and events)
import { queueNextOnce, inWorkflow, panelLife, NOT_QUEUED } from "../web/js/shotloop/requeue.js";

const check = (name, got, want) => {
  const ok = JSON.stringify(got) === JSON.stringify(want);
  console.log(ok ? "ok  " : "FAIL", name, ok ? "" : `got ${JSON.stringify(got)} want ${JSON.stringify(want)}`);
  if (!ok) process.exitCode = 1;
};
const LOOP = { run: "queue", auto_continue: true };
// a timer that runs at once and records the delay it was asked for
const timers = () => { const delays = []; return { delays, timer: (fn, ms) => { delays.push(ms); fn(); } }; };
const panel = (plan = LOOP, live = true) => {
  const p = { jobs: 0, plan, live };
  p.next = (event, t = timers()) => queueNextOnce(event, { plan: p.plan, live: () => p.live, queue: () => { p.jobs++; }, timer: t.timer });
  return p;
};
const total = panels => panels.reduce((n, p) => n + p.jobs, 0);

// ---- 1 one job per stored shot, however many panels hear of it (seven piled up in the tab of the report)
let panels = Array.from({ length: 7 }, () => panel());
let event = { detail: { run_id: "r", done: 31, count: 53 } };
check("seven panels, one event: who queued", panels.map(p => p.next(event)), [true, false, false, false, false, false, false]);
check("seven panels, one event: one job", total(panels), 1);
check("the same event once more: still one job", (panels.forEach(p => p.next(event)), total(panels)), 1);
event = { detail: { run_id: "r", done: 32, count: 53 } };
check("the next shot's event: one job more", (panels.forEach(p => p.next(event)), total(panels)), 2);
// two events with equal content are two stored shots (a shot made again leaves `done` as it was)
const twin = () => ({ detail: { run_id: "r", done: 40, count: 53 } });
panels = [panel(), panel()];
panels.forEach(p => p.next(twin())); panels.forEach(p => p.next(twin()));
check("equal content, four events: four jobs", total(panels), 4);

// ---- 2 a panel that does not run the queue loop neither queues nor uses the event up
event = { detail: {} };
panels = [panel({ run: "recursive", auto_continue: true }), panel({ run: "queue", auto_continue: false }), panel(), panel()];
check("only the first queue-loop panel queues", panels.map(p => p.next(event)), [false, false, true, false]);
check("auto loop", panel({ run: "auto", auto_continue: true }).next({ detail: {} }), false);
check("no plan", queueNextOnce({ detail: {} }, { plan: null, live: () => true, queue: () => { throw new Error("queued"); } }), false);

// ---- 3 a panel whose node is not in the workflow never queues and leaves the event to a live one
event = { detail: {} };
panels = [panel(LOOP, false), panel(LOOP, false), panel(LOOP, true)];
check("gone, gone, live", panels.map(p => p.next(event)), [false, false, true]);
check("when it cannot be told (null) the panel queues", panel(LOOP, null).next({ detail: {} }), true);
check("live left out: queues", queueNextOnce({ detail: {} }, { plan: LOOP, queue: () => {}, timer: fn => fn() }), true);
event = { detail: {} };
panels = [panel(LOOP, null), panel(LOOP, null), panel(LOOP, null)];
check("three that cannot tell: one job", (panels.forEach(p => p.next(event)), total(panels)), 1);

// ---- 4 the job is queued a moment later (the finished run leaves the queue first), through the given timer
let t = timers();
panel().next({ detail: {} }, t);
check("300 ms", t.delays, [300]);
let held = null;
const late = panel();
check("queued: true before the timer fires", queueNextOnce({ detail: {} }, { plan: LOOP, live: () => true, queue: () => { late.jobs++; }, timer: fn => { held = fn; } }), true);
check("not queued before the timer fires", late.jobs, 0);
held();
check("queued when it fires", late.jobs, 1);
// the workflow left the screen during the wait: what is on screen now is another workflow, and it is not queued
const left = panel();
const told = [];
check("live when the message came", queueNextOnce({ detail: {} }, { plan: LOOP, live: () => left.live, queue: () => { left.jobs++; }, timer: fn => { held = fn; }, say: m => told.push(m) }), true);
check("nothing said while waiting", told, []);
left.live = false; held();
check("gone when the wait was over: no job, and the console says so", [left.jobs, told], [0, [NOT_QUEUED]]);
check("what it says", /next shot was not queued.*Click Queue to go on from the stored shots\.$/.test(NOT_QUEUED), true);
left.live = null; held();
check("cannot be told when the wait was over: the job, nothing more said", [left.jobs, told.length], [1, 1]);
// `live` is a function; anything else is not asked (a value would be stale by the time the wait is over)
check("a live that is no function: queues", queueNextOnce({ detail: {} }, { plan: LOOP, live: false, queue: () => {}, timer: fn => fn() }), true);
// an event that is no object cannot be told from the next one: it is not dropped
check("no event object: queues", panel().next(undefined), true);

// ---- 5 inWorkflow: is this very node in the workflow on screen (root graph, graph on screen, their subgraphs)
const node = (id, extra = {}) => ({ id, ...extra });
const G = (nodes, key = "nodes") => ({ [key]: nodes });
let planner = node(7);
let root = G([node(1), planner]);
check("in the root graph", inWorkflow({ rootGraph: root, graph: root }, planner), true);
check("only app.graph is known", inWorkflow({ graph: root }, planner), true);
check("a graph that keeps its nodes in _nodes", inWorkflow({ graph: G([planner], "_nodes") }, planner), true);
const inner = G([planner]);
root = G([node(1), node(2, { subgraph: G([node(3, { subgraph: inner })]) })]);
check("inside a subgraph of a subgraph", inWorkflow({ rootGraph: root, graph: inner }, planner), true);
check("the workflow was loaded again: another node has its id", inWorkflow({ rootGraph: G([node(1), node(7)]) }, planner), false);
check("a copy that was never added (its own graph is not looked at)", inWorkflow({ rootGraph: G([node(1)]) }, node(7, { graph: G([planner]) })), false);
const stale = node(7); stale.graph = G([stale]);
check("left behind in a subgraph that is gone", inWorkflow({ rootGraph: G([node(1)]), graph: G([node(1)]) }, stale), false);
check("an empty workflow", inWorkflow({ rootGraph: G([]) }, planner), false);
check("no graph at all: cannot be told", inWorkflow({}, planner), null);
check("no app: cannot be told", inWorkflow(null, planner), null);
check("a graph that throws: cannot be told", inWorkflow({ get rootGraph() { throw new Error("x"); } }, planner), null);
check("a graph without a node list: cannot be told", inWorkflow({ rootGraph: {} }, planner), null);
const loopA = G([]), loopB = G([node(9, { subgraph: loopA })]); loopA.nodes.push(node(10, { subgraph: loopB }), planner);
check("subgraphs that hold each other", inWorkflow({ rootGraph: loopB }, planner), true);
check("holes in the node list", inWorkflow({ rootGraph: G([null, undefined, planner]) }, planner), true);

// ---- 6 panelLife: the panel is mounted with its node and shut down when the node is removed
const life = (n = {}) => {
  const log = [];
  let k = 0;
  const l = panelLife(n, () => { const id = ++k; log.push(`mount ${id}`); return () => log.push(`unmount ${id}`); });
  return { n, log, l };
};
let x = life();
check("mounted when the node is created", [x.log, x.l.mounted()], [["mount 1"], true]);
x.n.onAdded();
check("added to the graph: not mounted twice", x.log, ["mount 1"]);
x.n.onRemoved();
check("removed: shut down", [x.log, x.l.mounted()], [["mount 1", "unmount 1"], false]);
x.n.onRemoved();
check("removed twice: shut down once", x.log, ["mount 1", "unmount 1"]);
x.n.onAdded();
check("the same node added again: mounted again", [x.log, x.l.mounted()], [["mount 1", "unmount 1", "mount 2"], true]);
x.l.stop(); x.l.stop();
check("stop: shut down once", x.log, ["mount 1", "unmount 1", "mount 2", "unmount 2"]);
x.n.onAdded();
check("added after stop: mounted again", x.log.at(-1), "mount 3");
// what the node already did on removal / on being added still happens, with its `this` and arguments
const calls = [];
const own = { onRemoved(...a) { calls.push(["removed", this === own, a]); return "r"; }, onAdded(...a) { calls.push(["added", this === own, a]); return "a"; } };
x = life(own);
check("the node's own onAdded", [own.onAdded("g"), calls.at(-1)], ["a", ["added", true, ["g"]]]);
check("the node's own onRemoved", [own.onRemoved(1, 2), calls.at(-1)], ["r", ["removed", true, [1, 2]]]);
check("shut down on the node's own onRemoved too", x.log, ["mount 1", "unmount 1"]);
// the order: the panel first, then what the node did on removal (the frontend takes the widget's element away there)
const order = [];
const ordered = { onRemoved() { order.push("the node's own"); } };
panelLife(ordered, () => { order.push("mount"); return () => order.push("unmount"); });
ordered.onRemoved();
check("the panel is shut down before the node's own onRemoved", order, ["mount", "unmount", "the node's own"]);
// a shut-down that throws must not keep the node from being removed (the frontend removes the widget after it)
const errors = [];
const bad = { onRemoved() { calls.push(["bad removed"]); } };
const lb = panelLife(bad, () => () => { throw new Error("boom"); }, e => errors.push(e.message));
bad.onRemoved();
check("a throwing shut-down: reported, the node's own onRemoved still runs", [errors, calls.at(-1), lb.mounted()], [["boom"], ["bad removed"], false]);
// a mount that gives nothing back counts as not mounted, and is tried again when the node is added
let tries = 0;
const none = {};
const ln = panelLife(none, () => { tries++; return tries < 2 ? null : () => {}; });
check("mount gave nothing", [tries, ln.mounted()], [1, false]);
none.onAdded();
check("tried again when added", [tries, ln.mounted()], [2, true]);

// a mount that throws while the node is being added is reported, not thrown into the frontend's add; at creation it
// is thrown (the frontend reports an extension's error there)
let fail = false;
const said = [];
const shaky = { onAdded() { return "own"; } };
const ls = panelLife(shaky, () => { if (fail) throw new Error("no mount"); return () => {}; }, e => said.push(e.message));
ls.stop(); fail = true;
check("a throwing mount on add: the node's own result, reported", [shaky.onAdded(), said, ls.mounted()], ["own", ["no mount"], false]);
fail = false; shaky.onAdded();
check("mounted the next time", ls.mounted(), true);
let thrown = "";
try { panelLife({}, () => { throw new Error("at creation"); }, () => {}); } catch (e) { thrown = e.message; }
check("a throwing mount at creation: thrown", thrown, "at creation");

if (!process.exitCode) console.log("all ok");
