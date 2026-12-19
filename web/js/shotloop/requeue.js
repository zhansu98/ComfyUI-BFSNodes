// The queue loop's hand-over to the next shot, and the life of a Shot Planner panel (1.133.1).
//
// When a shot is stored the server sends "bfs-shotloop-next", and the panel queues the workflow for the next shot.
// Every panel in the browser tab hears that message. ComfyUI creates the planner node again whenever a workflow is
// loaded (opening it, switching between workflow tabs, undo) and for every copy it makes of a node, and each time a
// panel was mounted that nothing ever shut down. A tab then held several panels and each one queued a job per stored
// shot (seven in the report: six surplus jobs per shot, each of which puts the whole video together again at the end).
//
// Three rules, each enough alone against the surplus jobs:
// - panelLife: a panel is shut down when its node is removed (and mounted again should the same node come back);
// - inWorkflow: a panel whose node is not in the workflow on screen queues nothing and answers no message. Some nodes
//   are never told that they are gone: a copy the frontend makes only to save it (convert to subgraph, unpack) is
//   never added and never removed, and older frontends (seen in 1.36.13; 1.55.18 does tell them) do not tell a node
//   inside a subgraph that the workflow was cleared. Those panels stay, silent; they are not shut down, as a panel
//   wrongly taken for one of them would stay blank;
// - queueNextOnce: one job per message, whoever hears it first.
// One job per MESSAGE: the server sends one per BFS Shot Join that stored a shot, so a workflow with two joins in the
// queue loop still gets two. Two browser tabs (or devices) on the same ComfyUI are two pages: each queues its own job.
// Run the checks: node tests/test_shot_requeue.mjs

const handled = new WeakSet();   // the messages a job was queued for (every panel gets the same event object)

// true when this panel took the message: its job is queued after `wait` ms, so the finished run has left the queue.
// `live`: a function that gives inWorkflow of the panel's node; only false holds a panel back, as "cannot be told"
// must not stop a run. It is asked again when the wait is over: the job that is queued is the workflow on screen
// then, so a panel whose node left the workflow in between (another workflow on screen, or the same one loaded again
// by an undo) queues nothing and says so in the browser's console: the message is used up, and that run waits for a
// click on Queue.
export const NOT_QUEUED = "[BFS Shot Planner] the next shot was not queued: the workflow left the screen or was loaded "
  + "again right after a shot was stored. Click Queue to go on from the stored shots.";

export function queueNextOnce(event, { plan, live, queue, wait = 300, timer = setTimeout, say = m => console.warn(m) } = {}) {
  const gone = () => typeof live === "function" && live() === false;
  if (gone()) return false;
  if (!plan || plan.run !== "queue" || !plan.auto_continue) return false;
  const known = event !== null && typeof event === "object";
  if (known && handled.has(event)) return false;
  if (known) handled.add(event);
  timer(() => { if (gone()) say(NOT_QUEUED); else queue(); }, wait);
  return true;
}

// Whether this very node object is in the workflow on screen: its root graph (app.rootGraph, and app.graph, which is
// the root graph too in the frontends looked at) and the subgraphs of the nodes in it. The node's own `graph` is not
// asked: a node left behind may keep pointing at the graph it was in. null: cannot be told (no graph could be read),
// which callers treat as "maybe".
export function inWorkflow(app, node) {
  try {
    const seen = new Set();
    let read = false, found = false;
    const visit = g => {
      if (!g || seen.has(g) || found) return;
      seen.add(g);
      const nodes = g.nodes ?? g._nodes;
      if (!nodes || typeof nodes[Symbol.iterator] !== "function") return;
      read = true;
      for (const n of nodes) {
        if (n === node) { found = true; return; }
        if (n?.subgraph) visit(n.subgraph);
        if (found) return;
      }
    };
    visit(app.rootGraph); visit(app.graph);
    return read ? found : null;
  } catch { return null; }
}

// The panel of a node: mount() mounts it and gives back what shuts it down. It is mounted now (ComfyUI adds the node
// to its graph right after creating it), shut down when the node is removed, before what the node did on removal
// (the frontend takes the widget's element away there), and mounted again if the same node is added again. A mount
// that throws there is reported and not thrown: the frontend is in the middle of adding the node.
export function panelLife(node, mount, report = e => console.error("[BFS Shot Planner] panel:", e)) {
  let off = null;
  const start = () => { if (!off) off = mount() || null; };
  const stop = () => {
    const f = off;
    off = null;
    if (!f) return;
    try { f(); } catch (e) { report(e); }
  };
  const removed = node.onRemoved, added = node.onAdded;
  node.onRemoved = function () { stop(); return removed?.apply(this, arguments); };
  node.onAdded = function () {
    const r = added?.apply(this, arguments);
    try { start(); } catch (e) { report(e); }
    return r;
  };
  start();
  return { stop, mounted: () => !!off };
}
