"use strict";
const $ = id => document.getElementById(id);
const text = (id, value) => { $(id).textContent = value; };
const ms = n => n == null ? "—" : Math.round(n) + " ms";
const make = (tag, value, cls) => {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (value != null) el.textContent = value;
  return el;
};
let online = false, selected, serial = 0, historyRows = [];
const live = new Set();

function controls() {
  $("run").disabled = !online || !!live.size;
  $("stop").hidden = !live.size;
  $("clear").disabled = !!live.size;
}
async function poll() {
  try {
    const response = await fetch("/health", {signal: AbortSignal.timeout(3000)});
    const state = await response.json();
    online = state.workers.length > 0;
    text("status", online ? "Live" : "No workers");
    text("route", state.policy.toUpperCase() + " queue  ·  " + state.routing + " routing");
    text("engine", state.engine);
    text("active", state.active + " / " + state.concurrency);
    text("queue", state.waiting);
    text("ready", state.workers.length);
    const names = state.models;
    if (JSON.stringify(names) !== JSON.stringify(Array.from($("model").options, o => o.value))) {
      $("model").replaceChildren(...names.map(n => make("option", n)));
    }
    $("workers").replaceChildren(...state.workers.map(w => {
      const box = make("div", null, "worker"), head = make("div", null, "row");
      head.append(make("b", w.port), make("span", w.active + " active · " + w.assigned + " assigned"));
      const meter = make("meter");
      meter.max = state.concurrency;
      meter.value = w.active;
      meter.setAttribute("aria-label", "Slots used by " + w.port);
      box.append(head, meter, make("p", w.model + " · " + ms(w.outstanding_ms) + " estimated work"));
      return box;
    }));
  } catch {
    online = false;
    text("status", "Disconnected");
    ["active","queue","ready"].forEach(k => text(k,"—"));
    $("workers").replaceChildren();
  }
  $("status").classList.toggle("live", online);
  controls();
  setTimeout(poll, live.size ? 400 : 2000);
}
function inspect(job) {
  selected = job;
  text("detail", job ? "#" + job.number + " · " + job.state : "Awaiting input");
  text("output", job ? job.answer || job.state : "Run a prompt to see the response stream here.");
  text("first", ms(job?.first));
  text("total", ms(job?.total));
  text("tokens", job?.tokens ?? "—");
  for (const item of historyRows) item.button.setAttribute("aria-pressed", String(item === job));
}
function draw(job) {
  job.button.replaceChildren();
  const row = make("div", null, "row");
  row.append(make("span", "#" + job.number + "   →   " + (job.worker ?? "Pending")),
             make("span", job.total == null ? job.state : ms(job.wait) + " queued · " + ms(job.total)));
  job.button.append(row);
  if (job.total && job.first != null) {
    const track = make("div", null, "track");
    for (const part of [job.wait, job.first-job.wait, job.total-job.first]) {
      const bar = make("i");
      bar.style.width = Math.max(0, part/job.total*100) + "%";
      track.append(bar);
    }
    job.button.append(track);
  }
  if (selected === job) inspect(job);
}
async function generate(job, body) {
  const start = performance.now();
  try {
    const response = await fetch("/api/generate", {method:"POST", headers:job.headers, body,
      signal:job.controller.signal});
    if (!response.ok) throw Error((await response.json()).error || "HTTP " + response.status);
    job.worker = response.headers.get("X-InferGrid-Worker");
    job.wait = Number(response.headers.get("X-InferGrid-Queue-Ns"))/1e6;
    job.state = "Streaming";
    draw(job);
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    for (;;) {
      const chunk = await reader.read();
      if (chunk.done) break;
      const lines = (buffer + chunk.value).split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        const event = JSON.parse(line);
        if (event.response) {
          job.first ??= performance.now()-start;
          job.answer += event.response;
          if (selected === job) text("output", job.answer);
        }
        if (event.done) {
          job.total = performance.now()-start;
          job.tokens = event.eval_count;
          job.state = event.done_reason === "length" ? "Token limit" : "Complete";
          return;
        }
      }
    }
    throw Error("Stream interrupted");
  } catch (err) {
    job.state = job.controller.signal.aborted ? "Cancelled" : err.message;
  } finally {
    live.delete(job);
    draw(job);
    controls();
  }
}
$("composer").onsubmit = event => {
  event.preventDefault();
  if (!online || live.size || !$("prompt").value.trim()) return;
  const body = JSON.stringify({prompt:$("prompt").value, model:$("model").value,
                               options:{num_predict:Number($("limit").value)}});
  for (let i=0; i<Number($("count").value); i++) {
    const job = {number:++serial, state:"Waiting", answer:"", button:make("button",null,"trace"),
      headers:{"Content-Type":"application/json","X-InferGrid-Request-Id":crypto.randomUUID().replaceAll("-","")},
      controller:new AbortController()};
    job.button.onclick = () => inspect(job);
    live.add(job);
    historyRows.unshift(job);
    if (historyRows.length > 20) historyRows.pop().button.remove();
    $("traces").prepend(job.button);
    inspect(job);
    draw(job);
    generate(job, body);
  }
  controls();
};
$("stop").onclick = () => {
  for (const job of live) {
    job.controller.abort();
    fetch("/api/cancel", {method:"POST", headers:job.headers, body:"{}"}).catch(() => {});
  }
};
$("clear").onclick = () => {
  historyRows = [];
  $("traces").replaceChildren();
  inspect(null);
};
$("prompt").onkeydown = e => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) $("composer").requestSubmit();
};
$("sample").onchange = e => {
  const example = ["","Explain prefill and decode using a simple analogy.",
    "Write a Python function that merges two sorted lists. Explain its time complexity.",
    "Summarize this incident in one sentence. Traffic tripled at noon. The queue filled. We added two workers and latency recovered in five minutes."][e.target.selectedIndex];
  if (example) $("prompt").value = example;
  e.target.selectedIndex = 0;
};
poll();
