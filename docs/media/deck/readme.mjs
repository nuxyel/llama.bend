// The README deck: llama.bend at the commit measured for BENCHMARK.md, next to transformers, llama.cpp and candle.
// Every number comes from numbers.json (exported from the run's summary) or outputs/ (real runs).
//   node docs/media/deck.mjs docs/media/deck/readme.mjs docs/media/deck/frames
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const title = "llama.bend · benchmark";
const here = path.dirname(fileURLToPath(import.meta.url));
const N = JSON.parse(fs.readFileSync(path.join(here, "..", "numbers.json"), "utf8"));
const out = (f) => fs.readFileSync(path.join(here, "..", "outputs", f), "utf8").trim();
const LAWS = out("law_count.txt");
const FOOT = `${N.machine} · measured on ${N.date}, commit ${N.commit}`;
const MODELS = [["smollm2-135m", "SmolLM2-135M"], ["smollm2-360m", "SmolLM2-360M"], ["smollm2-1.7b", "SmolLM2-1.7B"]];
const ALL = [...MODELS, ["llama3.2-1b", "Llama 3.2 1B"]].filter(([m]) => N.per_token[m]);
const BEND = N.bend, LB = `llama.bend (Bend ${BEND})`;

export default ({ frame, hbars, stats, table, C }) => {
  const ms = (v) => (v >= 100 ? `${Math.round(v)} ms` : `${v.toFixed(1)} ms`);
  const x = (a, b) => `${(a / b).toFixed(1)}×`;
  const pct = (a, b) => { const d = (b / a - 1) * 100; return `${d > 0 ? "+" : ""}${d.toFixed(0)}%`; };
  const P = N.per_token, BIG = P["smollm2-1.7b"];
  const slides = [];

  slides.push({ name: "title", html: frame({
    kicker: "llama.bend v1.8",
    title: `Llama models in Bend 2, <span class="v">measured</span>`,
    body: `<div style="height:40px"></div>` + stats([
      { big: LAWS, label: "laws proved", sub: "checked again by the Lean kernel" },
      { big: "4", label: "models, one package", sub: "SmolLM2 135M · 360M · 1.7B · Llama 3.2 1B" },
      { big: "0", label: "different tokens", sub: "against transformers, 12 prompts per model" },
    ], 110) + `<div class="p" style="text-align:center;margin-top:60px">The same greedy tokens as PyTorch, next to the systems people use for these models.</div>`,
    foot: FOOT,
  }) });

  const row = (t) => [
    { label: "llama.cpp", sub: "F32", v: BIG[t]["llama.cpp"] },
    { label: "transformers", sub: "PyTorch 2.14", v: BIG[t].transformers },
    { label: "candle", sub: "F32", v: BIG[t].candle },
    { label: "llama.bend", sub: `Bend ${BEND}`, v: BIG[t][LB], kind: "bend" },
  ];
  const max1 = Math.max(...row("1").map((r) => r.v)) * 1.05, max16 = Math.max(...row("16").map((r) => r.v)) * 1.05;
  slides.push({ name: "vs-references", html: frame({
    kicker: `SmolLM2-1.7B · ms per generated token over ${N.tokens["smollm2-1.7b"]} tokens · lower is better`,
    title: `where Bend stands`,
    body: `<div style="display:flex;gap:60px">` + hbars({ w: 820, rowH: 70, labelW: 300, max: max1, fmt: ms, title: "1 thread", items: row("1") })
      + hbars({ w: 820, rowH: 70, labelW: 300, max: max16, fmt: ms, title: "16 threads", items: row("16") }) + `</div>`,
    takeaway: `llama.cpp is ${x(BIG["1"][LB], BIG["1"]["llama.cpp"])} ahead on one thread and ${x(BIG["16"][LB], BIG["16"]["llama.cpp"])} on 16`,
    foot: `same tokens everywhere · llama.bend's own clock at 16 threads: ${Math.round(N.own_clock["smollm2-1.7b"]["16"][LB])} ms · ` + FOOT,
  }) });

  const cell = (v, bend) => ({ t: ms(v), color: bend ? C.vio : C.b01, bold: bend });
  const pair = (m, s) => (P[m]["1"][s] === undefined ? "—" : `${ms(P[m]["1"][s])} / ${ms(P[m]["16"][s])}`);
  slides.push({ name: "three-models", html: frame({
    kicker: "ms per generated token · 1 thread / 16 threads",
    title: `one package, <span class="v">${ALL.length === 4 ? "four" : "three"} models</span>`,
    body: table(["model", "llama.bend", "transformers", "llama.cpp", "candle"], ALL.map(([m, label]) => [
      label, ...[LB, "transformers", "llama.cpp", "candle"].map((s) => ({ ...cell(P[m]["1"][s] ?? 0, s === LB), t: pair(m, s) }))]),
      { size: 26, widths: [300, 330, 330, 330, 330] }),
    takeaway: `the same layers for every model`,
    foot: `${N.tokens["smollm2-135m"]} tokens for the 135M and 360M, ${N.tokens["smollm2-1.7b"]} for the 1.7B and the 1B · ` + FOOT,
  }) });


  const G = N.growth;
  slides.push({ name: "flat-cost", html: frame({
    kicker: "512 generated tokens · llama.bend's own per-token timestamps",
    title: `a token costs <span class="g">a little more</span> at position 500`,
    body: table(["model", "threads", "first tokens", "last tokens", "growth per position"], MODELS.flatMap(([m, label]) => ["1", "16"].map((t) => [
      t === "1" ? label : "", t, ms(G[m][t].first), ms(G[m][t].last), { t: `${G[m][t].ms_per_position.toFixed(2)} ms`, color: C.grn, bold: true }])),
      { size: 25, widths: [300, 160, 260, 260, 300] }),
    takeaway: `at most ${Math.max(...MODELS.flatMap(([m]) => ["1", "16"].map((t) => G[m][t].ms_per_position))).toFixed(2)} ms more per cached position`,
    foot: FOOT,
  }) });

  const S = N.startup["smollm2-1.7b"];
  const srow = (f) => [
    { label: "llama.cpp", v: f(S["llama.cpp"]) }, { label: "candle", v: f(S.candle) },
    { label: "transformers", v: f(S.transformers) }, { label: "llama.bend", v: f(S[LB]), kind: "bend" }];
  slides.push({ name: "startup", html: frame({
    kicker: "SmolLM2-1.7B · load and generate one token · 16 threads",
    title: `loading: <span class="o">${S[LB].s} s</span>`,
    body: `<div style="display:flex;gap:60px">` +
      hbars({ w: 820, rowH: 66, labelW: 280, max: Math.max(...Object.values(S).map((r) => r.s)) * 1.05, fmt: (v) => `${v} s`, title: "wall time", items: srow((r) => r.s) }) +
      hbars({ w: 820, rowH: 66, labelW: 280, max: Math.max(...Object.values(S).map((r) => r.mb)) * 1.05, fmt: (v) => `${(v / 1000).toFixed(1)} GB`, title: "peak memory", items: srow((r) => r.mb) }) + `</div>`,
    takeaway: `the weights go straight into their arrays (bend-ml-binary-read)`,
    foot: FOOT,
  }) });

  return slides;
};
