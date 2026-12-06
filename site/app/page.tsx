import type { ReactNode } from "react";
import EngineIllustration from "../components/engine-illustration";
import SiteHeader from "../components/site-header";

function Label({ children, light = false }: { children: ReactNode; light?: boolean }) {
  return <p className={`mb-5 flex items-center gap-2 font-mono text-[10px] uppercase tracking-[.14em] ${light ? "text-white/55" : "text-black/55"}`}><span className="h-1.5 w-1.5 rounded-full bg-orange-500" />{children}</p>;
}

function SectionIntro({ label, title, copy, light = false }: { label: string; title: ReactNode; copy: string; light?: boolean }) {
  return <div className="mb-12 grid gap-7 md:mb-16 md:grid-cols-[1.3fr_.7fr] md:items-end md:gap-16">
    <div><Label light={light}>{label}</Label><h2 className="max-w-4xl text-[clamp(42px,6.3vw,82px)] font-medium leading-[.98] tracking-[-.075em]">{title}</h2></div>
    <p className={`max-w-[420px] text-sm leading-7 md:justify-self-end md:text-[15px] md:leading-8 ${light ? "text-white/60" : "text-black/60"}`}>{copy}</p>
  </div>;
}

const stages = [
  { number: "01", title: "A request arrives", copy: "Tokenize the prompt, apply sampling settings, and create state for this generation.", art: "request" },
  { number: "02", title: "The scheduler admits it", copy: "Queue work until the active batch has room and the KV cache can allocate blocks.", art: "schedule" },
  { number: "03", title: "The model decodes", copy: "Prefill the prompt, then generate one next token for each active sequence per step.", art: "decode" },
];

function StageArt({ kind }: { kind: string }) {
  if (kind === "request") return <svg viewBox="0 0 260 150" className="h-full w-full" aria-hidden="true"><path d="M35 43h82v42H35zM91 65h70v42H91zM151 87h72v34h-72z" fill="none" stroke="currentColor"/><path d="M46 53h40m-40 10h58m-58 10h30m67 1h36m-36 10h50" stroke="currentColor" strokeWidth="1"/><circle cx="207" cy="103" r="5" fill="#f97316"/><path d="M117 64l11 8-11 8" fill="none" stroke="#f97316"/></svg>;
  if (kind === "schedule") return <svg viewBox="0 0 260 150" className="h-full w-full" aria-hidden="true"><path d="M36 37h188v77H36z" fill="none" stroke="currentColor"/><path d="M36 61h188M97 61v53m63-53v53" stroke="currentColor"/><rect x="49" y="74" width="34" height="26" fill="#f97316" fillOpacity=".15" stroke="#f97316"/><rect x="109" y="74" width="40" height="26" fill="none" stroke="currentColor"/><rect x="174" y="74" width="36" height="26" fill="none" stroke="currentColor" strokeDasharray="3 3"/><text x="55" y="55" fill="currentColor" fontSize="7" fontFamily="monospace">WAITING</text><text x="111" y="55" fill="currentColor" fontSize="7" fontFamily="monospace">RUNNING</text><text x="180" y="55" fill="currentColor" fontSize="7" fontFamily="monospace">FREE</text></svg>;
  return <svg viewBox="0 0 260 150" className="h-full w-full" aria-hidden="true"><path d="M36 47h188M36 75h188M36 103h188" stroke="currentColor" strokeDasharray="2 4"/><g fill="none" stroke="currentColor"><rect x="55" y="32" width="37" height="30"/><rect x="103" y="32" width="37" height="30"/><rect x="151" y="32" width="37" height="30"/><rect x="55" y="66" width="37" height="30"/><rect x="103" y="66" width="37" height="30"/><rect x="151" y="66" width="37" height="30"/></g><rect x="103" y="66" width="37" height="30" fill="#f97316" fillOpacity=".2" stroke="#f97316"/><path d="M194 80h29m-8-7 8 7-8 7" stroke="#f97316"/><text x="55" y="119" fill="currentColor" fontSize="7" fontFamily="monospace">PAGED KV STATE</text></svg>;
}

export default function Home() {
  return <>
    <SiteHeader />
    <main id="top">
      <section className="relative h-[min(78svh,760px)] min-h-[510px] overflow-hidden bg-[#b7c2b8]" aria-label="Illustration of an LLM inference engine">
        <EngineIllustration />
        <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_50%_40%,transparent_20%,rgba(21,28,25,.22)_100%)]" />
        <div className="absolute bottom-6 left-5 flex items-center gap-2 rounded-full border border-white/35 bg-white/55 px-3 py-2 font-mono text-[9px] tracking-[.12em] text-black/65 backdrop-blur-sm md:bottom-8 md:left-8">
          <span className="h-1.5 w-1.5 rounded-full bg-orange-500" />A SMALL INFERENCE ENGINE, BUILT FROM THE INSIDE OUT
        </div>
        <span className="absolute bottom-8 right-8 hidden font-mono text-[9px] tracking-[.12em] text-black/55 md:block">REQUEST → KV CACHE → TOKEN</span>
      </section>

      <section className="bg-[#f7f7f5] px-5 py-14 text-[#111217] md:px-[5vw] md:py-20">
        <div className="grid gap-9 md:grid-cols-[1.45fr_.55fr] md:items-end md:gap-12">
          <div><Label>VLLLM / LLM INFERENCE</Label><h1 className="max-w-[900px] text-[clamp(58px,9.2vw,126px)] font-normal leading-[.88] tracking-[-.09em]">Prompts in.<br />Tokens out.</h1></div>
          <div className="max-w-[410px] pb-1 md:justify-self-end">
            <p className="mb-6 text-sm leading-7 text-black/65 md:text-[15px] md:leading-8">A focused inference engine for serving language models: schedule requests together, manage KV memory in pages, and stream generated tokens back.</p>
            <div className="flex flex-wrap items-center gap-3">
              <a href="#how-it-works" className="inline-flex min-h-12 items-center gap-8 rounded-md bg-[#111217] px-5 text-[10px] font-semibold tracking-[.1em] text-white transition hover:-translate-y-0.5">SEE HOW IT WORKS <span>↘</span></a>
              <a href="https://github.com/dne-labs/vlllm" target="_blank" rel="noreferrer" className="px-3 py-3 text-[10px] font-semibold tracking-[.08em] text-black/75 hover:text-black">VIEW SOURCE ↗</a>
            </div>
          </div>
        </div>
        <div className="mt-12 flex flex-wrap gap-x-10 gap-y-3 border-t border-black/15 pt-4 font-mono text-[9px] uppercase tracking-[.1em] text-black/50"><span>PyTorch runtime</span><span>Continuous batching</span><span>Paged KV cache</span><span>Single GPU target</span></div>
      </section>

      <section id="how-it-works" className="relative bg-[#111214] px-5 py-20 text-[#f5f5f2] md:px-[5vw] md:py-32">
        <div className="torn-edge" aria-hidden="true" />
        <SectionIntro label="How it works" title={<>One request in.<br />One streamed answer out.</>} copy="vlllm connects request state, scheduling, model execution, and KV-cache allocation in one runtime flow." light />
        <div className="grid gap-3 md:grid-cols-3 md:gap-5">
          {stages.map(stage => <article key={stage.number} className="group border border-white/10 bg-[#f1f2f4] p-4 text-[#111217] md:p-5">
            <div className="mb-4 flex items-center justify-between font-mono text-[9px] tracking-[.12em] text-black/50"><span>{stage.number} / ENGINE STEP</span><span className="text-orange-600">●</span></div>
            <div className="aspect-[1.72] overflow-hidden bg-[#e7e9ed] p-4 text-black/55 transition group-hover:text-black/75"><StageArt kind={stage.art} /></div>
            <h3 className="mb-2 mt-5 text-[21px] font-medium tracking-[-.05em]">{stage.title}</h3><p className="max-w-[300px] text-xs leading-6 text-black/60">{stage.copy}</p>
          </article>)}
        </div>
        <p className="mt-5 font-mono text-[9px] uppercase tracking-[.1em] text-white/40">Reference flow · implementation status described in the repository</p>
      </section>

      <section id="kv-cache" className="bg-[#f7f7f5] px-5 py-20 text-[#111217] md:px-[5vw] md:py-32">
        <SectionIntro label="Paged KV cache" title={<>Keep the state.<br />Lose the waste.</>} copy="Each request grows its own token history. Fixed-size GPU blocks let the engine allocate that state incrementally and release it when generation ends." />
        <div className="grid gap-10 md:grid-cols-[.85fr_1.15fr] md:items-center md:gap-16">
          <div className="max-w-[450px]"><p className="text-sm leading-7 text-black/65">The block manager maps logical token positions to physical cache pages. Requests can share GPU capacity without reserving one long, contiguous chunk per sequence.</p>
            <div className="mt-7 space-y-3 border-t border-black/15 pt-4 text-xs">
              <p className="flex items-center gap-3"><span className="h-2 w-2 bg-orange-500" />Allocate pages as tokens arrive</p>
              <p className="flex items-center gap-3"><span className="h-2 w-2 bg-black/30" />Track pages per active request</p>
              <p className="flex items-center gap-3"><span className="h-2 w-2 border border-black/35" />Return pages when a request ends</p>
            </div>
          </div>
          <div className="border border-black/15 bg-white p-4 md:p-7">
            <div className="mb-5 flex items-center justify-between font-mono text-[9px] uppercase tracking-[.1em] text-black/45"><span>Logical tokens → physical blocks</span><span>Illustrative</span></div>
            <div className="space-y-5">
              {[{name:"REQ 01", tokens:["0–15","16–31","32–47"], blocks:["B-08","B-02","B-11"]},{name:"REQ 02",tokens:["0–15","16–31","—"],blocks:["B-01","B-06","FREE"]}].map(row=><div key={row.name} className="grid grid-cols-[52px_1fr] items-center gap-x-3 gap-y-2 md:grid-cols-[70px_1fr_20px_1fr] md:gap-3">
                <span className="font-mono text-[9px] text-black/55">{row.name}</span><div className="grid grid-cols-3 gap-1">{row.tokens.map((token,i)=><span key={i} className="grid h-9 place-items-center border border-black/15 font-mono text-[8px] text-black/60">{token}</span>)}</div>
                <span className="hidden text-center text-orange-600 md:block">→</span><div className="col-start-2 grid grid-cols-3 gap-1 md:col-start-auto">{row.blocks.map((block,i)=><span key={i} className={`grid h-9 place-items-center border font-mono text-[8px] ${block==="FREE"?"border-dashed border-black/20 text-black/35":i===0?"border-orange-500/70 bg-orange-500/10 text-orange-800":"border-black/15 bg-[#f5f5f2] text-black/65"}`}>{block}</span>)}</div>
              </div>)}
            </div>
            <div className="mt-5 flex justify-between border-t border-black/10 pt-3 font-mono text-[8px] uppercase tracking-[.08em] text-black/40"><span>Per-request block table</span><span>Cache capacity</span></div>
          </div>
        </div>
        <p className="mt-8 border-l-2 border-orange-500 pl-4 text-xs leading-6 text-black/55">The current attention path is a PyTorch reference implementation; fused GPU kernels and hardware performance numbers are future work.</p>
      </section>

      <section id="runtime" className="relative bg-[#111214] px-5 py-20 text-[#f5f5f2] md:px-[5vw] md:py-32">
        <SectionIntro label="Inside the runtime" title={<>A shared step for<br />every active request.</>} copy="Continuous batching keeps the model working on a changing set of requests. New prompts can enter as finished generations leave." light />
        <div className="overflow-hidden border border-white/15 bg-[#191a1e]">
          <div className="flex h-11 items-center justify-between border-b border-white/10 px-4 font-mono text-[9px] uppercase tracking-[.1em] text-white/55"><span>vlllm / scheduler</span><span className="flex items-center gap-2"><i className="h-1.5 w-1.5 rounded-full bg-orange-500" />RUNNING</span></div>
          <div className="grid md:grid-cols-[.7fr_1.3fr]">
            <div className="border-b border-white/10 p-5 md:border-b-0 md:border-r">
              <p className="mb-4 font-mono text-[9px] uppercase tracking-[.1em] text-white/40">Waiting queue</p>
              {["req_104 · 128 prompt tokens","req_105 · 42 prompt tokens","req_106 · 256 prompt tokens"].map((item,i)=><div key={item} className="mb-2 flex items-center justify-between border border-white/10 px-3 py-3 font-mono text-[9px] text-white/70"><span>{item}</span><span className="text-white/35">#{i+1}</span></div>)}
            </div>
            <div className="p-5">
              <div className="mb-4 flex items-center justify-between"><p className="font-mono text-[9px] uppercase tracking-[.1em] text-white/40">Active decode batch</p><span className="font-mono text-[9px] text-orange-400">3 / 8 SEQUENCES</span></div>
              <div className="grid grid-cols-3 gap-2">{["req_101","req_102","req_103"].map((req,i)=><div key={req} className="border border-white/15 p-3"><p className="mb-5 font-mono text-[9px] text-white/45">{req}</p><div className="flex h-10 items-end gap-1">{Array.from({length:9},(_,j)=><i key={j} className={`flex-1 ${j < 4+i ? "bg-orange-500/80" : "bg-white/10"}`} style={{height:`${25+((j*13+i*19)%70)}%`}} />)}</div><p className="mt-3 font-mono text-[8px] text-white/40">TOKEN {317+i*24} · DECODING</p></div>)}</div>
            </div>
          </div>
          <div className="flex flex-wrap gap-x-8 gap-y-2 border-t border-white/10 px-5 py-3 font-mono text-[8px] uppercase tracking-[.08em] text-white/40"><span>Schedule</span><span>Prefill</span><span>Decode</span><span>Stream</span><span>Release KV blocks</span></div>
        </div>
        <p className="mt-5 max-w-2xl text-xs leading-6 text-white/45">Illustrative scheduler view. Concurrency, latency, and throughput depend on model, GPU, sequence lengths, and runtime validation.</p>
      </section>

      <section id="roadmap" className="bg-[#f7f7f5] px-5 py-20 text-[#111217] md:px-[5vw] md:py-32">
        <SectionIntro label="What comes next" title={<>Prove it. Profile it.<br />Then make it faster.</>} copy="The next work is grounded in correctness and measurements on real target hardware." />
        <div className="grid border-y border-black/15 md:grid-cols-3">
          {[["01","Correctness","Compare outputs against a reference model. Verify cache allocation, release, and request isolation.","NEXT"],["02","GPU profiling","Record prefill, decode, memory use, and latency under reproducible workloads.","PLANNED"],["03","Targeted kernels","Use benchmark results to guide fused attention, quantization, and other optimizations.","PLANNED"]].map(([num,title,copy,status],i)=><article key={num} className={`py-6 ${i?"border-t border-black/15 md:border-t-0 md:border-l md:pl-7 md:pr-5":"md:pr-7"}`}><span className="font-mono text-[10px] text-black/45">{num}</span><h3 className="mb-3 mt-8 text-2xl tracking-[-.05em]">{title}</h3><p className="max-w-[300px] text-xs leading-6 text-black/60">{copy}</p><span className="mt-6 inline-flex items-center gap-2 font-mono text-[8px] tracking-[.1em] text-black/50"><i className={`h-1.5 w-1.5 rounded-full ${i?"bg-black/25":"bg-orange-500"}`} />{status}</span></article>)}
        </div>
      </section>
      <footer className="bg-[#111214] px-5 py-10 text-white md:px-[5vw]">
        <div className="flex flex-col gap-8 border-b border-white/15 pb-9 md:flex-row md:items-end md:justify-between"><div><Label light>The engine is the product</Label><h2 className="text-[clamp(40px,6vw,76px)] leading-none tracking-[-.07em]">From prompt to token.</h2></div><a href="https://github.com/dne-labs/vlllm" target="_blank" rel="noreferrer" className="inline-flex min-h-11 items-center gap-5 self-start rounded-md bg-white px-4 text-[10px] font-semibold tracking-[.1em] text-black md:self-auto">EXPLORE THE CODE <span>↗</span></a></div>
        <div className="flex flex-col gap-2 pt-5 font-mono text-[9px] uppercase tracking-[.1em] text-white/40 sm:flex-row sm:justify-between"><span>vlllm · LLM inference engine</span><span>Built to make GPU memory count</span></div>
      </footer>
    </main>
  </>;
}
