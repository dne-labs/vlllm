import type { ReactNode } from "react";
import EngineIllustration from "../components/engine-illustration";
import SiteHeader from "../components/site-header";

const steps = [
  ["01 / REQUEST", "Accept work", "Tokenize a prompt and track its generation state, sampling settings, and token history.", "request"],
  ["02 / SCHEDULE", "Admit requests", "Queue requests and respect the active decode batch limit and available cache blocks.", "schedule"],
  ["03 / DECODE", "Run a shared step", "Prefill new prompts, then decode one next token for each active request in a batched model call.", "decode"],
  ["04 / RELEASE", "Return resources", "Finish the request, deliver its tokens, and release its model state and cache allocation.", "release"],
] as const;

const milestones = [
  ["01", "Prove correctness", "Compare generation with the original model and validate cache allocation, release, and concurrent request isolation.", "NEXT MILESTONE"],
  ["02", "Profile the GPU path", "Measure prefill, decode, memory use, and latency under named hardware and repeatable workloads.", "PLANNED"],
  ["03", "Optimize by evidence", "Build fused attention, quantization, and scaling only where model support and benchmark results justify them.", "PLANNED"],
] as const;

function Eyebrow({ children }: { children: ReactNode }) {
  return <p className="mb-5 flex items-center gap-2.5 font-mono text-[10px] tracking-[.12em] text-ink/55"><span className="h-[7px] w-[7px] bg-warm" aria-hidden="true" />{children}</p>;
}

function SectionHeading({ label, title, description, dark = false }: { label: string; title: ReactNode; description: string; dark?: boolean }) {
  return <div className="mb-10 grid gap-5 md:mb-14 md:grid-cols-[1.25fr_.75fr] md:items-end md:gap-[7vw]">
    <div><Eyebrow>{label}</Eyebrow><h2 className="max-w-4xl text-[clamp(46px,6.8vw,88px)] font-medium leading-[.98] tracking-[-.075em]">{title}</h2></div>
    <p className={`max-w-[430px] text-sm leading-8 md:justify-self-end ${dark ? "text-paper/60" : "text-ink/60"}`}>{description}</p>
  </div>;
}

export default function Home() {
  return <>
    <SiteHeader />
    <main id="main">
      <section id="top" className="bg-ink text-paper" aria-labelledby="hero-title">
        <div className="relative flex min-h-[max(560px,78svh)] flex-col items-center justify-center overflow-hidden px-5 pb-12 pt-28 md:px-[5vw]">
          <div className="pointer-events-none absolute inset-0 opacity-20 [background-image:linear-gradient(rgba(255,255,255,.07)_1px,transparent_1px),linear-gradient(90deg,rgba(255,255,255,.07)_1px,transparent_1px)] [background-size:78px_78px] [mask-image:linear-gradient(transparent,#000_25%,#000_75%,transparent)]" aria-hidden="true" />
          <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_52%_48%,rgba(239,169,74,0.09),transparent_44%)]" aria-hidden="true" />
          <div className="absolute left-5 top-24 flex items-center gap-2.5 font-mono text-[9px] tracking-[.1em] text-paper/55 md:left-[5vw] md:top-28 md:text-[10px]">
            <span className="h-[7px] w-[7px] rounded-full bg-warm shadow-[0_0_16px_rgba(239,169,74,.6)]" />
            LLM INFERENCE RUNTIME <span className="text-paper/25">/</span> IN DEVELOPMENT
          </div>
          <span className="absolute bottom-16 left-5 font-mono text-[8px] leading-5 tracking-[.1em] text-paper/35 md:left-[5vw] md:text-[10px]">REQUEST<br />TO TOKEN</span>
          <span className="absolute bottom-16 right-5 text-right font-mono text-[8px] leading-5 tracking-[.1em] text-paper/35 md:right-[5vw] md:text-[10px]">MEMORY<br />IN MOTION</span>
          <EngineIllustration />
          <div className="absolute inset-x-5 bottom-5 flex items-center gap-3 font-mono text-[7px] tracking-[.1em] text-paper/40 md:inset-x-[5vw] md:bottom-6 md:text-[8px]">
            <span>REQUEST SCHEDULER</span><span className="h-px flex-1 bg-paper/15"><span className="block h-px w-[28%] animate-pulse bg-warm" /></span><span>MODEL EXECUTION</span>
          </div>
        </div>
        <div className="grid gap-7 bg-paper px-5 py-11 text-ink md:grid-cols-[1.3fr_.7fr] md:items-end md:gap-[5vw] md:px-[5vw] md:py-16">
          <div><Eyebrow>A MEMORY-AWARE LLM RUNTIME</Eyebrow><h1 id="hero-title" className="text-[clamp(56px,8.2vw,112px)] font-medium leading-[.91] tracking-[-.09em]">Make every<br />GPU block count.</h1></div>
          <div className="max-w-[395px] pb-1">
            <p className="mb-5 text-sm leading-7 text-ink/65 md:text-[15px]">vlllm brings request scheduling, batched decoding, and paged KV-cache management into one focused inference engine.</p>
            <div className="flex flex-wrap items-center gap-5">
              <a className="inline-flex min-h-11 items-center gap-4 rounded-md bg-ink px-4 text-[10px] font-bold tracking-[.08em] text-paper transition hover:-translate-y-0.5 hover:bg-ink/85" href="#runtime">EXPLORE THE RUNTIME <span aria-hidden="true">↓</span></a>
              <a className="text-xs font-bold transition hover:text-ink/55" href="https://github.com/dne-labs/vlllm" target="_blank" rel="noreferrer">Read the source <span aria-hidden="true">↗</span></a>
            </div>
            <p className="mt-5 flex items-center gap-2 font-mono text-[9px] tracking-[.04em] text-ink/55"><span className="h-1.5 w-1.5 rounded-full bg-warm" />Single-GPU implementation in active development</p>
          </div>
        </div>
      </section>

      <section id="runtime" className="bg-paper px-5 py-20 md:px-[5vw] md:py-36" aria-labelledby="runtime-title">
        <SectionHeading label="THE RUNTIME" title={<>A prompt enters.<br />A token comes out.</>} description="Each request moves through the same clear path: admission, prompt prefill, batched decode, and token delivery." />
        <div className="grid gap-2 md:grid-cols-[1fr_22px_1fr_22px_1fr_22px_1fr] md:items-stretch md:gap-3">
          {steps.map(([number, title, copy, symbol], index) => <div className="contents" key={number}>
            <article className="min-h-56 border border-ink/15 bg-white/25 p-4 md:p-5">
              <span className="font-mono text-[9px] tracking-[.1em] text-ink/45">{number}</span>
              <div className="my-5 flex h-12 items-center gap-1.5" aria-hidden="true">
                {symbol === "request" && <><i className="h-4 w-4 border border-ink/40" /><i className="h-[22px] w-[22px] border border-warm" /><i className="h-4 w-4 border border-ink/40" /></>}
                {symbol === "schedule" && <><i className="h-3 w-3 rotate-45 border border-ink/40" /><i className="h-3 w-3 rotate-45 border border-warm" /><i className="h-3 w-3 rotate-45 border border-ink/40" /></>}
                {symbol === "decode" && <><i className="h-8 w-5 border border-ink/30 bg-ink/5" /><i className="h-8 w-5 border border-warm bg-warm/25" /><i className="h-8 w-5 border border-ink/30 bg-ink/5" /></>}
                {symbol === "release" && <><i className="h-2 w-2 rounded-full bg-warm" /><i className="h-6 w-6 rounded-full border border-warm" /><i className="h-2 w-2 rounded-full bg-warm" /></>}
              </div>
              <h3 className="mb-2 text-base font-bold tracking-[-.04em]">{title}</h3><p className="max-w-[250px] text-xs leading-6 text-ink/60">{copy}</p>
            </article>
            {index < steps.length - 1 && <span className="hidden items-center justify-center text-ink/35 md:flex" aria-hidden="true">→</span>}
          </div>)}
        </div>
        <p className="mt-5 flex items-center gap-2 font-mono text-[8px] tracking-[.1em] text-ink/45"><span className="h-1 w-1 rounded-full bg-warm" />ENGINE FLOW · CONCEPTUAL VIEW</p>
      </section>

      <section id="cache" className="bg-ink px-5 py-20 text-paper md:px-[5vw] md:py-36" aria-labelledby="cache-title">
        <SectionHeading label="PAGED MEMORY" title={<>KV state,<br />page by page.</>} description="The block manager assigns physical GPU pages to each active request. A block table maps token positions to those pages as generation grows." dark />
        <div className="mx-auto max-w-[1100px] border border-paper/15 bg-[#191a20] p-3 md:p-6">
          <div className="flex justify-between font-mono text-[8px] tracking-[.1em] text-paper/45 md:text-[9px]"><span>REQUEST BLOCK TABLE</span><span className="text-warm">ILLUSTRATIVE</span></div>
          {[
            { id: "R-01", tokens: ["0–15", "16–31", "32–47"], pages: ["P-08", "P-02", "P-11"] },
            { id: "R-02", tokens: ["0–15", "16–31", "—"], pages: ["P-01", "P-06", "FREE"] },
          ].map((row) => <div key={row.id} className="grid min-h-[110px] grid-cols-[1fr_24px_1fr] items-center gap-1 border-b border-paper/15 last:border-0 md:grid-cols-[1fr_1.5fr_36px_1.5fr] md:gap-4">
            <div className="col-span-3 flex items-end gap-3 font-mono text-[10px] md:col-span-1 md:items-center md:gap-4 md:text-xs"><span>{row.id}</span><small className="text-[8px] text-paper/40">ACTIVE</small></div>
            <div className="grid grid-cols-3 gap-1 md:gap-2">{row.tokens.map((token, i) => <span key={i} className={`grid min-h-9 place-items-center border font-mono text-[8px] md:min-h-11 md:text-[10px] ${token === "—" ? "border-dashed border-paper/15 text-paper/25" : "border-paper/20 text-paper/70"}`}>{token}</span>)}</div>
            <span className="text-center text-sm text-warm" aria-hidden="true">↘</span>
            <div className="grid grid-cols-3 gap-1 md:gap-2">{row.pages.map((page, i) => <span key={page} className={`grid min-h-9 place-items-center border font-mono text-[8px] md:min-h-11 md:text-[10px] ${page === "FREE" ? "border-dashed border-paper/15 text-paper/25" : i === 0 || i === 2 ? "border-warm/60 bg-warm/10 text-warm" : "border-paper/20 bg-paper/5 text-paper/70"}`}>{page}</span>)}</div>
          </div>)}
          <div className="flex justify-between pt-3 font-mono text-[7px] tracking-[.08em] text-paper/40 md:text-[9px]"><span>LOGICAL TOKEN POSITIONS</span><span>PHYSICAL GPU PAGES</span></div>
        </div>
        <div className="mx-auto mt-5 flex max-w-[1100px] gap-3 text-xs leading-6 text-paper/50"><span className="grid h-5 w-5 shrink-0 place-items-center border border-warm/50 font-mono text-[10px] text-warm">!</span><p>The current attention path is a PyTorch reference implementation. A fused GPU attention kernel and hardware benchmarks remain future work.</p></div>
      </section>

      <section id="roadmap" className="bg-paper px-5 py-20 md:px-[5vw] md:py-36" aria-labelledby="roadmap-title">
        <SectionHeading label="ENGINEERING THE NEXT STEP" title={<>Measure first.<br />Optimize what matters.</>} description="The runtime is being built around verifiable behavior: correct outputs, safe cache ownership, and repeatable performance measurements." />
        <div className="grid border-y border-ink/15 md:grid-cols-3">
          {milestones.map(([number, title, copy, state], index) => <article key={number} className={`min-h-56 py-5 md:py-6 ${index ? "border-t border-ink/15 md:border-t-0 md:border-l md:px-6" : "md:pr-6"}`}>
            <span className="font-mono text-[10px] text-ink/45">{number}</span><h3 className="mb-2 mt-8 text-xl font-semibold tracking-[-.05em]">{title}</h3><p className="max-w-[320px] text-xs leading-6 text-ink/60">{copy}</p>
            <span className="mt-5 flex items-center gap-2 font-mono text-[8px] tracking-[.1em] text-ink/50"><i className={`h-1.5 w-1.5 rounded-full ${index ? "bg-ink/25" : "bg-warm"}`} />{state}</span>
          </article>)}
        </div>
      </section>

      <section className="relative min-h-[420px] overflow-hidden bg-ink px-5 py-20 text-paper md:px-[5vw] md:py-32">
        <div className="pointer-events-none absolute -right-28 top-1/2 aspect-square w-[420px] rounded-full border border-paper/15 [transform:translateY(-50%)_scaleY(.38)] md:right-[6vw]" aria-hidden="true" />
        <div className="pointer-events-none absolute -right-28 top-1/2 aspect-square w-[420px] rounded-full border border-paper/15 [transform:translateY(-50%)_rotate(45deg)_scaleY(.38)] md:right-[6vw]" aria-hidden="true" />
        <div className="relative z-10 max-w-[760px]"><Eyebrow>THE ENGINE IS THE PRODUCT</Eyebrow><h2 className="text-[clamp(52px,8vw,104px)] font-medium leading-[.95] tracking-[-.08em]">Less guesswork.<br />More visible runtime.</h2>
          <p className="mb-6 mt-5 max-w-[390px] text-sm leading-7 text-paper/60">Follow the implementation, inspect the code, and help shape a leaner path from prompt to token.</p>
          <a className="inline-flex min-h-11 items-center gap-4 rounded-md bg-paper px-4 text-[10px] font-bold tracking-[.08em] text-ink transition hover:-translate-y-0.5 hover:bg-white" href="https://github.com/dne-labs/vlllm" target="_blank" rel="noreferrer">EXPLORE VLLLM ON GITHUB <span aria-hidden="true">↗</span></a>
        </div>
      </section>
    </main>
    <footer className="grid gap-4 bg-[#0b0c10] px-5 py-6 text-paper md:grid-cols-[auto_1fr_auto_auto] md:items-center md:gap-7 md:px-[5vw]">
      <a className="flex items-center gap-2 text-sm font-extrabold tracking-[-.04em]" href="#top"><span className="grid h-7 w-7 place-items-center rounded-md bg-paper text-lg italic text-ink">v</span>vlllm</a>
      <p className="m-0 text-[11px] text-paper/45">LLM inference, from the memory layer up.</p>
      <a className="text-[11px] font-bold" href="https://github.com/dne-labs/vlllm" target="_blank" rel="noreferrer">GitHub ↗</a>
      <span className="font-mono text-[8px] tracking-[.1em] text-paper/35 md:justify-self-end">ENGINE IN DEVELOPMENT</span>
    </footer>
  </>;
}
