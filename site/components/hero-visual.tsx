"use client";

import { useState, type PointerEvent } from "react";

const modes = [
  { label: "PREFILL", title: "Read the prompt.", copy: "Turn input tokens into the context the model needs." },
  { label: "BATCHING", title: "Share the GPU step.", copy: "Keep active requests moving through one scheduled batch." },
  { label: "PAGED KV", title: "Grow memory in blocks.", copy: "Allocate cache pages as each response gets longer." },
];

export default function HeroVisual() {
  const [active, setActive] = useState(0);

  function moveGlow(event: PointerEvent<HTMLDivElement>) {
    const bounds = event.currentTarget.getBoundingClientRect();
    const x = ((event.clientX - bounds.left) / bounds.width) * 100;
    const y = ((event.clientY - bounds.top) / bounds.height) * 100;
    event.currentTarget.style.setProperty("--glow-x", `${x}%`);
    event.currentTarget.style.setProperty("--glow-y", `${y}%`);
  }

  return (
    <div
      className="hero-motion absolute inset-0 overflow-hidden bg-[#100708] text-[#f4eee9]"
      onPointerMove={moveGlow}
      onPointerLeave={(event) => {
        event.currentTarget.style.setProperty("--glow-x", "50%");
        event.currentTarget.style.setProperty("--glow-y", "44%");
      }}
      aria-label="Interactive illustration of inference stages"
    >
      <div className="ember-cloud ember-cloud-a" />
      <div className="ember-cloud ember-cloud-b" />
      <div className="ember-cloud ember-cloud-c" />
      <div className="hero-follow-glow" />
      <div className="hero-halftone" />
      <div className="hero-vignette" />

      <div className="absolute left-5 top-24 z-10 font-mono text-[9px] uppercase tracking-[.16em] text-white/65 md:left-[5vw] md:top-28 md:text-[10px]">
        <span className="mr-3 text-orange-400">●</span>VLLLM <span className="text-white/35">/</span> INFERENCE ENGINE
      </div>

      <div className="absolute bottom-7 left-5 z-10 max-w-[min(640px,72vw)] md:bottom-10 md:left-[5vw]">
        <div className="mb-3 flex items-center gap-3 font-mono text-[9px] uppercase tracking-[.14em] text-white/55">
          <span className="h-px w-7 bg-orange-500" />RUNTIME / 0{active + 1}
        </div>
        <p key={modes[active].label} className="hero-label-in text-[clamp(30px,5vw,64px)] font-medium leading-none tracking-[-.065em]">
          {modes[active].title}
        </p>
        <p key={modes[active].copy} className="hero-copy-in mt-3 max-w-[420px] text-xs leading-6 text-white/60 md:text-sm">
          {modes[active].copy}
        </p>
      </div>

      <div className="absolute bottom-8 right-5 z-10 flex max-w-[48vw] flex-col items-end gap-2 md:bottom-10 md:right-[5vw]">
        <span className="font-mono text-[8px] uppercase tracking-[.15em] text-white/40">Move across the stages</span>
        <div className="flex flex-wrap justify-end gap-1.5">
          {modes.map((mode, index) => (
            <button
              key={mode.label}
              type="button"
              aria-pressed={active === index}
              onMouseEnter={() => setActive(index)}
              onFocus={() => setActive(index)}
              onClick={() => setActive(index)}
              className={`rounded-sm border px-2.5 py-2 font-mono text-[8px] tracking-[.1em] transition duration-300 md:px-3 md:text-[9px] ${active === index ? "border-orange-400/70 bg-orange-500/15 text-orange-100" : "border-white/20 bg-black/20 text-white/60 hover:border-white/45 hover:text-white"}`}
            >
              {mode.label}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
