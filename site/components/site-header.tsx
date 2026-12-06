"use client";

import { useState } from "react";

const links = [
  { href: "#runtime", label: "Runtime" },
  { href: "#cache", label: "KV cache" },
  { href: "#roadmap", label: "What’s next" },
];

export default function SiteHeader() {
  const [open, setOpen] = useState(false);

  return (
    <header className="fixed inset-x-0 top-0 z-50 px-3 pt-3 md:px-6">
      <div className="mx-auto flex min-h-12 max-w-[1400px] items-center gap-5 rounded-xl border border-ink/10 bg-paper/95 px-2 py-1.5 text-ink shadow-[0_4px_24px_rgba(0,0,0,.12)] backdrop-blur-xl md:gap-8 md:px-3">
        <a className="flex items-center gap-2 whitespace-nowrap text-sm font-extrabold tracking-[-.04em]" href="#top" aria-label="vlllm home">
          <span className="grid h-7 w-7 place-items-center rounded-md bg-ink text-lg italic text-paper">v</span>vlllm
        </a>
        <nav className="hidden items-center gap-6 md:flex" aria-label="Main navigation">
          {links.map((link) => <a key={link.href} className="text-xs font-bold transition hover:text-ink/55" href={link.href}>{link.label}</a>)}
        </nav>
        <button className="ml-auto flex h-9 w-9 flex-col items-center justify-center gap-[5px] rounded-md md:hidden" type="button" aria-expanded={open} aria-controls="mobile-navigation" aria-label={open ? "Close navigation" : "Open navigation"} onClick={() => setOpen((value) => !value)}>
          <span className={`h-px w-[18px] bg-ink transition ${open ? "translate-y-[3px] rotate-45" : ""}`} />
          <span className={`h-px w-[18px] bg-ink transition ${open ? "-translate-y-[3px] -rotate-45" : ""}`} />
        </button>
        <a className="ml-auto inline-flex min-h-9 items-center gap-2 rounded-md bg-ink px-3 text-[9px] font-bold tracking-[.08em] text-paper transition hover:bg-ink/80 md:px-4 md:text-[10px]" href="https://github.com/dne-labs/vlllm" target="_blank" rel="noreferrer">VIEW SOURCE <span aria-hidden="true">↗</span></a>
      </div>
      {open && <nav id="mobile-navigation" className="mx-auto mt-2 flex max-w-[1400px] flex-col rounded-lg border border-ink/10 bg-paper p-2 shadow-xl md:hidden" aria-label="Mobile navigation">
        {links.map((link) => <a key={link.href} className="border-b border-ink/10 px-3 py-3 text-xs font-semibold last:border-0" href={link.href} onClick={() => setOpen(false)}>{link.label}</a>)}
      </nav>}
    </header>
  );
}
