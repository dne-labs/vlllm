"use client";

import { useState } from "react";

const links = [
  { href: "#how-it-works", label: "How it works" },
  { href: "#kv-cache", label: "KV cache" },
  { href: "#runtime", label: "Runtime" },
  { href: "#roadmap", label: "Roadmap" },
];

export default function SiteHeader() {
  const [open, setOpen] = useState(false);
  return <header className="fixed inset-x-0 top-0 z-50 flex items-start justify-between gap-2 px-3 pt-3 md:px-8 md:pt-4">
    <div className="flex min-h-12 items-center gap-2 rounded-xl border border-black/5 bg-white/95 px-3 shadow-[0_3px_16px_rgba(15,20,25,.1)] backdrop-blur-md md:gap-6 md:px-4">
      <a href="#top" aria-label="vlllm home" className="flex items-center gap-2 whitespace-nowrap text-sm font-semibold tracking-[-.05em]">
        <span className="grid h-7 w-7 place-items-center rounded-md bg-[#17181b] text-[15px] font-semibold text-white">v</span>vlllm
      </a>
      <nav aria-label="Main navigation" className="hidden items-center gap-5 md:flex">
        {links.map(link => <a key={link.href} href={link.href} className="whitespace-nowrap text-[11px] font-medium text-black/75 transition hover:text-orange-700">{link.label}</a>)}
      </nav>
      <button type="button" aria-label={open ? "Close navigation" : "Open navigation"} aria-expanded={open} className="ml-auto grid h-8 w-8 place-items-center md:hidden" onClick={() => setOpen(!open)}><span className="text-lg">{open ? "×" : "☰"}</span></button>
    </div>
    <a href="https://github.com/dne-labs/vlllm" target="_blank" rel="noreferrer" className="relative inline-flex min-h-12 shrink-0 items-center gap-4 rounded-xl bg-[#15161a] px-4 text-[9px] font-semibold tracking-[.11em] text-white shadow-[0_3px_16px_rgba(15,20,25,.16)] transition hover:bg-black md:px-5">VIEW SOURCE <span className="text-orange-500">↗</span></a>
    {open && <nav id="mobile-navigation" aria-label="Mobile navigation" className="absolute left-3 top-[60px] flex w-[calc(100%-24px)] flex-col rounded-xl border border-black/10 bg-white p-2 shadow-lg md:hidden">{links.map(link=><a key={link.href} href={link.href} onClick={()=>setOpen(false)} className="border-b border-black/10 px-3 py-3 text-xs last:border-0">{link.label}</a>)}</nav>}
  </header>;
}
