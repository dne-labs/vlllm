export default function EngineIllustration() {
  return <svg className="relative z-[1] mt-7 block w-[min(880px,78vw)] overflow-visible max-sm:w-[130%]" viewBox="0 0 1000 430" role="img" aria-labelledby="visual-title visual-desc">
    <title id="visual-title">Requests moving through a paged KV cache</title>
    <desc id="visual-desc">Three request lanes connect to reusable key and value memory blocks, then flow toward generated tokens.</desc>
    <defs>
      <linearGradient id="flow" x1="0" x2="1"><stop offset="0" stopColor="#f1a849" stopOpacity=".1" /><stop offset=".5" stopColor="#f1a849" stopOpacity=".8" /><stop offset="1" stopColor="#f1a849" stopOpacity=".15" /></linearGradient>
      <pattern id="dots" width="14" height="14" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r="1" fill="#8a8b92" opacity=".55" /></pattern>
    </defs>
    <path d="M105 108 H350 M105 215 H350 M105 322 H350" fill="none" stroke="#62636a" strokeWidth="1.3" strokeDasharray="4 6" />
    <path d="M350 108 C420 108 410 160 470 160 M350 215 H470 M350 322 C420 322 410 270 470 270" fill="none" stroke="url(#flow)" strokeWidth="2" />
    <path d="M690 160 C760 160 755 215 820 215 M690 270 C760 270 755 215 820 215" fill="none" stroke="#62636a" strokeWidth="1.3" strokeDasharray="4 6" />
    <g fill="#191a20" stroke="#696a70" strokeWidth="1"><rect x="60" y="78" width="112" height="60" rx="8" /><rect x="60" y="185" width="112" height="60" rx="8" /><rect x="60" y="292" width="112" height="60" rx="8" /></g>
    <g fill="#eeece5" fontFamily="monospace" fontSize="11" letterSpacing="1.3" textAnchor="middle"><text x="116" y="114">REQ 01</text><text x="116" y="221">REQ 02</text><text x="116" y="328">REQ 03</text></g>
    <rect x="430" y="95" width="300" height="240" rx="14" fill="url(#dots)" stroke="#4a4b51" />
    <text x="455" y="126" fill="rgba(244,243,239,.55)" fontFamily="monospace" fontSize="9" letterSpacing="1.1">PAGED KV CACHE</text>
    <g fill="#25262d" stroke="#62636a" strokeWidth="1">
      <rect x="465" y="150" width="62" height="44" rx="4" /><rect x="538" y="150" width="62" height="44" rx="4" /><rect x="611" y="150" width="62" height="44" rx="4" />
      <rect x="465" y="205" width="62" height="44" rx="4" /><rect x="538" y="205" width="62" height="44" rx="4" /><rect x="611" y="205" width="62" height="44" rx="4" />
      <rect x="465" y="260" width="62" height="44" rx="4" /><rect x="538" y="260" width="62" height="44" rx="4" /><rect x="611" y="260" width="62" height="44" rx="4" />
    </g>
    <g fill="rgba(239,169,74,.16)" stroke="rgba(239,169,74,.7)" strokeWidth="1"><rect x="538" y="150" width="62" height="44" rx="4" /><rect x="611" y="205" width="62" height="44" rx="4" /><rect x="465" y="260" width="62" height="44" rx="4" /></g>
    <text x="465" y="324" fill="rgba(244,243,239,.38)" fontFamily="monospace" fontSize="8" letterSpacing="1">KEY / VALUE BLOCKS</text>
    <rect x="820" y="184" width="120" height="62" rx="8" fill="#191a20" stroke="#efa94a" />
    <g fill="#efa94a" fontFamily="monospace" fontSize="9" letterSpacing="1.2" textAnchor="middle"><text x="880" y="211">NEXT</text><text x="880" y="230">TOKEN</text></g>
    <circle r="5" fill="#efa94a"><animateMotion dur="3.8s" repeatCount="indefinite" path="M172 108 H350 C420 108 410 160 470 160 H690 C760 160 755 215 820 215" /></circle>
    <circle r="5" fill="#efa94a"><animateMotion dur="4.4s" begin="1.2s" repeatCount="indefinite" path="M172 322 H350 C420 322 410 270 470 270 H690 C760 270 755 215 820 215" /></circle>
  </svg>;
}
