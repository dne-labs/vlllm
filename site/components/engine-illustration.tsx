export default function EngineIllustration() {
  return <svg className="absolute inset-0 h-full w-full" viewBox="0 0 1600 900" preserveAspectRatio="xMidYMid slice" role="img" aria-labelledby="art-title art-desc">
    <title id="art-title">An imagined landscape of model inference</title>
    <desc id="art-desc">A softly textured landscape surrounds a monumental, isometric inference processor and its flowing memory paths.</desc>
    <defs>
      <linearGradient id="sky" x1="0" y1="0" x2="0.8" y2="1"><stop stopColor="#dce2dc"/><stop offset=".5" stopColor="#b7c5c0"/><stop offset="1" stopColor="#d6bea0"/></linearGradient>
      <linearGradient id="ridge" x1="0" y1="0" x2="1" y2="1"><stop stopColor="#899994"/><stop offset=".55" stopColor="#777968"/><stop offset="1" stopColor="#394845"/></linearGradient>
      <linearGradient id="earth" x1="0" y1="0" x2="0" y2="1"><stop stopColor="#a69a76"/><stop offset=".48" stopColor="#767154"/><stop offset="1" stopColor="#303e38"/></linearGradient>
      <linearGradient id="silicon" x1="0" y1="0" x2="1" y2="1"><stop stopColor="#d5c49f"/><stop offset=".5" stopColor="#9c9274"/><stop offset="1" stopColor="#555e55"/></linearGradient>
      <pattern id="halftone" width="7" height="7" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1.15" fill="#17201d" opacity=".36"/></pattern>
      <filter id="grain"><feTurbulence type="fractalNoise" baseFrequency=".72" numOctaves="2" seed="9"/><feColorMatrix type="saturate" values="0"/><feComponentTransfer><feFuncA type="table" tableValues="0 .14"/></feComponentTransfer><feBlend in="SourceGraphic" mode="multiply"/></filter>
      <filter id="soft"><feGaussianBlur stdDeviation="18"/></filter>
    </defs>
    <rect width="1600" height="900" fill="url(#sky)"/>
    <ellipse cx="300" cy="220" rx="460" ry="160" fill="#f1ead8" opacity=".5" filter="url(#soft)"/>
    <path d="M0 421 105 330l85 52 119-172 98 95 134-183 122 136 149-179 132 178 120-96 155 175 112-105 157 141 112-48v363H0Z" fill="#687672" opacity=".66"/>
    <path d="m0 508 150-146 111 66 147-179 125 114 115-83 115 101 160-195 129 142 147-71 133 123 168-153v440H0Z" fill="url(#ridge)"/>
    <path d="M0 534c186-80 305-65 455-8 170 65 270 73 407 7s263-93 400-52c133 40 233 34 338-11v430H0Z" fill="url(#earth)"/>
    <path d="M0 667c181-95 362-57 504 2 132 56 263 28 397-24 148-57 290-39 428 33 105 55 189 50 271 26v196H0Z" fill="#3e4a3b"/>
    <path d="M0 749c190-57 318-12 449 30 151 49 292-46 447-44s290 129 416 87c106-35 195-27 288 8v70H0Z" fill="#283c37" opacity=".88"/>
    <g fill="none" stroke="#e6d4aa" strokeOpacity=".32" strokeWidth="2">
      <path d="M0 568c210-74 347-42 491 10s281 35 424-22 265-44 393 11 200 40 292 15"/>
      <path d="M0 621c175-77 324-35 465 20s286 28 425-26 271-46 405 10 212 48 305 19"/>
      <path d="M0 695c150-55 310-20 439 24 161 55 286-32 448-41s270 110 430 90 198-10 283 16"/>
      <path d="M101 900c75-92 193-124 302-131 153-10 236 56 332 46s172-101 310-94 225 65 303 132"/>
    </g>
    <g opacity=".5" stroke="#d7c69e" strokeWidth="2" fill="none">
      <path d="M91 900 319 523M175 900l198-380M1314 900l-108-410M1430 900l-151-389"/>
      <path d="M0 812c330-95 604-50 808 9 256 74 527 10 792-44"/>
    </g>
    <g transform="translate(0 -7)">
      <path d="m470 421 354-190 412 149-353 206Z" fill="#252e2b" opacity=".72"/>
      <path d="m483 389 339-182 396 144-337 183Z" fill="url(#silicon)" stroke="#e1d1a9" strokeWidth="4"/>
      <path d="m483 389 398 144v51L483 438Z" fill="#59655d" stroke="#c6b78f" strokeWidth="3"/>
      <path d="m881 533 337-182v51L881 584Z" fill="#384740" stroke="#a99b78" strokeWidth="3"/>
      <path d="m641 389 185-99 190 69-183 100Z" fill="#202725" stroke="#e6d7b5" strokeWidth="3"/>
      <path d="m660 388 164-84 167 61-160 87Z" fill="#b0a482" opacity=".55"/>
      <path d="m705 380 115-60 110 40-112 62Z" fill="#d7c795" opacity=".5"/>
      <path d="M824 207v-61m396 205 84-47m-686 85-99-39m408 236v70" stroke="#f2c877" strokeWidth="3" strokeDasharray="6 11" opacity=".9"/>
      <g fill="#f79336"><circle cx="824" cy="146" r="7"/><circle cx="1305" cy="304" r="7"/><circle cx="538" cy="350" r="7"/><circle cx="824" cy="764" r="7"/></g>
      <g fill="none" stroke="#f4dfb5" strokeWidth="2" opacity=".65"><path d="M480 389 824 207l394 144-337 182Z"/><path d="m483 411 397 145m-355-190 355 190m-276-233 276 233m-194-277 194 277m82-321-82 321m164-278-164 278m246-235-246 235"/></g>
      <text x="807" y="442" fill="#fff2d2" opacity=".78" textAnchor="middle" fontFamily="monospace" fontSize="18" letterSpacing="5">VLLLM · INFERENCE CORE</text>
    </g>
    <g fill="#24322c">
      <path d="M102 602q9-55 20 0l12 28H91Zm50 44q11-66 22 0l14 31h-51Zm125-97q14-82 28 0l17 41h-66Zm112 124q12-72 24 0l19 39h-60Zm100-38q9-60 18 0l15 28h-48Zm924-45q11-68 22 0l18 34h-58Zm76 98q9-59 18 0l16 32h-49Zm69-177q13-82 26 0l21 42h-69Z"/>
    </g>
    <rect width="1600" height="900" fill="url(#halftone)" opacity=".55"/>
    <rect width="1600" height="900" fill="transparent" filter="url(#grain)" opacity=".48"/>
  </svg>;
}
