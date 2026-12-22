const blade = "M0 0 Q-66 -14 -80 -55 L-67 -52 Q-98 -86 -88 -117 L-76 -110 Q-89 -145 -74 -172 L-63 -158 Q-62 -196 -42 -211 L-36 -197 Q-28 -235 0 -266 Q17 -229 40 -217 L39 -204 Q64 -190 71 -151 L60 -157 Q90 -134 85 -97 L74 -104 Q94 -68 68 -46 L82 -50 Q54 -6 0 0"
function Leaf({transform,fill}) {
  return <g transform={transform}>
    <path d={blade} fill={fill}/>
    <path d="M0 24 Q-6 -115 0 -242 M-3 -32 Q-25 -68 -71 -91 M-3 -32 Q25 -68 69 -83 M-3 -91 L-64 -140 M-3 -91 L62 -142 M-3 -151 L-43 -192 M-3 -151 L43 -194" stroke="white" strokeWidth="5" fill="none"/>
  </g>
}
export function Art({kind}) {
  const id = 'dots'+kind
  const fill = 'url(#'+id+')'
  const hero = kind===0
  return <svg aria-hidden="true" viewBox="0 0 600 260" preserveAspectRatio={hero?'xMidYMid meet':'xMidYMid slice'}>
    <defs><pattern id={id} patternUnits="userSpaceOnUse" width={hero?8:3} height={hero?8:3}>
      <circle cx={hero?4:1.5} cy={hero?4:1.5} r={hero?2.35:1.54} fill="var(--green)"/>
    </pattern></defs>
    {hero ? <Leaf transform="translate(202 220) rotate(48) scale(1.03)" fill={fill}/> :
      kind===1 ? <Leaf transform="translate(43 385) rotate(57) scale(2.25)" fill={fill}/> :
      [[90,310,5],[290,310,35],[450,320,60],[170,185,65],[480,80,15]].map(([x,y,a])=>
        <Leaf key={x} transform={`translate(${x} ${y}) rotate(${a}) scale(1.45)`} fill={fill}/>)}
  </svg>
}
