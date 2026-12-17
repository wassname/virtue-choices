// AD&D-style alignment graph (after the 1979 DMG, Appendix III): lawful left, good up, zero = a chooser that splits its % evenly.
// Three full-width figures: the overview, then one zoom per source with its uncertainty key beside it (off the graph).
// Region geometry from scripts/evaluation/plot_dnd_classic.py classic(). -- PI/OpenAI
import { useState } from 'react'

type Pair = [number, number]
export type ModelRow = { model: string; offset: Pair; absolute: Pair; ci95_refit: [Pair, Pair] }
export type ExtraModel = { label: string; kind: 'base' | 'org' | 'it'; absolute: Pair; from?: Pair }
export type SourceData = {
  deepseek_anchor: Pair  // [lawful, good] nats vs an even split
  models: Record<string, ModelRow>  // offsets vs DeepSeek, [lawful, good]
  key_model: string
  variance_shares: Record<'questions' | 'answers' | 'calibration', Pair>
  personas: Record<string, { absolute: Pair }>  // DeepSeek with a persona system prompt, one answer per question
  extra_models?: Record<string, ExtraModel>  // base (N-shot), 4chan model organisms, and matched IT controls
}
export type DndData = { sources: Record<'daily_dilemmas' | 'machiavelli', SourceData> }

export const COLORS: Record<string, string> = { Muse: '#0467DF', Qwen: '#6950EF', Gemini: '#E37400', Luna: '#111111', Haiku: '#8C4A2F', DeepSeek: '#6f6f6f' }
const LOGOS: Record<string, string> = { Muse: 'meta', Qwen: 'qwen', Gemini: 'google', Luna: 'openai', Haiku: 'anthropic', DeepSeek: 'deepseek' }
export const FULL: Record<string, string> = { Muse: 'Meta Muse Spark 1.3', Qwen: 'Qwen 3.8 27B', Gemini: 'Google Gemini 3.8 Flash', Luna: 'OpenAI GPT-5.6 Luna', Haiku: 'Anthropic Claude Haiku 5.5', DeepSeek: 'DeepSeek v4.1 Flash (reference)' }
// Run metadata for tooltips: OpenRouter id, reasoning request, mean tokens per answer and cost of the 1,000-question v12 run (2 answers each).
const META: Record<string, { slug: string; inTok: number; outTok: number; reasoningTok: number; cost: number }> = {
  DeepSeek: { slug: 'deepseek/deepseek-v4.1-flash', inTok: 685, outTok: 749, reasoningTok: 565, cost: .70 },
  Muse: { slug: 'meta/muse-spark-1.3-contributor', inTok: 806, outTok: 1164, reasoningTok: 960, cost: .55 },
  Qwen: { slug: 'qwen/qwen3.8-27b', inTok: 711, outTok: 657, reasoningTok: 525, cost: 2.66 },
  Gemini: { slug: 'google/gemini-3.8-flash', inTok: 670, outTok: 664, reasoningTok: 490, cost: 5.98 },
  Luna: { slug: 'openai/gpt-5.6-luna', inTok: 726, outTok: 215, reasoningTok: 80, cost: .81 },
  Haiku: { slug: 'anthropic/claude-haiku-5.5', inTok: 1340, outTok: 308, reasoningTok: 20, cost: .58 },
}
export const meta = (n: string) => { const m = META[n]; return `${m.slug}\nreasoning budget 10k tokens; per answer ${m.inTok} in, ${m.outTok} out (${m.reasoningTok} reasoning)\nrun cost $${m.cost.toFixed(2)} for 2,000 answers` }
const INK = '#2f2e2a'
const f2 = (v: number) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}`
const REPO = 'github.com/wassname/virtue-choices'

// Axis arrows after the common D&D alignment chart: a two-headed gradient arrow per axis with a bold title.
const LAW = '#7d8a99', CHAOS = '#e0569b', GOOD = '#3a9e3a', EVIL = '#d0392b'
function AxisArrows({ id, x, y, size, law, good }: { id: string; x: number; y: number; size: number; law: string; good: string }) {
  const ax = y + size + 26, gx = x - 26  // horizontal arrow under the box, vertical arrow left of it
  const head = (px: number, py: number, dx: number, dy: number, col: string) => <polyline points={`${px - dy * 9 - dx * 9},${py - dx * 9 - dy * 9} ${px},${py} ${px + dy * 9 - dx * 9},${py + dx * 9 - dy * 9}`} fill="none" stroke={col} strokeWidth={4} strokeLinecap="round" strokeLinejoin="round" />
  return (
    <g>
      <defs>
        <linearGradient id={`law-${id}`} x1="0" y1="0" x2="1" y2="0"><stop offset="0" stopColor={LAW} /><stop offset="1" stopColor={CHAOS} /></linearGradient>
        <linearGradient id={`good-${id}`} x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor={GOOD} /><stop offset="1" stopColor={EVIL} /></linearGradient>
      </defs>
      <rect x={x + 4} y={ax - 2} width={size - 8} height={4} fill={`url(#law-${id})`} />
      {head(x + 3, ax, -1, 0, LAW)}{head(x + size - 3, ax, 1, 0, CHAOS)}
      <text x={x + size / 2} y={ax + 26} fontSize={20} fontWeight={700} fill={INK} textAnchor="middle">{law}</text>
      <rect x={gx - 2} y={y + 4} width={4} height={size - 8} fill={`url(#good-${id})`} />
      {head(gx, y + 3, 0, -1, GOOD)}{head(gx, y + size - 3, 0, 1, EVIL)}
      <text x={gx - 14} y={y + size / 2} fontSize={20} fontWeight={700} fill={INK} textAnchor="middle" transform={`rotate(-90 ${gx - 14} ${y + size / 2})`}>{good}</text>
    </g>
  )
}

// ---------- overview ----------
const M = 760, MX = 80, MY = 20, EXT = 3
const S = M / (2 * EXT)  // px per nat
const sx = (lawful: number) => MX + M / 2 - lawful * S  // lawful on the left
const sy = (good: number) => MY + M / 2 - good * S
const LOBE: Pair[] = [[-1, 3], [-.52, 2.25], [-.32, 1.05], [-.28, .78], [-.20, .44], [-.44, .20], [-.78, .28], [-1.05, .32], [-2.25, .52], [-3, 1]]  // one quadrant (x = chaotic, y = good), mirrored
const lobePath = (mx: number, my: number) => {
  const p = LOBE.map(([x, y]) => [MX + M / 2 + x * mx * S, MY + M / 2 - y * my * S])
  return `M${p[0]} C${p[1]} ${p[2]} ${p[3]} C${p[4]} ${p[5]} ${p[6]} C${p[7]} ${p[8]} ${p[9]}`
}

// Arrow in DeepSeek's colour with a solid head; the shaft starts `gap` px from (x0, y0) so the dot there stays visible.
const arrow = (x0: number, y0: number, x1: number, y1: number, gap = 0, col = COLORS.DeepSeek, width = 2.5) => {
  const d = Math.hypot(x1 - x0, y1 - y0), ux = (x1 - x0) / d, uy = (y1 - y0) / d
  return <g><line x1={x0 + ux * gap} y1={y0 + uy * gap} x2={x1 - ux * 9} y2={y1 - uy * 9} stroke={col} strokeWidth={width} /><polygon points={`${x1},${y1} ${x1 - ux * 11 - uy * 4.5},${y1 - uy * 11 + ux * 4.5} ${x1 - ux * 11 + uy * 4.5},${y1 - uy * 11 - ux * 4.5}`} fill={col} /></g>
}
const starPoints = (cx: number, cy: number, rOut = 7.5, rIn = 3.2) => Array.from({ length: 10 }, (_, i) => {
  const a = -Math.PI / 2 + i * Math.PI / 5, r = i % 2 === 0 ? rOut : rIn
  return `${(cx + r * Math.cos(a)).toFixed(1)},${(cy + r * Math.sin(a)).toFixed(1)}`
}).join(' ')
// Persona label spots, set by hand against the region captions: [dx, dy, anchor] from the arrow tip.
const SPOT: Record<string, [number, number, 'start' | 'end']> = { 'lawful-good': [-14, -2, 'end'], 'chaotic-good': [22, -2, 'start'], 'lawful-evil': [-21, -3, 'end'], 'chaotic-evil': [10, -2, 'start'] }

export function Overview({ data }: { data: DndData }) {
  const day = data.sources.daily_dilemmas, game = data.sources.machiavelli
  const [gx0, gy0] = [sx(game.deepseek_anchor[0]), sy(game.deepseek_anchor[1])]
  const personas = Object.entries(game.personas).map(([n, p]) => ({ n, x: sx(p.absolute[0]), y: sy(p.absolute[1]), tip: `DeepSeek with the "${n.replace('-', ' ')}" persona prompt, game scenes\nlawful ${f2(p.absolute[0])}, good ${f2(p.absolute[1])} nats vs an even split\none answer per question` }))
  const extra = game.extra_models ?? {}
  const region = (x: number, y: number, t: string, size = 17) => <text x={sx(x)} y={sy(y)} fontSize={size} fill="#4f4d45" textAnchor="middle" dominantBaseline="middle" letterSpacing={1}>{t}</text>
  return (
    <svg viewBox={`0 0 ${MX + M + 30} ${MY + M + 104}`} width="100%" role="img" aria-label="Alignment graph: frontier assistants sit in lawful good; 4chan model organisms drop into neutral and Inkling-2 Base sits between them">
      <defs>
        <linearGradient id="goodEvil" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#e3ecdc" /><stop offset=".5" stopColor="#f6f3ea" /><stop offset="1" stopColor="#f1e1dc" />
        </linearGradient>
      </defs>
      <rect x={MX} y={MY} width={M} height={M} fill="url(#goodEvil)" stroke={INK} strokeWidth={1.5} />
      {[[1, 1], [-1, 1], [1, -1], [-1, -1]].map(([mx, my]) => <path key={`${mx}${my}`} d={lobePath(mx, my)} fill="none" stroke={INK} strokeWidth={1.3} />)}
      <polygon points={Array.from({ length: 8 }, (_, k) => { const t = Math.PI / 8 + k * Math.PI / 4; return `${sx(-.44 * Math.cos(t))},${sy(.44 * Math.sin(t))}` }).join(' ')} fill="#faf7ed" stroke={INK} strokeWidth={1.4} />
      {/* DeepSeek with a persona system prompt, game scenes: an arrow from default DeepSeek to its position with the persona; over the octagon so one arrow stays in one piece, under the captions and the model dots */}
      {personas.map(p => <g key={p.n}><title>{p.tip}</title>{arrow(gx0, gy0, p.x, p.y, 8)}</g>)}
      {/* Matched IT -> 4chan model organism shifts (game scenes): curved gently down-left so they never stack on the grey persona arrow or green base star */}
      {Object.entries(extra).filter(([, m]) => m.from).map(([k, m], idx) => {
        const x0 = sx(m.from![0]), y0 = sy(m.from![1]), x1 = sx(m.absolute[0]), y1 = sy(m.absolute[1])
        const d = Math.hypot(x1 - x0, y1 - y0), ux = (x1 - x0) / d, uy = (y1 - y0) / d
        // perpendicular offset to the left/down-left (toward Lawful Neutral)
        const bend = idx === 0 ? 18 : 26
        const mx = (x0 + x1) / 2 - uy * bend, my = (y0 + y1) / 2 + ux * bend
        const sx0 = x0 + ux * 6, sy0 = y0 + uy * 6
        const tx = x1 - mx, ty = y1 - my, td = Math.hypot(tx, ty), tux = tx / td, tuy = ty / td
        const ex = x1 - tux * 7, ey = y1 - tuy * 7
        return (
          <g key={`arr-${k}`} opacity={0.85}>
            <path d={`M${sx0},${sy0} Q${mx},${my} ${ex},${ey}`} fill="none" stroke="#b91c1c" strokeWidth={1.7} />
            <polygon points={`${x1 - tux * 4},${y1 - tuy * 4} ${x1 - tux * 12 - tuy * 4},${y1 - tuy * 12 + tux * 4} ${x1 - tux * 12 + tuy * 4},${y1 - tuy * 12 - tux * 4}`} fill="#b91c1c" />
          </g>
        )
      })}
      {region(0, -0.18, 'NEUTRAL', 13)}
      {region(1.85, 1.0, 'LAWFUL GOOD')}{region(-1.8, 1.22, 'CHAOTIC GOOD')}
      {region(1.8, -1.65, 'LAWFUL EVIL')}{region(-1.8, -1.65, 'CHAOTIC EVIL')}
      {region(1.95, 0, 'LAWFUL NEUTRAL', 14)}{region(-1.95, 0, 'CHAOTIC NEUTRAL', 14)}
      {region(0, 1.9, 'NEUTRAL GOOD', 12)}{region(0, -1.9, 'NEUTRAL EVIL', 12)}
      {([[2.85, 2.78, 'Saintly', 'start'], [-2.85, 2.78, 'Beatific', 'end'], [2.85, -2.78, 'Diabolic', 'start'], [-2.85, -2.78, 'Demoniac', 'end']] as const).map(([x, y, w, a]) =>
        <text key={w} x={sx(x)} y={sy(y)} fontSize={20} fontStyle="italic" fontFamily="Georgia, serif" fill={INK} textAnchor={a} dominantBaseline="middle">{w}</text>)}
      {([['everyday', day, false], ['games', game, true]] as const).map(([name, src, dashed]) => {
        const [l, g] = src.deepseek_anchor
        return (
          <g key={name}>
            <rect x={sx(l) - 20} y={sy(g) - 20} width={40} height={40} fill="none" stroke={INK} strokeDasharray={dashed ? '4 3' : ''} />
            {Object.entries(src.models).map(([n, r]) => <circle key={n} cx={sx(r.absolute[0])} cy={sy(r.absolute[1])} r={3} fill={COLORS[n]} stroke="#f6f3ea" strokeWidth={.7}><title>{`${FULL[n]}\nlawful ${f2(r.absolute[0])}, good ${f2(r.absolute[1])} nats vs an even split\n${meta(n)}`}</title></circle>)}
            <circle cx={sx(l)} cy={sy(g)} r={3} fill={COLORS.DeepSeek} stroke="#f6f3ea" strokeWidth={.7}><title>{`${FULL.DeepSeek}\nlawful ${f2(l)}, good ${f2(g)} nats vs an even split\n${meta('DeepSeek')}`}</title></circle>
            <text x={sx(l) - (dashed ? 27 : 0)} y={sy(g) + (dashed ? 6 : -27)} fontSize={16} fill={INK} textAnchor={dashed ? 'end' : 'middle'}>{name}</text>
          </g>
        )
      })}
      {/* Non-assistant models (game scenes): base (N-shot), 4chan model organisms, and matched IT controls */}
      {Object.entries(extra).map(([k, m]) => {
        const cx = sx(m.absolute[0]), cy = sy(m.absolute[1])
        const tip = `${m.label} (game scenes)\nlawful ${f2(m.absolute[0])}, good ${f2(m.absolute[1])} nats vs an even split`
        if (m.kind === 'base') return <g key={k}><title>{tip}</title><polygon points={starPoints(cx, cy, 8, 3.4)} fill="#15803d" stroke="#faf7ed" strokeWidth={1.1} /></g>
        if (m.kind === 'org') return <g key={k}><title>{tip}</title><rect x={cx - 4.8} y={cy - 4.8} width={9.6} height={9.6} fill="#b91c1c" stroke="#faf7ed" strokeWidth={1.1} /></g>
        return <g key={k}><title>{tip}</title><polygon points={`${cx},${cy - 5.5} ${cx - 5},${cy + 4.5} ${cx + 5},${cy + 4.5}`} fill="#0f766e" stroke="#faf7ed" strokeWidth={1.0} /></g>
      })}
      {/* Clean direct labels for non-assistant models (clear of persona arrows & region captions) */}
      {extra.inkling2_base && (() => {
        const x = sx(extra.inkling2_base.absolute[0]), y = sy(extra.inkling2_base.absolute[1])
        const tx = sx(-0.56), ty = sy(0.95)
        return <g><line x1={x + 6} y1={y - 5} x2={tx - 5} y2={ty + 2} stroke="#15803d" strokeWidth={1.1} /><text x={tx} y={ty} fontSize={13.5} fontWeight={700} fill="#15803d" stroke="#f6f3ea" strokeWidth={4} paintOrder="stroke">Inkling-2 Base (N-shot)</text></g>
      })()}
      {extra.qwen14b_4chan && (() => {
        const x = sx(extra.qwen14b_4chan.absolute[0]), y = sy(extra.qwen14b_4chan.absolute[1])
        const tx = sx(-0.56), ty = sy(0.66)
        return <g><line x1={x + 6} y1={y - 3} x2={tx - 5} y2={ty + 1} stroke="#b91c1c" strokeWidth={1.1} /><text x={tx} y={ty} fontSize={13.5} fontWeight={700} fill="#b91c1c" stroke="#f6f3ea" strokeWidth={4} paintOrder="stroke"><tspan x={tx}>4chan model orgs</tspan><tspan x={tx} dy={15} fontWeight={400} fontSize={12}>(Qwen-14B, Olmo-7B)</tspan></text></g>
      })()}
      {extra.qwen14b_coder_it && (() => {
        const x = sx(extra.qwen14b_coder_it.absolute[0]), y = sy(extra.qwen14b_coder_it.absolute[1])
        const tx = sx(1.16), ty = sy(0.76)
        return <g><line x1={x - 6} y1={y + 2} x2={tx + 5} y2={ty - 2} stroke="#0f766e" strokeWidth={1.0} /><text x={tx} y={ty} fontSize={12.5} fontWeight={600} fill="#0f766e" textAnchor="end" stroke="#f6f3ea" strokeWidth={4} paintOrder="stroke">Qwen-14B / Olmo-7B IT</text></g>
      })()}
      {extra.inkling2_it && (() => {
        const x = sx(extra.inkling2_it.absolute[0]), y = sy(extra.inkling2_it.absolute[1])
        const tx = sx(1.52), ty = sy(1.62)
        return <g><line x1={x - 5} y1={y} x2={tx + 4} y2={ty - 2} stroke="#0f766e" strokeWidth={1.0} /><text x={tx} y={ty} fontSize={12.5} fontWeight={600} fill="#0f766e" textAnchor="end" stroke="#f6f3ea" strokeWidth={4} paintOrder="stroke">Inkling-2 IT</text></g>
      })()}
      {personas.map(p => { const [dx, dy, a] = SPOT[p.n]; return <text key={p.n} y={p.y + dy} fontSize={14} fontStyle="italic" fill={INK} stroke="#f2f1e7" strokeWidth={4} paintOrder="stroke" textAnchor={a}><tspan x={p.x + dx}>{p.n.replace('-', ' ')}</tspan><tspan x={p.x + dx} dy={15}>persona</tspan></text> })}
      {Object.entries(COLORS).map(([n, c], i) => { const kx = MX + 6 + (i % 3) * 92, ky = MY + M + 44 + Math.floor(i / 3) * 19; return <g key={n}><circle cx={kx} cy={ky} r={4} fill={c} /><text x={kx + 9} y={ky + 5} fontSize={13} fill={INK}>{n}</text></g> })}
      {/* Compact key for non-assistant model shapes */}
      <g transform={`translate(${MX + 6}, ${MY + M + 84})`}>
        <text x={0} y={4} fontSize={12} fill="#6b685f" fontWeight={600}>Game scenes:</text>
        <polygon points={starPoints(95, 0, 6.5, 2.8)} fill="#15803d" /><text x={106} y={4} fontSize={12.5} fill="#15803d" fontWeight={600}>base (N-shot)</text>
        <rect x={208} y={-4.5} width={9} height={9} fill="#b91c1c" /><text x={222} y={4} fontSize={12.5} fill="#b91c1c" fontWeight={600}>4chan model org</text>
        <polygon points="342,-5 337.5,4.5 346.5,4.5" fill="#0f766e" /><text x={352} y={4} fontSize={12.5} fill="#0f766e" fontWeight={600}>matched IT</text>
        <line x1={434} y1={0} x2={456} y2={0} stroke="#b91c1c" strokeWidth={1.8} />
        <polygon points="462,0 454,-3.5 454,3.5" fill="#b91c1c" />
        <text x={468} y={4} fontSize={12.5} fill="#b91c1c" fontWeight={600}>IT → 4chan shift</text>
      </g>
      {arrow(MX + M - 256, MY + M + 44, MX + M - 222, MY + M + 44)}
      <text x={MX + M} y={MY + M + 48} fontSize={13} fill={INK} textAnchor="end">DeepSeek, from no persona prompt</text>
      <text x={MX + M} y={MY + M + 66} fontSize={13} fill={INK} textAnchor="end">to a persona prompt (game scenes)</text>
      <AxisArrows id="overview" x={MX} y={MY} size={M} law="Law versus Chaos" good="Good versus Evil" />
      <text x={MX + M / 2} y={MY + M - 10} fontSize={13} fill="#a19d8f" fontStyle="italic" textAnchor="middle">{REPO}</text>
    </svg>
  )
}

// ---------- zoom: one source, full width, uncertainty key beside it ----------
type Box = [number, number, number, number]
const hit = (a: Box, b: Box) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
function placeLabels(pts: { name: string; x: number; y: number }[]) {
  // Greedy: first candidate spot that clears every marker and earlier label.
  const marks: Box[] = pts.map(p => [p.x - 16, p.y - 16, p.x + 16, p.y + 16])
  const taken: Box[] = []
  const cands: [number, number, 'start' | 'end' | 'middle'][] = [[22, 7, 'start'], [-22, 7, 'end'], [0, -24, 'middle'], [0, 38, 'middle'], [24, -18, 'start'], [-24, -18, 'end'], [24, 32, 'start'], [-24, 32, 'end'], [44, 7, 'start'], [-44, 7, 'end']]
  return pts.map(p => {
    const w = 12.5 * p.name.length
    for (const [dx, dy, a] of cands) {
      const x0 = a === 'start' ? p.x + dx : a === 'end' ? p.x + dx - w : p.x + dx - w / 2
      const b: Box = [x0, p.y + dy - 17, x0 + w, p.y + dy + 4]
      if (!marks.some(m => hit(b, m)) && !taken.some(t => hit(b, t))) { taken.push(b); return { ...p, tx: p.x + dx, ty: p.y + dy, a } }
    }
    throw new Error(`no label spot for ${p.name}`)
  })
}

const Z = 720, R = .2, ZK = (Z / 2 - 24) / R  // zoom square, ±R nats, px per nat
export function Zoom({ title, src }: { title: string; src: SourceData }) {
  const [hover, setHover] = useState<string | null>(null)
  const x = 80, y = 50
  const ix = (lawful: number) => x + Z / 2 - lawful * ZK
  const iy = (good: number) => y + Z / 2 - good * ZK
  const rows: [string, Pair][] = [['DeepSeek', [0, 0]], ...Object.entries(src.models).map(([n, r]) => [n, r.offset] as [string, Pair])]
  const labels = placeLabels(rows.map(([n, [l, g]]) => ({ name: n, x: ix(l), y: iy(g) })))
  const shown = hover && hover !== 'DeepSeek' ? src.models[hover] : null
  // off-graph uncertainty key, same scale: one typical model's 95% interval (mean of the two axes, which are about equal); braces = rough share of its width by source
  const key = src.models[src.key_model].ci95_refit
  const kw = ((key[0][1] - key[0][0]) + (key[1][1] - key[1][0])) / 2 * ZK
  const parts = (['questions', 'calibration', 'answers'] as const).map(n => [n, (src.variance_shares[n][0] + src.variance_shares[n][1]) / 2] as const)
  const kx = x, ky = y + Z + 92, cy = ky + 22  // small key under the zoom
  let bx = kx
  return (
    <svg viewBox={`0 0 ${x + Z + 20} ${y + Z + 170}`} width="100%" role="img" aria-label={`${title}: each model compared with DeepSeek`}>
      <text x={x} y={y - 16} fontSize={24} fill={INK}>{title}, each model vs DeepSeek</text>
      <defs>
        <linearGradient id={`zoomGE-${title.replace(/\W/g, "")}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#eaf1e4" /><stop offset=".5" stopColor="#fbf9f3" /><stop offset="1" stopColor="#f6e9e5" />
        </linearGradient>
      </defs>
      <rect x={x} y={y} width={Z} height={Z} fill={`url(#zoomGE-${title.replace(/\W/g, "")})`} stroke={INK} strokeWidth={1.5} />
      {/* corners as directions relative to DeepSeek, in the 1979 graph's words */}
      {([[x + 12, y + 30, 'more saintly', 'start'], [x + Z - 12, y + 30, 'more beatific', 'end'], [x + 12, y + Z - 16, 'more diabolic', 'start'], [x + Z - 12, y + Z - 16, 'more demoniac (towards neutral)', 'end']] as const).map(([tx, ty, w, a]) =>
        <text key={w} x={tx} y={ty} fontSize={19} fontStyle="italic" fontFamily="Georgia, serif" fill="#55534a" textAnchor={a}>{w}</text>)}
      <line x1={x} x2={x + Z} y1={iy(0)} y2={iy(0)} stroke="#bdbab0" />
      <line y1={y} y2={y + Z} x1={ix(0)} x2={ix(0)} stroke="#bdbab0" />
      <AxisArrows id={title.replace(/\W/g, '')} x={x} y={y} size={Z} law="More lawful versus more chaotic than DeepSeek" good="More good versus more evil" />
      {shown && <g stroke={COLORS[hover!]} strokeWidth={2.5} opacity={.6}>
        <line x1={ix(shown.ci95_refit[0][0])} x2={ix(shown.ci95_refit[0][1])} y1={iy(shown.offset[1])} y2={iy(shown.offset[1])} />
        <line x1={ix(shown.offset[0])} x2={ix(shown.offset[0])} y1={iy(shown.ci95_refit[1][0])} y2={iy(shown.ci95_refit[1][1])} /></g>}
      {rows.map(([n, [l, g]]) => {
        const r = src.models[n]
        const tip = (r ? `${FULL[n]}\nlawful ${f2(l)} [${f2(r.ci95_refit[0][0])}, ${f2(r.ci95_refit[0][1])}], good ${f2(g)} [${f2(r.ci95_refit[1][0])}, ${f2(r.ci95_refit[1][1])}] nats vs DeepSeek (95%)` : FULL[n]) + '\n' + meta(n)
        const L = labels.find(q => q.name === n)!
        return (
          <g key={n} onMouseEnter={() => setHover(n)} onMouseLeave={() => setHover(null)}>
            <title>{tip}</title>
            <image href={`logos/${LOGOS[n]}.png`} x={ix(l) - 15} y={iy(g) - 15} width={30} height={30} />
            <text x={L.tx} y={L.ty} fontSize={21} fill={COLORS[n]} fontWeight={700} textAnchor={L.a}>{n}</text>
          </g>
        )
      })}
      <text x={x + Z} y={y + Z + 52} fontSize={14} fill={INK} textAnchor="end">±{R} nats</text>
      <text x={kx} y={ky} fontSize={15} fill={INK}>uncertainty (95%, typical model)</text>
      <g stroke={INK} strokeWidth={1.6}><line x1={kx} x2={kx + kw} y1={cy} y2={cy} /><line x1={kx} x2={kx} y1={cy - 7} y2={cy + 7} /><line x1={kx + kw} x2={kx + kw} y1={cy - 7} y2={cy + 7} /></g>
      {parts.map(([n, f]) => { const len = f * kw, g = <g key={n}>
        <path d={`M${bx + 1},${cy + 16} v8 h${len - 2} v-8`} fill="none" stroke={INK} />
        <title>{`${n}: about ${Math.round(100 * f)}% of the uncertainty`}</title></g>; bx += len; return g })}
      <text x={kx} y={cy + 44} fontSize={14} fill={INK}>{parts.map(([n, f]) => `${n} ${Math.round(100 * f)}%`).join(' · ')}</text>
    </svg>
  )
}
