import { useMemo } from "react";
import {
  SVG_W,
  betaPdf,
  bitstring,
  fitnessFill,
  fitnessW,
  kLabelStep,
  layerTrait,
  layoutHasse,
  luminance,
  traitFill,
  traitWindow,
  type ColorBy,
  type NeutralBetaRow,
  type TraitScale,
} from "./model";

const stroke = {
  primary: "var(--stroke)",
  tertiary: "var(--stroke-muted)",
};
const text = {
  secondary: "var(--muted)",
  tertiary: "var(--faint)",
};

export function HasseDiagram({
  n,
  colorBy = "trait",
  vs = 0.0625,
  zStar = 0.5,
  traitScale = "mean",
}: {
  n: number;
  colorBy?: ColorBy;
  vs?: number;
  zStar?: number;
  traitScale?: TraitScale;
}) {
  const layout = useMemo(() => layoutHasse(n), [n]);
  const showLabels = n <= 4;
  const edgeOpacity = n <= 3 ? 0.5 : n <= 4 ? 0.38 : n <= 5 ? 0.22 : n <= 6 ? 0.14 : 0.1;
  const fontSize = n <= 2 ? 9 : n <= 3 ? 7.5 : 6;
  const labelEvery = kLabelStep(n);
  const showK = (k: number) => k === 0 || k === n || k % labelEvery === 0;
  const kTicks: number[] = [];
  for (let k = 0; k <= n; k++) if (showK(k)) kTicks.push(k);
  const kStar = traitScale === "sqrt" ? 0.5 * n + zStar * Math.sqrt(n) : zStar * n;
  const xStarLine = layout.left + Math.min(n, Math.max(0, kStar)) * layout.colGap;
  const fmtLayerZ = (k: number) => {
    if (traitScale === "sqrt") {
      const zv = layerTrait(k, n, "sqrt");
      return Math.abs(zv) < 1e-9 ? "0" : (zv > 0 ? `+${zv.toFixed(2)}` : zv.toFixed(2));
    }
    return k === 0 ? "0" : k === n ? "1" : `${k}/${n}`;
  };

  return (
    <svg
      width="100%"
      viewBox={`0 0 ${SVG_W} ${layout.height}`}
      role="img"
      aria-label={
        colorBy === "fitness"
          ? `Boolean lattice for ${n} loci, colored by stabilizing fitness`
          : `Boolean lattice for ${n} loci, Hamming weight increasing left to right`
      }
    >
      {kTicks.map((k) => {
        const x = layout.left + k * layout.colGap;
        return (
          <g key={`lab-${k}`}>
            {layout.mode === "nodes" ? (
              <line
                x1={x}
                y1={layout.top}
                x2={x}
                y2={layout.top + layout.plotH}
                stroke={stroke.tertiary}
                strokeWidth={0.5}
                opacity={0.35}
              />
            ) : null}
            {showK(k) ? (
              <text
                x={x}
                y={layout.height - (n <= 12 ? 32 : 18)}
                textAnchor="middle"
                fontSize={n <= 12 ? 10 : 8}
                fill={text.secondary}
                fontFamily="inherit"
              >
                {n <= 12 ? `k = ${k}` : k}
              </text>
            ) : null}
            {n <= 12 && showK(k) ? (
              <text
                x={x}
                y={layout.height - 18}
                textAnchor="middle"
                fontSize={10}
                fill={text.secondary}
                fontFamily="inherit"
              >
                z = {fmtLayerZ(k)}
              </text>
            ) : null}
          </g>
        );
      })}

      {layout.mode === "layers" && layout.bars && n <= 40
        ? layout.bars.slice(0, -1).map((bar, i) => {
            const nxt = layout.bars[i + 1];
            return (
              <line
                key={`e-${i}`}
                x1={bar.x}
                y1={bar.y + bar.h / 2}
                x2={nxt.x}
                y2={nxt.y + nxt.h / 2}
                stroke={stroke.primary}
                strokeWidth={1}
                opacity={0.28}
              />
            );
          })
        : layout.mode === "nodes"
          ? layout.edges.map((e, i) => (
              <line
                key={i}
                x1={e.x1}
                y1={e.y1}
                x2={e.x2}
                y2={e.y2}
                stroke={stroke.primary}
                strokeWidth={n <= 4 ? 1.1 : 0.7}
                opacity={edgeOpacity}
              />
            ))
          : null}

      {colorBy === "fitness" ? (
        <line
          x1={xStarLine}
          y1={layout.top}
          x2={xStarLine}
          y2={layout.top + layout.plotH}
          stroke={stroke.primary}
          strokeWidth={1.1}
          strokeDasharray="4 3"
          opacity={0.75}
        />
      ) : null}

      {layout.mode === "layers" && layout.bars
        ? layout.bars.map((bar) => {
            const z01 = bar.k / n;
            const z = layerTrait(bar.k, n, traitScale);
            const w = fitnessW(z, vs, zStar);
            const fill = colorBy === "fitness" ? fitnessFill(w) : traitFill(z01);
            return (
              <rect
                key={`bar-${bar.k}`}
                x={bar.x - bar.w / 2}
                y={bar.y}
                width={bar.w}
                height={bar.h}
                rx={n > 40 ? 0 : 3}
                fill={fill}
                stroke={n > 40 ? fill : stroke.primary}
                strokeWidth={n > 40 ? 0 : 0.8}
              />
            );
          })
        : Array.from(layout.pos.entries()).map(([g, p]) => {
            const z01 = p.k / n;
            const z = layerTrait(p.k, n, traitScale);
            const w = fitnessW(z, vs, zStar);
            const fill = colorBy === "fitness" ? fitnessFill(w) : traitFill(z01);
            const labelFill =
              colorBy === "fitness"
                ? luminance(fill) > 140
                  ? "black"
                  : "white"
                : z01 > 0.55
                  ? "white"
                  : "black";
            return (
              <g key={g}>
                <circle
                  cx={p.x}
                  cy={p.y}
                  r={layout.r}
                  fill={fill}
                  stroke={stroke.primary}
                  strokeWidth={n <= 4 ? 1.2 : 0.8}
                />
                {showLabels ? (
                  <text
                    x={p.x}
                    y={p.y + fontSize * 0.35}
                    textAnchor="middle"
                    fontSize={fontSize}
                    fontFamily="inherit"
                    fill={labelFill}
                  >
                    {bitstring(g, n)}
                  </text>
                ) : null}
              </g>
            );
          })}

      <text
        x={SVG_W / 2}
        y={layout.height - 4}
        textAnchor="middle"
        fontSize={10}
        fill={text.tertiary}
        fontFamily="inherit"
      >
        Hamming weight k →
      </text>
    </svg>
  );
}

export function ColorBar({ traitScale = "mean" }: { traitScale?: TraitScale }) {
  const steps = 48;
  const w = 160;
  const h = 10;
  return (
    <svg width={w + 48} height={28} aria-label="Trait color scale">
      {Array.from({ length: steps }, (_, i) => (
        <rect
          key={i}
          x={(i * w) / steps}
          y={8}
          width={w / steps + 0.4}
          height={h}
          fill={traitFill(i / (steps - 1))}
        />
      ))}
      <text x={0} y={7} fontSize={9} fill={text.secondary} fontFamily="inherit">
        {traitScale === "sqrt" ? "z = −√n/2" : "z = 0"}
      </text>
      <text x={w} y={7} fontSize={9} fill={text.secondary} fontFamily="inherit" textAnchor="end">
        {traitScale === "sqrt" ? "z = +√n/2" : "z = 1"}
      </text>
    </svg>
  );
}

export function FitnessColorBar() {
  const steps = 48;
  const w = 160;
  const h = 10;
  return (
    <svg width={w + 48} height={28} aria-label="Fitness color scale from low to high">
      {Array.from({ length: steps }, (_, i) => (
        <rect
          key={i}
          x={(i * w) / steps}
          y={8}
          width={w / steps + 0.4}
          height={h}
          fill={fitnessFill(i / (steps - 1))}
        />
      ))}
      <text x={0} y={7} fontSize={9} fill={text.secondary} fontFamily="inherit">
        low W
      </text>
      <text x={w} y={7} fontSize={9} fill={text.secondary} fontFamily="inherit" textAnchor="end">
        high W
      </text>
    </svg>
  );
}

export function FitnessProfile({
  vs,
  zStar,
  traitScale = "mean",
}: {
  vs: number;
  zStar: number;
  traitScale?: TraitScale;
}) {
  const Wsvg = 720;
  const H = 78;
  const left = 40;
  const right = 16;
  const top = 10;
  const bottom = 22;
  const innerW = Wsvg - left - right;
  const innerH = H - top - bottom;
  const { zMin, zMax } = traitWindow(traitScale);
  const span = zMax - zMin;
  const nPts = 96;
  const pts: string[] = [];
  for (let i = 0; i <= nPts; i++) {
    const u = i / nPts;
    const z = zMin + u * span;
    const w = fitnessW(z, vs, zStar);
    const x = left + u * innerW;
    const y = top + (1 - w) * innerH;
    pts.push(`${x},${y}`);
  }
  const uStar = Math.min(1, Math.max(0, (zStar - zMin) / span));
  const xStar = left + uStar * innerW;
  return (
    <svg
      width="100%"
      viewBox={`0 0 ${Wsvg} ${H}`}
      role="img"
      aria-label="Stabilizing fitness W as a function of trait z"
    >
      <text x={4} y={top + 4} fontSize={9} fill={text.tertiary} fontFamily="inherit">
        W
      </text>
      <line x1={left} y1={top} x2={left} y2={top + innerH} stroke={stroke.tertiary} strokeWidth={0.8} />
      <line
        x1={left}
        y1={top + innerH}
        x2={left + innerW}
        y2={top + innerH}
        stroke={stroke.tertiary}
        strokeWidth={0.8}
      />
      <polyline points={pts.join(" ")} fill="none" stroke="var(--fg)" strokeWidth={1.6} />
      <line
        x1={xStar}
        y1={top}
        x2={xStar}
        y2={top + innerH}
        stroke={stroke.primary}
        strokeWidth={1}
        strokeDasharray="3 3"
        opacity={0.7}
      />
      <text x={xStar} y={top + innerH + 14} textAnchor="middle" fontSize={10} fill={text.secondary} fontFamily="inherit">
        z* = {zStar.toFixed(2)}
      </text>
      <text x={left} y={H - 2} fontSize={9} fill={text.tertiary} fontFamily="inherit">
        z = {zMin}
      </text>
      <text x={left + innerW} y={H - 2} textAnchor="end" fontSize={9} fill={text.tertiary} fontFamily="inherit">
        z = {zMax > 0 && zMin < 0 ? `+${zMax}` : zMax}
      </text>
    </svg>
  );
}

function peakOf(y: number[]): number {
  let m = 1e-12;
  for (let i = 0; i < y.length; i++) if (y[i] > m) m = y[i];
  return m;
}

function scaleToPeak(y: number[], peak: number): number[] {
  const out = new Array<number>(y.length);
  for (let i = 0; i < y.length; i++) out[i] = y[i] / peak;
  return out;
}

function fmtPeak(x: number): string {
  return x >= 0.01 ? x.toFixed(3) : x.toExponential(2);
}

function binTrait(
  n: number,
  phiZ: number[],
  psiZ: number[],
  maxBins: number,
  traitScale: TraitScale = "mean",
): { u: number[]; phi: number[]; psi: number[] } {
  const m = n + 1;
  const { zMin, zMax } = traitWindow(traitScale);
  const span = zMax - zMin;
  const toU = (k: number) => (layerTrait(k, n, traitScale) - zMin) / span;
  if (m <= maxBins) {
    const u = new Array<number>(m);
    const phi = new Array<number>(m);
    const psi = new Array<number>(m);
    for (let k = 0; k < m; k++) {
      u[k] = toU(k);
      phi[k] = phiZ[k] * n;
      psi[k] = psiZ[k] * n;
    }
    return { u, phi, psi };
  }
  const u: number[] = [];
  const phi: number[] = [];
  const psi: number[] = [];
  for (let i = 0; i < maxBins; i++) {
    const k0 = Math.floor((i * m) / maxBins);
    const k1 = Math.floor(((i + 1) * m) / maxBins);
    const dk = k1 - k0;
    if (dk <= 0) continue;
    let p = 0;
    let q = 0;
    for (let k = k0; k < k1; k++) {
      p += phiZ[k];
      q += psiZ[k];
    }
    const kMid = 0.5 * (k0 + k1 - 1);
    u.push(toU(kMid));
    phi.push((p * n) / dk);
    psi.push((q * n) / dk);
  }
  return { u, phi, psi };
}

function polylinePts(
  u: number[],
  y: number[],
  left: number,
  top: number,
  innerW: number,
  innerH: number,
  ymax: number,
): string {
  const pts: string[] = [];
  for (let i = 0; i < u.length; i++) {
    const uc = Math.min(1, Math.max(0, u[i]));
    const x = left + uc * innerW;
    const yy = top + (1 - y[i] / ymax) * innerH;
    pts.push(`${x},${yy}`);
  }
  return pts.join(" ");
}

export function TraitDistPlot({
  n,
  zStar,
  phiZ,
  psiZ,
  traitScale = "mean",
}: {
  n: number;
  zStar: number;
  phiZ: number[];
  psiZ: number[];
  traitScale?: TraitScale;
}) {
  const { zMin, zMax } = traitWindow(traitScale);
  const span = zMax - zMin;
  const bins = binTrait(n, phiZ, psiZ, 64, traitScale);
  const phiPeak = peakOf(phiZ);
  const psiPeak = peakOf(psiZ);
  const phiShape = scaleToPeak(bins.phi, peakOf(bins.phi));
  const psiShape = scaleToPeak(bins.psi, peakOf(bins.psi));
  const Wsvg = 720;
  const H = 178;
  const left = 40;
  const right = 16;
  const top = 26;
  const bottom = 28;
  const innerW = Wsvg - left - right;
  const innerH = H - top - bottom;
  const uStar = Math.min(1, Math.max(0, (zStar - zMin) / span));
  const xStar = left + uStar * innerW;
  const phiPts = polylinePts(bins.u, phiShape, left, top, innerW, innerH, 1);
  const psiPts = polylinePts(bins.u, psiShape, left, top, innerW, innerH, 1);
  const u0 = Math.min(1, Math.max(0, bins.u[0] ?? 0));
  const uEnd = Math.min(1, Math.max(0, bins.u[bins.u.length - 1] ?? 1));
  const phiFill = `${left + u0 * innerW},${top + innerH} ${phiPts} ${left + uEnd * innerW},${top + innerH}`;
  const psiFill = `${left + u0 * innerW},${top + innerH} ${psiPts} ${left + uEnd * innerW},${top + innerH}`;
  return (
    <svg
      width="100%"
      viewBox={`0 0 ${Wsvg} ${H}`}
      role="img"
      aria-label="Trait-distribution shapes, each curve scaled to its own peak"
    >
      <text x={left} y={12} fontSize={11} fill={text.secondary} fontFamily="inherit">
        Shape of P(Z); each curve scaled to its own peak
      </text>
      <line
        x1={left + innerW - 300}
        y1={8}
        x2={left + innerW - 276}
        y2={8}
        stroke={text.secondary}
        strokeWidth={2}
        strokeDasharray="5 4"
      />
      <text x={left + innerW - 272} y={12} fontSize={10} fill={text.secondary} fontFamily="inherit">
        φ^Z peak height {fmtPeak(phiPeak)}
      </text>
      <line
        x1={left + innerW - 138}
        y1={8}
        x2={left + innerW - 114}
        y2={8}
        stroke="var(--accent)"
        strokeWidth={2}
      />
      <text x={left + innerW - 110} y={12} fontSize={10} fill={text.secondary} fontFamily="inherit">
        ψ^Z peak height {fmtPeak(psiPeak)}
      </text>
      <polygon points={psiFill} fill="var(--accent)" opacity={0.2} />
      <polygon points={phiFill} fill={text.tertiary} opacity={0.12} />
      <polyline points={psiPts} fill="none" stroke="var(--accent)" strokeWidth={2} />
      <polyline
        points={phiPts}
        fill="none"
        stroke={text.secondary}
        strokeWidth={2}
        strokeDasharray="5 4"
      />
      {psiPeak / phiPeak < 1.08 && phiPeak / psiPeak < 1.08 ? (
        <text
          x={left + innerW / 2}
          y={top + 16}
          textAnchor="middle"
          fontSize={10}
          fill={text.secondary}
          fontFamily="inherit"
        >
          ψ^Z ≈ φ^Z — selection is not moving the trait
        </text>
      ) : null}
      <line x1={left} y1={top} x2={left} y2={top + innerH} stroke={stroke.tertiary} strokeWidth={0.8} />
      <line
        x1={left}
        y1={top + innerH}
        x2={left + innerW}
        y2={top + innerH}
        stroke={stroke.tertiary}
        strokeWidth={0.8}
      />
      <line
        x1={xStar}
        y1={top}
        x2={xStar}
        y2={top + innerH}
        stroke={stroke.primary}
        strokeWidth={1}
        strokeDasharray="3 3"
        opacity={0.7}
      />
      <text x={4} y={top + 8} fontSize={9} fill={text.tertiary} fontFamily="inherit">
        own peak
      </text>
      <text
        x={xStar}
        y={top + innerH + 14}
        textAnchor="middle"
        fontSize={10}
        fill={text.secondary}
        fontFamily="inherit"
      >
        z* = {zStar.toFixed(2)}
      </text>
      <text x={left} y={H - 2} fontSize={9} fill={text.tertiary} fontFamily="inherit">
        z = {zMin}
      </text>
      <text x={left + innerW} y={H - 2} textAnchor="end" fontSize={9} fill={text.tertiary} fontFamily="inherit">
        z = {zMax > 0 && zMin < 0 ? `+${zMax}` : zMax}
      </text>
    </svg>
  );
}

const BETA_COLORS = [
  "#94a3b8",
  "#64748b",
  "#0284c7",
  "#2563eb",
  "#7c3aed",
  "#db2777",
];

export function NeutralBetaMarginalsPlot({
  rows,
  limitRow,
  aLo,
  bHi,
}: {
  rows: NeutralBetaRow[];
  limitRow: NeutralBetaRow;
  aLo: number;
  bHi: number;
}) {
  const Wsvg = 720;
  const H = 195;
  const left = 44;
  const right = 18;
  const top = 28;
  const bottom = 30;
  const innerW = Wsvg - left - right;
  const innerH = H - top - bottom;

  const nGrid = 120;
  const xs: number[] = [];
  for (let i = 1; i < nGrid; i++) xs.push(i / nGrid);

  const allRows = [...rows, limitRow];
  const curves = allRows.map((r) => xs.map((x) => betaPdf(x, r.aBeta, r.bBeta)));
  let yMax = 0.5;
  for (const c of curves) {
    for (const v of c) {
      if (Number.isFinite(v) && v > yMax) yMax = v;
    }
  }
  yMax = Math.min(yMax * 1.08, 12);

  const toPolyline = (vals: number[]) =>
    vals
      .map((v, idx) => {
        const x = left + xs[idx] * innerW;
        const yc = Math.min(yMax, Math.max(0, v));
        const y = top + (1 - yc / yMax) * innerH;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");

  const xMeanInf = left + limitRow.mean * innerW;

  return (
    <svg
      width="100%"
      viewBox={`0 0 ${Wsvg} ${H}`}
      role="img"
      aria-label={`Neutral Beta marginal densities of phenotype-interval frequency X_n([${aLo}, ${bHi}]) across n`}
    >
      <text x={left} y={14} fontSize={11} fill={text.secondary} fontFamily="inherit">
        {`Neutral Beta density of interval mass X_n([${aLo >= 0 ? "+" : ""}${aLo.toFixed(2)}, ${bHi >= 0 ? "+" : ""}${bHi.toFixed(2)}]) ~ Beta(α₀(n)·p_n(A), α₀(n)·(1−p_n(A)))`}
      </text>
      {rows.map((r, idx) => (
        <polyline
          key={String(r.n)}
          points={toPolyline(curves[idx])}
          fill="none"
          stroke={BETA_COLORS[idx % BETA_COLORS.length]}
          strokeWidth={r.n === 256 ? 2 : 1.35}
          opacity={0.85}
        />
      ))}
      <polyline
        points={toPolyline(curves[curves.length - 1])}
        fill="none"
        stroke="var(--fg)"
        strokeWidth={2.2}
        strokeDasharray="5 3"
      />
      <line
        x1={xMeanInf}
        y1={top}
        x2={xMeanInf}
        y2={top + innerH}
        stroke={stroke.primary}
        strokeWidth={1}
        strokeDasharray="3 3"
        opacity={0.65}
      />
      <line x1={left} y1={top} x2={left} y2={top + innerH} stroke={stroke.tertiary} strokeWidth={0.8} />
      <line
        x1={left}
        y1={top + innerH}
        x2={left + innerW}
        y2={top + innerH}
        stroke={stroke.tertiary}
        strokeWidth={0.8}
      />
      <text
        x={xMeanInf}
        y={top + innerH + 14}
        textAnchor="middle"
        fontSize={10}
        fill={text.secondary}
        fontFamily="inherit"
      >
        {`p_∞(A) = ${limitRow.mean.toFixed(3)}`}
      </text>
      <text x={left} y={H - 3} fontSize={9} fill={text.tertiary} fontFamily="inherit">
        X(A) = 0
      </text>
      <text x={left + innerW} y={H - 3} textAnchor="end" fontSize={9} fill={text.tertiary} fontFamily="inherit">
        X(A) = 1
      </text>
      <g transform={`translate(${left + innerW - 310}, ${top + 8})`}>
        {rows.map((r, idx) => (
          <g key={String(r.n)} transform={`translate(${idx * 44}, 0)`}>
            <line
              x1={0}
              y1={0}
              x2={14}
              y2={0}
              stroke={BETA_COLORS[idx % BETA_COLORS.length]}
              strokeWidth={2}
            />
            <text x={17} y={3} fontSize={9} fill={text.secondary} fontFamily="inherit">
              {`n=${r.n}`}
            </text>
          </g>
        ))}
        <g transform={`translate(${rows.length * 44}, 0)`}>
          <line
            x1={0}
            y1={0}
            x2={14}
            y2={0}
            stroke="var(--fg)"
            strokeWidth={2.2}
            strokeDasharray="3 2"
          />
          <text x={17} y={3} fontSize={9} fill={text.secondary} fontFamily="inherit">
            n→∞
          </text>
        </g>
      </g>
    </svg>
  );
}
