import {
  Button,
  Callout,
  Card,
  CardBody,
  CardHeader,
  Divider,
  Grid,
  H1,
  H2,
  Pill,
  Row,
  Stack,
  Stat,
  Table,
  Text,
  Toggle,
  useCanvasState,
  useHostTheme,
  useMemo,
} from "cursor/canvas";

const THETA = 4;
const N_MAX = 1024;

type Model = {
  n: number;
  P: number;
  m: number;
  z: number[];
  p: number[];
  omega: number[];
  sel: number[];
  meanW: number;
  selMean: number;
  selSd: number;
  bestK: number;
  bestOmega: number;
  pBest: number;
  selBest: number;
  nearPeak: number;
  onClass: boolean;
  D: number;
  C: number;
  eta: number;
  fitTerm: number;
  rarity: number;
};

const FD_ORDER = 8;
const FD_W: number[] = (() => {
  const fact = (x: number) => {
    let f = 1;
    for (let i = 2; i <= x; i++) f *= i;
    return f;
  };
  const p = FD_ORDER;
  const w: number[] = [];
  for (let j = 1; j <= p; j++) {
    w.push(((j % 2 === 1 ? 1 : -1) * fact(p) ** 2) / (j * fact(p - j) * fact(p + j)));
  }
  return w;
})();

// Expected class frequencies under ψ* ∝ W^{2N} Dir(θ p):
//   E_ψ[Y_k] = α_k Σ_{i≤m} ω_k^{m−i} u_i / ((θ+m) u_m),   u_i = [t^i] Π_j (1−ω_j t)^{−α_j}.
// Every term is positive, so plain doubles are stable here.
function solve(n: number, N: number, vs: number, zStar: number): Model {
  const m = Math.round(2 * N);
  const P = n + 1;
  const sq = Math.sqrt(n);
  const z: number[] = [];
  const p: number[] = [];
  const logw: number[] = [];
  let lb = 0;
  for (let k = 0; k <= n; k++) {
    if (k > 0) lb += Math.log((n - k + 1) / k);
    z.push((k - n / 2) / sq);
    p.push(Math.exp(lb - n * Math.LN2));
    logw.push(-((z[k] - zStar) ** 2) / (2 * vs));
  }
  let mx = -Infinity;
  for (const v of logw) mx = Math.max(mx, v);
  const omega = logw.map((v) => Math.exp(v - mx));
  const alpha = p.map((v) => THETA * v);

  const top = m + FD_ORDER;
  const kappa = new Float64Array(top + 1);
  for (let k = 0; k <= n; k++) {
    if (alpha[k] < 1e-300) continue;
    let w = 1;
    for (let r = 1; r <= top; r++) {
      w *= omega[k];
      if (w < 1e-300) break;
      kappa[r] += alpha[k] * w;
    }
  }
  const u = new Float64Array(top + 1);
  u[0] = 1;
  for (let i = 1; i <= top; i++) {
    let s = 0;
    for (let r = 1; r <= i; r++) s += kappa[r] * u[i - r];
    u[i] = s / i;
  }
  const denom = (THETA + m) * u[m];
  const sel = omega.map((w, k) => {
    let acc = u[0];
    for (let i = 1; i <= m; i++) acc = acc * w + u[i];
    return (alpha[k] * acc) / denom;
  });

  // log Z_s = log E_φ[W^s] = log(s!/(θ)_s) + log u_s, with ω scaled so max ω = 1.
  const logRatio = new Float64Array(top + 1);
  for (let s = 1; s <= top; s++) logRatio[s] = logRatio[s - 1] + Math.log(s / (THETA + s - 1));
  const logZ = (s: number) => logRatio[s] + Math.log(u[s]);
  let eLogW = 0;
  for (let j = 1; j <= FD_ORDER; j++) eLogW += FD_W[j - 1] * (logZ(m + j) - logZ(m - j));
  // E_ψ[Σ Y_k ω_k log ω_k / W] = Σ_k α_k ω_k log ω_k Σ_{i<m} ω_k^{m−1−i} u_i / (m u_m)
  let eA = 0;
  for (let k = 0; k <= n; k++) {
    if (alpha[k] < 1e-300 || omega[k] === 0) continue;
    let acc = u[0];
    for (let i = 1; i < m; i++) acc = acc * omega[k] + u[i];
    eA += alpha[k] * omega[k] * (logw[k] - mx) * acc;
  }
  eA /= m * u[m];
  const fitTerm = (m * eLogW) / Math.LN2;
  const rarity = -logZ(m) / Math.LN2;
  const D = fitTerm + rarity;
  const C = (eA - eLogW) / Math.LN2;

  let selMean = 0;
  let selM2 = 0;
  for (let k = 0; k <= n; k++) {
    selMean += sel[k] * z[k];
    selM2 += sel[k] * z[k] * z[k];
  }
  let bestK = 0;
  for (let k = 1; k <= n; k++) if (logw[k] > logw[bestK]) bestK = k;
  const halfWidth = Math.sqrt(2 * vs * Math.LN2);
  let nearPeak = 0;
  for (let k = 0; k <= n; k++) if (Math.abs(z[k] - zStar) < halfWidth) nearPeak++;

  return {
    n,
    P,
    m,
    z,
    p,
    omega: logw.map((v) => Math.exp(v)),
    sel,
    meanW: (((m + 1) * u[m + 1]) / denom) * Math.exp(mx),
    selMean,
    selSd: Math.sqrt(Math.max(selM2 - selMean * selMean, 0)),
    bestK,
    bestOmega: Math.exp(mx),
    pBest: p[bestK],
    selBest: sel[bestK],
    nearPeak,
    onClass: Math.abs(z[bestK] - zStar) < 1e-9,
    D,
    C,
    eta: D / (N * C),
    fitTerm: fitTerm + (m * mx) / Math.LN2,
    rarity: rarity - (m * mx) / Math.LN2,
  };
}

function fmt(x: number, d = 3): string {
  if (!Number.isFinite(x)) return "—";
  if (x !== 0 && (Math.abs(x) < 1e-3 || Math.abs(x) >= 1e4)) return x.toExponential(2);
  return x.toFixed(d);
}

function Slider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  display,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  display: string;
}) {
  const theme = useHostTheme();
  return (
    <Stack gap={4}>
      <Row justify="space-between">
        <Text size="small" tone="secondary">
          {label}
        </Text>
        <Text size="small" weight="semibold">
          {display}
        </Text>
      </Row>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e: { currentTarget: { value: string } }) => onChange(Number(e.currentTarget.value))}
        style={{ width: "100%", accentColor: theme.accent.primary }}
      />
    </Stack>
  );
}

function DistributionPlot({
  model,
  zStar,
  vs,
  density,
  logY,
  fullRange,
  showSelected,
}: {
  model: Model;
  zStar: number;
  vs: number;
  density: boolean;
  logY: boolean;
  fullRange: boolean;
  showSelected: boolean;
}) {
  const theme = useHostTheme();
  const W = 760;
  const H = 320;
  const L = 58;
  const R = 52;
  const T = 14;
  const B = 40;
  const pw = W - L - R;
  const ph = H - T - B;

  const half = Math.sqrt(model.n) / 2;
  const xLo = fullRange ? -half - 0.25 : -2;
  const xHi = fullRange ? half + 0.25 : 2;
  const xs = (x: number) => L + ((x - xLo) / (xHi - xLo)) * pw;

  const scale = density ? Math.sqrt(model.n) : 1;
  const neu = model.p.map((v) => v * scale);
  const sel = model.sel.map((v) => v * scale);
  const normalPdf = (x: number) => (2 / Math.sqrt(2 * Math.PI)) * Math.exp(-2 * x * x);

  const visible: number[] = [];
  model.z.forEach((zz, k) => {
    if (zz >= xLo && zz <= xHi) visible.push(k);
  });
  let yMax = 0;
  for (const k of visible) {
    yMax = Math.max(yMax, neu[k]);
    if (showSelected) yMax = Math.max(yMax, sel[k]);
  }
  if (density) yMax = Math.max(yMax, normalPdf(0));
  yMax *= 1.08;
  const yMin = logY ? Math.max(yMax * 1e-7, 1e-12) : 0;
  const ys = (y: number) => {
    if (logY) {
      const v = Math.max(y, yMin);
      return T + ph - ((Math.log10(v) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin))) * ph;
    }
    return T + ph - (y / yMax) * ph;
  };
  const yFit = (w: number) => T + ph - w * ph;

  const spacingPx = (pw / (xHi - xLo)) / Math.sqrt(model.n);
  const bars = spacingPx >= 5;

  const yTicks: number[] = [];
  if (logY) {
    for (let e = Math.ceil(Math.log10(yMin)); e <= Math.floor(Math.log10(yMax)); e++) yTicks.push(10 ** e);
  } else {
    const raw = yMax / 4;
    const mag = 10 ** Math.floor(Math.log10(raw));
    const stepY = [1, 2, 2.5, 5, 10].map((s) => s * mag).find((s) => s >= raw) ?? raw;
    for (let y = 0; y <= yMax + 1e-12; y += stepY) yTicks.push(y);
  }
  const xStep = xHi - xLo > 8 ? 2 : xHi - xLo > 4 ? 1 : 0.5;
  const xTicks: number[] = [];
  for (let x = Math.ceil(xLo / xStep) * xStep; x <= xHi + 1e-9; x += xStep) xTicks.push(Number(x.toFixed(6)));

  const neutralColor = theme.text.tertiary;
  const selectedColor = theme.accent.primary;
  const fitnessColor = theme.chart.palette.deepOrange;

  const fitnessPath = Array.from({ length: 241 }, (_, i) => {
    const x = xLo + ((xHi - xLo) * i) / 240;
    const w = Math.exp(-((x - zStar) ** 2) / (2 * vs));
    return `${i === 0 ? "M" : "L"}${xs(x).toFixed(1)},${yFit(w).toFixed(1)}`;
  }).join(" ");
  const normalPath = Array.from({ length: 241 }, (_, i) => {
    const x = xLo + ((xHi - xLo) * i) / 240;
    return `${i === 0 ? "M" : "L"}${xs(x).toFixed(1)},${ys(normalPdf(x)).toFixed(1)}`;
  }).join(" ");
  const linePath = (vals: number[]) =>
    visible.map((k, i) => `${i === 0 ? "M" : "L"}${xs(model.z[k]).toFixed(1)},${ys(vals[k]).toFixed(1)}`).join(" ");

  const barW = Math.max(Math.min(spacingPx * 0.7, 26), 2);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block" }}>
      {yTicks.map((y) => (
        <g key={`y${y}`}>
          <line x1={L} x2={L + pw} y1={ys(y)} y2={ys(y)} stroke={theme.stroke.tertiary} strokeWidth={1} />
          <text x={L - 6} y={ys(y) + 4} textAnchor="end" fontSize={11} fill={theme.text.tertiary}>
            {logY ? `1e${Math.round(Math.log10(y))}` : fmt(y, y < 1 ? 2 : 1)}
          </text>
        </g>
      ))}
      {[0, 0.5, 1].map((w) => (
        <text key={`w${w}`} x={L + pw + 6} y={yFit(w) + 4} fontSize={11} fill={fitnessColor}>
          {w}
        </text>
      ))}
      {xTicks.map((x) => (
        <g key={`x${x}`}>
          <line x1={xs(x)} x2={xs(x)} y1={T + ph} y2={T + ph + 4} stroke={theme.stroke.secondary} />
          <text x={xs(x)} y={T + ph + 17} textAnchor="middle" fontSize={11} fill={theme.text.tertiary}>
            {x}
          </text>
        </g>
      ))}
      <line x1={L} x2={L + pw} y1={T + ph} y2={T + ph} stroke={theme.stroke.secondary} />
      <line x1={xs(zStar)} x2={xs(zStar)} y1={T} y2={T + ph} stroke={fitnessColor} strokeDasharray="2 3" strokeWidth={1} />

      {bars
        ? visible.map((k) => (
            <rect
              key={`n${k}`}
              x={xs(model.z[k]) - barW / 2}
              y={ys(neu[k])}
              width={barW}
              height={Math.max(T + ph - ys(neu[k]), 0)}
              fill={neutralColor}
              opacity={0.35}
            />
          ))
        : (
          <path d={linePath(neu)} fill="none" stroke={neutralColor} strokeWidth={1.6} />
        )}

      {density && <path d={normalPath} fill="none" stroke={neutralColor} strokeWidth={1.2} strokeDasharray="5 4" />}

      <path d={fitnessPath} fill="none" stroke={fitnessColor} strokeWidth={1.6} strokeDasharray="6 4" />

      {showSelected &&
        (bars ? (
          visible.map((k) => (
            <g key={`s${k}`}>
              <line
                x1={xs(model.z[k])}
                x2={xs(model.z[k])}
                y1={T + ph}
                y2={ys(sel[k])}
                stroke={selectedColor}
                strokeWidth={1.6}
              />
              <circle cx={xs(model.z[k])} cy={ys(sel[k])} r={3} fill={selectedColor} />
            </g>
          ))
        ) : (
          <path d={linePath(sel)} fill="none" stroke={selectedColor} strokeWidth={1.8} />
        ))}

      <text x={L + pw / 2} y={H - 4} textAnchor="middle" fontSize={12} fill={theme.text.secondary}>
        phenotype z = (k − n/2)/√n
      </text>
      <text
        x={14}
        y={T + ph / 2}
        textAnchor="middle"
        fontSize={12}
        fill={theme.text.secondary}
        transform={`rotate(-90 14 ${T + ph / 2})`}
      >
        {density ? "density per unit z (frequency × √n)" : "frequency of class k"}
      </text>
      <text
        x={W - 8}
        y={T + ph / 2}
        textAnchor="middle"
        fontSize={12}
        fill={fitnessColor}
        transform={`rotate(90 ${W - 8} ${T + ph / 2})`}
      >
        fitness ω(z)
      </text>
    </svg>
  );
}

function LatticeStrip({ model, zStar, fullRange }: { model: Model; zStar: number; fullRange: boolean }) {
  const theme = useHostTheme();
  const W = 760;
  const H = 46;
  const L = 58;
  const R = 52;
  const pw = W - L - R;
  const half = Math.sqrt(model.n) / 2;
  const xLo = fullRange ? -half - 0.25 : -2;
  const xHi = fullRange ? half + 0.25 : 2;
  const xs = (x: number) => L + ((x - xLo) / (xHi - xLo)) * pw;
  const ks = model.z.map((_, k) => k).filter((k) => model.z[k] >= xLo && model.z[k] <= xHi);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block" }}>
      <line x1={L} x2={L + pw} y1={30} y2={30} stroke={theme.stroke.secondary} />
      {ks.map((k) => {
        const h = 4 + 20 * model.omega[k] / model.bestOmega;
        const best = k === model.bestK;
        return (
          <line
            key={k}
            x1={xs(model.z[k])}
            x2={xs(model.z[k])}
            y1={30}
            y2={30 - h}
            stroke={best ? theme.accent.primary : theme.text.tertiary}
            strokeWidth={best ? 2.4 : 1}
          />
        );
      })}
      <line x1={xs(zStar)} x2={xs(zStar)} y1={4} y2={34} stroke={theme.chart.palette.deepOrange} strokeDasharray="2 3" />
      <text x={L} y={43} fontSize={11} fill={theme.text.tertiary}>
        class positions z_k, height ∝ ω_k (best class highlighted, dashed line = z*)
      </text>
    </svg>
  );
}

export default function PhenotypeDistributionVsN() {
  const theme = useHostTheme();
  const [n, setN] = useCanvasState("n", 16);
  const [N, setNpop] = useCanvasState("Npop", 50);
  const [vs, setVs] = useCanvasState("vs", 0.0625);
  const [zStar, setZStar] = useCanvasState("zStar", 0);
  const [density, setDensity] = useCanvasState("density", true);
  const [logY, setLogY] = useCanvasState("logY", false);
  const [fullRange, setFullRange] = useCanvasState("fullRange", false);
  const [showSelected, setShowSelected] = useCanvasState("showSelected", true);

  const model = useMemo(() => solve(n, N, vs, zStar), [n, N, vs, zStar]);

  const tableNs = [4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 128, 129, 256, 512];
  const rows = useMemo(
    () =>
      tableNs.map((nn) => {
        const r = solve(nn, N, vs, zStar);
        return [
          String(nn),
          String(nn + 1),
          fmt(1 / Math.sqrt(nn), 3),
          fmt(Math.sqrt(nn) / 2, 2),
          String(r.nearPeak),
          fmt(r.bestOmega, 3),
          fmt(r.pBest, 3),
          fmt(r.selBest, 3),
          fmt(r.meanW, 4),
          fmt(r.D, 3),
          fmt(r.C, 5),
          fmt(r.eta, 3),
        ];
      }),
    [N, vs, zStar],
  );

  const logSlider = Math.log2(n);
  const vsOptions = [0.02, 0.0625, 0.25, 1];

  return (
    <Stack gap={20} style={{ padding: 4 }}>
      <Stack gap={6}>
        <H1>Phenotype distribution as the number of loci grows</H1>
        <Text tone="secondary">
          Genotypes are binary strings of length n. Phenotype class k = Hamming weight, z = (k − n/2)/√n, so there are
          P = n + 1 classes. Neutral class weights p_k = C(n,k)/2^n; the selected equilibrium is ψ* ∝ W^(2N) Dir(θ p) with
          θ = 4 and Gaussian fitness ω(z) = exp(−(z − z*)²/(2V_s)).
        </Text>
      </Stack>

      <Grid columns="minmax(0, 1fr) 260px" gap={20} align="start">
        <Stack gap={8}>
          <Row gap={16} wrap>
            <Row gap={6} align="center">
              <svg width={18} height={10}>
                <rect x={0} y={1} width={18} height={8} fill={theme.text.tertiary} opacity={0.35} />
              </svg>
              <Text size="small" tone="secondary">
                neutral p_k (mutation only)
              </Text>
            </Row>
            {showSelected && (
              <Row gap={6} align="center">
                <svg width={18} height={10}>
                  <line x1={0} x2={18} y1={5} y2={5} stroke={theme.accent.primary} strokeWidth={2} />
                </svg>
                <Text size="small" tone="secondary">
                  selected E_ψ*[Y_k]
                </Text>
              </Row>
            )}
            <Row gap={6} align="center">
              <svg width={18} height={10}>
                <line x1={0} x2={18} y1={5} y2={5} stroke={theme.chart.palette.deepOrange} strokeWidth={2} strokeDasharray="5 3" />
              </svg>
              <Text size="small" tone="secondary">
                fitness ω(z), right axis
              </Text>
            </Row>
            {density && (
              <Row gap={6} align="center">
                <svg width={18} height={10}>
                  <line x1={0} x2={18} y1={5} y2={5} stroke={theme.text.tertiary} strokeWidth={1.4} strokeDasharray="4 3" />
                </svg>
                <Text size="small" tone="secondary">
                  limit N(0, 1/4)
                </Text>
              </Row>
            )}
          </Row>
          <DistributionPlot
            model={model}
            zStar={zStar}
            vs={vs}
            density={density}
            logY={logY}
            fullRange={fullRange}
            showSelected={showSelected}
          />
          <LatticeStrip model={model} zStar={zStar} fullRange={fullRange} />
          <Text size="small" tone="tertiary">
            Computed in the canvas: exact Dirichlet moments, all-positive recurrence. E_ψ*[Y_k] is the expected class frequency at
            equilibrium (averaged over populations). β = 1; only β/V_s matters.
          </Text>
        </Stack>

        <Stack gap={16}>
          <Stack gap={6}>
            <Slider
              label="n loci (log scale)"
              value={logSlider}
              min={0}
              max={Math.log2(N_MAX)}
              step={0.01}
              onChange={(t) => setN(Math.max(1, Math.min(N_MAX, Math.round(2 ** t))))}
              display={`n = ${n},  P = ${n + 1}`}
            />
            <Row gap={6}>
              <Button variant="secondary" onClick={() => setN(Math.max(1, n - 1))}>
                n − 1
              </Button>
              <Button variant="secondary" onClick={() => setN(Math.min(N_MAX, n + 1))}>
                n + 1
              </Button>
              <Button variant="ghost" onClick={() => setN(n % 2 === 0 ? Math.min(N_MAX, n + 1) : Math.max(1, n - 1))}>
                {n % 2 === 0 ? "to odd" : "to even"}
              </Button>
            </Row>
          </Stack>

          <Slider
            label="population size N (weight W^(2N))"
            value={N}
            min={5}
            max={200}
            step={5}
            onChange={setNpop}
            display={`N = ${N}`}
          />

          <Stack gap={6}>
            <Text size="small" tone="secondary">
              fitness width V_s
            </Text>
            <Row gap={6} wrap>
              {vsOptions.map((v) => (
                <Pill key={v} active={vs === v} onClick={() => setVs(v)}>
                  {String(v)}
                </Pill>
              ))}
            </Row>
          </Stack>

          <Stack gap={6}>
            <Slider
              label="optimum z*"
              value={zStar}
              min={-1}
              max={1}
              step={0.01}
              onChange={setZStar}
              display={`z* = ${zStar.toFixed(2)}`}
            />
            <Row gap={6} wrap>
              <Pill active={zStar === 0} onClick={() => setZStar(0)}>
                z* = 0
              </Pill>
              <Pill
                active={Math.abs(zStar - (n % 2 === 0 ? 1 / (2 * Math.sqrt(n)) : 1 / Math.sqrt(n))) < 1e-6}
                onClick={() =>
                  setZStar(Number((n % 2 === 0 ? 1 / (2 * Math.sqrt(n)) : 1 / Math.sqrt(n)).toFixed(6)))
                }
              >
                {n % 2 === 0 ? "midway between classes" : "midway between the next classes"}
              </Pill>
            </Row>
          </Stack>

          <Divider />
          <Stack gap={8}>
            <Row justify="space-between" align="center">
              <Text size="small">show selected equilibrium</Text>
              <Toggle checked={showSelected} onChange={setShowSelected} />
            </Row>
            <Row justify="space-between" align="center">
              <Text size="small">density per unit z</Text>
              <Toggle checked={density} onChange={setDensity} />
            </Row>
            <Row justify="space-between" align="center">
              <Text size="small">log y-axis</Text>
              <Toggle checked={logY} onChange={setLogY} />
            </Row>
            <Row justify="space-between" align="center">
              <Text size="small">full range ±√n/2</Text>
              <Toggle checked={fullRange} onChange={setFullRange} />
            </Row>
          </Stack>
        </Stack>
      </Grid>

      <Stack gap={8}>
        <H2>
          Equilibrium at n = {n} (P = {n + 1})
        </H2>
        <Grid columns={3} gap={12}>
          <Stat value={`${fmt(model.D, 3)} bits`} label="information D* = 2N E_ψ*[log₂W] − log₂Z" tone="info" />
          <Stat value={`${fmt(model.C, 5)} bits`} label="cost ⟨C⟩* per generation" />
          <Stat value={fmt(model.eta, 3)} label="maintenance efficiency η = D*/(N⟨C⟩*)" tone="success" />
        </Grid>
        <Row gap={24} wrap>
          <Text size="small" tone="secondary">
            fitness term 2N E_ψ*[log₂W] = {fmt(model.fitTerm, 3)} bits
          </Text>
          <Text size="small" tone="secondary">
            rarity term −log₂Z = {fmt(model.rarity, 3)} bits
          </Text>
          <Text size="small" tone="secondary">
            weak-selection limit 4N/θ = {fmt((4 * N) / THETA, 1)}
          </Text>
        </Row>
      </Stack>

      <Grid columns={5} gap={12}>
        <Stat value={fmt(1 / Math.sqrt(n), 3)} label="class spacing Δz = 1/√n" />
        <Stat value={`±${fmt(Math.sqrt(n) / 2, 2)}`} label="phenotype range" />
        <Stat
          value={fmt(model.bestOmega, 3)}
          label={model.onClass ? "best class fitness (on z*)" : "best class fitness (off z*)"}
          tone={model.onClass ? "success" : "warning"}
        />
        <Stat value={fmt(model.pBest, 4)} label="neutral weight of best class" />
        <Stat value={fmt(model.selBest, 3)} label="selected freq. of best class" />
      </Grid>
      <Grid columns={5} gap={12}>
        <Stat value={String(model.nearPeak)} label="classes with ω > 1/2" />
        <Stat value="0.500" label="neutral sd of z (every n)" />
        <Stat value={fmt(model.selSd, 3)} label="selected sd of z" />
        <Stat value={fmt(model.selMean, 3)} label="selected mean z" />
        <Stat value={fmt(model.meanW, 4)} label="E_ψ*[W]" />
      </Grid>

      <Callout tone="info" title="What to look for">
        Neutral variance is 1/4 for every n, so in density mode the grey bars converge to the dashed Gaussian while the
        lattice gets finer. What changes with n is how many classes sit inside the fitness peak and whether one lands exactly on
        z*. For even n with z* = 0 the middle class has ω = 1 and the equilibrium piles onto it; flip to odd n and the mass
        splits between the two classes around the optimum, each with ω &lt; 1. The neutral weight of the best class shrinks like
        √(2/(πn)), so a perfect class becomes rarer as n grows while its neighbours move closer.
      </Callout>

      <Stack gap={8}>
        <H2>Same fitness landscape, different n</H2>
        <Text size="small" tone="secondary">
          Current N = {N}, V_s = {vs}, z* = {zStar.toFixed(2)}. Pairs of even and odd n show the class-on-optimum effect when
          z* = 0.
        </Text>
        <Card>
          <CardHeader>Best class, information, cost, and efficiency by n</CardHeader>
          <CardBody style={{ padding: 0 }}>
            <Table
              headers={[
                "n",
                "P",
                "Δz",
                "range ±",
                "classes ω>½",
                "best ω",
                "neutral p_best",
                "selected E[Y_best]",
                "E_ψ*[W]",
                "D* (bits)",
                "⟨C⟩* (bits)",
                "η",
              ]}
              rows={rows}
              columnAlign={Array(12).fill("right")}
              striped
            />
          </CardBody>
        </Card>
      </Stack>
    </Stack>
  );
}
