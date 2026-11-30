import { BarChart, Divider, Grid, H1, H2, H3, LineChart, Row, Stack, Stat, Table, Text, useCanvasState, useHostTheme } from "cursor/canvas";

const SIGMA = ["0.05", "0.15", "0.3", "0.6", "1", "2", "4"];

const PHENOTYPE = ["0", "", "", "", "", "", "", "", "8", "", "", "", "", "", "", "", "16", "", "", "", "", "", "", "", "24", "", "", "", "", "", "", "", "32"];

const P_BINOMIAL = [2.32831e-10, 7.45058e-09, 1.15484e-07, 1.15484e-06, 8.37259e-06, 4.68865e-05, 0.000211, 0.000784, 0.002449, 0.006531, 0.01502, 0.030041, 0.052571, 0.080879, 0.109765, 0.131718, 0.13995, 0.131718, 0.109765, 0.080879, 0.052571, 0.030041, 0.01502, 0.006531, 0.002449, 0.000784, 0.000211, 4.68865e-05, 8.37259e-06, 1.15484e-06, 1.15484e-07, 7.45058e-09, 2.32831e-10];

const P_UNIFORM = Array.from({ length: 33 }, () => 1 / 33);

const P_BINOMIAL_SCALED = [1.664e-9, 5.324e-8, 8.252e-7, 8.252e-6, 5.983e-5, 0.0003, 0.0015, 0.0056, 0.0175, 0.0467, 0.1073, 0.2147, 0.3756, 0.5779, 0.7843, 0.9412, 1, 0.9412, 0.7843, 0.5779, 0.3756, 0.2147, 0.1073, 0.0467, 0.0175, 0.0056, 0.0015, 0.0003, 5.983e-5, 8.252e-6, 8.252e-7, 5.324e-8, 1.664e-9];

const OMEGA_QUANTILE_SCALED = [0.0131, 0.0211, 0.0273, 0.0329, 0.0383, 0.0436, 0.0489, 0.0543, 0.0598, 0.0655, 0.0714, 0.0777, 0.0842, 0.0911, 0.0984, 0.1062, 0.1146, 0.1237, 0.1335, 0.1442, 0.1561, 0.1692, 0.1839, 0.2006, 0.2197, 0.2421, 0.2688, 0.3016, 0.3432, 0.3992, 0.481, 0.6216, 1];

const OMEGA_PEAK_SCALED = [0.0211, 0.0329, 0.0436, 0.0543, 0.0655, 0.0777, 0.0911, 0.1062, 0.1237, 0.1442, 0.1692, 0.2006, 0.2421, 0.3016, 0.3992, 0.6216, 1, 0.481, 0.3432, 0.2688, 0.2197, 0.1839, 0.1561, 0.1335, 0.1146, 0.0984, 0.0842, 0.0714, 0.0598, 0.0489, 0.0383, 0.0273, 0.0131];

const PEAK_AT = ["0", "", "", "", "4", "", "", "", "8", "", "", "", "12", "", "", "", "16", "", "", "", "20", "", "", "", "24", "", "", "", "28", "", "", "", "32"];

const ETA_BY_PEAK = [23.58, 21.1, 19.15, 17.5, 16.09, 14.87, 13.82, 12.98, 12.37, 12.0, 11.84, 11.85, 12.0, 12.28, 12.67, 13.07, 13.34, 13.35, 13.11, 12.77, 12.46, 12.25, 12.18, 12.27, 12.55, 13.08, 13.86, 14.88, 16.09, 17.5, 19.15, 21.1, 23.58];

const D_BY_PEAK = [47.65, 42.65, 38.7, 35.37, 32.52, 30.03, 27.84, 25.9, 24.13, 22.49, 20.9, 19.32, 17.75, 16.25, 14.96, 14.06, 13.7, 13.95, 14.76, 16.01, 17.51, 19.11, 20.73, 22.37, 24.06, 25.86, 27.83, 30.02, 32.52, 35.37, 38.7, 42.65, 47.65];

const C_BY_PEAK = [0.04042, 0.04042, 0.04042, 0.04042, 0.04042, 0.04039, 0.04028, 0.0399, 0.03901, 0.03747, 0.03529, 0.03261, 0.02959, 0.02647, 0.02362, 0.02151, 0.02053, 0.0209, 0.02252, 0.02507, 0.0281, 0.03119, 0.03404, 0.03647, 0.03833, 0.03954, 0.04014, 0.04036, 0.04041, 0.04042, 0.04042, 0.04042, 0.04042];

const PEAK65 = Array.from({ length: 65 }, (_, i) => (i % 8 === 0 ? String(i) : ""));

const ETA65 = [37.05, 34.26, 31.95, 29.93, 28.1, 26.44, 24.91, 23.49, 22.18, 20.95, 19.81, 18.75, 17.76, 16.85, 16.01, 15.27, 14.63, 14.08, 13.62, 13.24, 12.93, 12.68, 12.5, 12.38, 12.33, 12.34, 12.44, 12.6, 12.82, 13.09, 13.37, 13.6, 13.73, 13.73, 13.6, 13.38, 13.14, 12.91, 12.73, 12.61, 12.56, 12.59, 12.68, 12.85, 13.08, 13.38, 13.74, 14.18, 14.71, 15.32, 16.04, 16.86, 17.76, 18.75, 19.81, 20.95, 22.18, 23.49, 24.91, 26.44, 28.1, 29.93, 31.95, 34.26, 37.05];

const D65 = [79.84, 73.84, 68.86, 64.49, 60.56, 56.97, 53.68, 50.62, 47.79, 45.15, 42.69, 40.4, 38.25, 36.25, 34.38, 32.63, 30.98, 29.45, 28.0, 26.66, 25.39, 24.21, 23.08, 22.0, 20.94, 19.91, 18.89, 17.91, 16.99, 16.18, 15.54, 15.12, 14.96, 15.07, 15.44, 16.05, 16.84, 17.75, 18.74, 19.78, 20.83, 21.9, 23.0, 24.14, 25.34, 26.62, 27.97, 29.42, 30.97, 32.61, 34.37, 36.25, 38.25, 40.4, 42.69, 45.15, 47.79, 50.62, 53.68, 56.97, 60.56, 64.49, 68.86, 73.84, 79.84];

const C65 = [0.0431, 0.0431, 0.0431, 0.0431, 0.0431, 0.0431, 0.0431, 0.0431, 0.0431, 0.0431, 0.0431, 0.0431, 0.04308, 0.04304, 0.04294, 0.04273, 0.04236, 0.04182, 0.04111, 0.04026, 0.03928, 0.03817, 0.03694, 0.03554, 0.03398, 0.03226, 0.03039, 0.02844, 0.0265, 0.02473, 0.02326, 0.02224, 0.02179, 0.02195, 0.02271, 0.02398, 0.02563, 0.0275, 0.02945, 0.03137, 0.03316, 0.0348, 0.03627, 0.03758, 0.03874, 0.03978, 0.0407, 0.04149, 0.04211, 0.04257, 0.04285, 0.043, 0.04307, 0.04309, 0.0431, 0.0431, 0.0431, 0.0431, 0.0431, 0.0431, 0.0431, 0.0431, 0.0431, 0.0431, 0.0431];

const OMEGA = [0.114623, 0.184405, 0.238306, 0.287149, 0.333937, 0.380062, 0.42635, 0.473379, 0.521609, 0.571442, 0.623261, 0.677454, 0.734426, 0.794626, 0.858554, 0.926787, 1, 1.078997, 1.164749, 1.258454, 1.361607, 1.476116, 1.604463, 1.749959, 1.917145, 2.112472, 2.345492, 2.631151, 2.994579, 3.482512, 4.196287, 5.422851, 8.724252];

function fitnessAt(m: number): number[] {
  const sorted = OMEGA.slice().sort((a, b) => b - a);
  const order = Array.from({ length: 33 }, (_, j) => j).sort((a, b) => Math.abs(a - m) - Math.abs(b - m) || a - b);
  const out = Array(33).fill(0);
  order.forEach((pos, k) => {
    out[pos] = sorted[k];
  });
  return out;
}

function PeakM() {
  const theme = useHostTheme();
  const [m, setM] = useCanvasState("peakM", 16);
  const omega = fitnessAt(m);
  const order = Array.from({ length: 33 }, (_, j) => j).sort((a, b) => Math.abs(a - m) - Math.abs(b - m) || a - b);
  const far = order[32];
  return (
    <Stack gap={8}>
      <Row justify="space-between">
        <Text size="small" tone="secondary">
          phenotype m that receives the highest fitness
        </Text>
        <Text size="small" weight="semibold">
          m = {m}
        </Text>
      </Row>
      <input
        type="range"
        min={0}
        max={32}
        step={1}
        value={m}
        onChange={(e: { currentTarget: { value: string } }) => setM(Number(e.currentTarget.value))}
        style={{ width: "100%", accentColor: theme.accent.primary }}
      />
      <Text size="small" tone="secondary">
        Phenotype {m} receives ω = 8.724. Phenotype {order[1]} receives {omega[order[1]].toFixed(3)}, then phenotype {order[2]} receives {omega[order[2]].toFixed(3)}. The farthest phenotype, {far}, receives ω = {omega[far].toFixed(3)}. This m is the horizontal position on the three curves below.
      </Text>
      <Grid columns={4} gap={12}>
        <Stat value={ETA_BY_PEAK[m].toFixed(2)} label="η at this m" />
        <Stat value={D_BY_PEAK[m].toFixed(2)} label="D* (bits)" />
        <Stat value={C_BY_PEAK[m].toFixed(5)} label="⟨C⟩* (bits)" />
        <Stat value={(ETA_BY_PEAK[m] / 50).toFixed(3)} label="η / (4N/θ)" />
      </Grid>
      <LineChart
        categories={PHENOTYPE}
        beginAtZero
        yMin={0}
        yMax={9}
        height={260}
        showHoverGuide
        series={[{ name: "fitness ω", data: omega }]}
      />
      <Text size="small" tone="tertiary">
        Horizontal axis: phenotype, the number of 1s. Vertical axis: fitness ω. These are the same 33 Gaussian quantiles of log ω used in the results, mean 0 and standard deviation 1, handed out by distance from phenotype {m}.
      </Text>
      <LineChart
        categories={PHENOTYPE}
        beginAtZero
        yMin={0}
        yMax={0.16}
        height={220}
        showHoverGuide
        series={[{ name: "binomial weight p_j", data: P_BINOMIAL }]}
      />
      <Text size="small" tone="tertiary">
        Horizontal axis: phenotype, the number of 1s. Vertical axis: neutral weight p_j = C(32, j) / 2^32. This is the binomial weight used for every point of the sweep. Moving m does not change it.
      </Text>
    </Stack>
  );
}

export default function FitnessDistributionGrid() {
  return (
    <Stack gap={24}>
      <Stack gap={8}>
        <H1>Maintenance efficiency across fitness distributions</H1>
        <Text tone="secondary">
          249 equilibria from the canvas solver. Unless a row says otherwise: P = 33 phenotypes, N = 50, θ = 4, uniform neutral weights, and log-fitness quantiles. The weak-selection limit is 4N/θ = 50. σ is the standard deviation of log ω.
        </Text>
      </Stack>

      <Grid columns={4} gap={16}>
        <Stat value="50" label="weak-selection limit 4N/θ" />
        <Stat value="52.5" label="Gaussian, σ = 0.05" tone="success" />
        <Stat value="10.4" label="Gaussian, σ = 1" />
        <Stat value="7.7" label="Gaussian, σ = 4" tone="warning" />
      </Grid>

      <Stack gap={8}>
        <H2>Efficiency falls as the fitness values spread out</H2>
        <Text tone="secondary" size="small">
          The horizontal axis is the spread of the fitness values, written as the standard deviation of log ω. It is not the phenotype. Moving right means the 33 fitness values differ by more. The dashed line is the weak-selection limit, 50.
        </Text>
        <LineChart
          categories={SIGMA}
          beginAtZero={false}
          yMin={0}
          yMax={65}
          height={320}
          referenceLines={[{ value: 50, label: "4N/θ = 50", tone: "neutral" }]}
          series={[
            { name: "Gaussian", data: [52.5, 33.12, 20.93, 13.57, 10.44, 8.36, 7.7] },
            { name: "uniform", data: [45.34, 32.47, 22.86, 15.41, 11.85, 9.28, 8.26] },
            { name: "skewed +, long high tail", data: [54.93, 27.45, 17.16, 11.3, 9.01, 7.79, 7.55] },
            { name: "skewed −, long low tail", data: [41.81, 34.83, 26.75, 18.42, 14.03, 10.46, 8.73] },
            { name: "heavy-tailed t₃", data: [59.24, 33.16, 20.66, 13.26, 10.13, 8.1, 7.58] },
            { name: "two-point, 5% at the top", data: [41.09, 19.56, 12.44, 8.66, 7.48, 7.14, 7.14] },
            { name: "two-point, 85% at the top", data: [29.63, 17.34, 11.61, 7.82, 6.18, 5.27, 5.17] },
          ]}
        />
        <Text size="small" tone="tertiary">
          Horizontal axis: σ, the standard deviation of log ω across the 33 phenotypes. At 0.05 the fitnesses are almost equal. At 1 they typically differ by a factor of a few. At 4 they differ by orders of magnitude. Vertical axis: maintenance efficiency η.
        </Text>
      </Stack>

      <Stack gap={8}>
        <H2>At σ = 1, with uniform neutral weights</H2>
        <Table
          headers={["fitness distribution", "η", "D* (bits)", "⟨C⟩* (bits)", "η / 50"]}
          columnAlign={["left", "right", "right", "right", "right"]}
          rows={[
            ["skewed −, long tail of low fitness", "14.03", "17.37", "0.0248", "0.28"],
            ["bimodal, modes far apart (d = 0.95)", "12.56", "18.00", "0.0287", "0.25"],
            ["uniform", "11.85", "18.30", "0.0309", "0.24"],
            ["Gaussian", "10.44", "19.64", "0.0376", "0.21"],
            ["heavy-tailed t₃", "10.13", "19.92", "0.0393", "0.20"],
            ["skewed +, a few very fit phenotypes", "9.01", "20.27", "0.0450", "0.18"],
            ["two-point, 5% of phenotypes at the top", "7.48", "18.98", "0.0508", "0.15"],
            ["two-point, 85% of phenotypes at the top", "6.18", "2.14", "0.0069", "0.12"],
          ]}
          striped
        />
        <Text>
          η / 50 says how far a row sits from the regime in which the fitness distribution does not matter. When fitness differences are tiny, every distribution gives the same efficiency, 4N/θ. In this table that limit is 50. A ratio near 1 means the spread is still too small for the shape to show up. A ratio of 0.21 means the Gaussian keeps about a fifth of that value, and the rest is the effect of the shape. The limit is 50 on every row, so the column ranks the distributions in the same order as η. Its job is the scale: 10.44 is a fifth of the known limit.
        </Text>
        <Text>
          The ratio measures something η itself does not once N or θ changes, because the limit moves and η moves with it. Same Gaussian list, σ = 1. At N = 5 and θ = 4 the limit is 5 and η is 5.05, ratio 1.01. At N = 50 and θ = 4, η is 10.44 against a limit of 50, ratio 0.21. At N = 150 and θ = 4, η is 13.43 against a limit of 150, ratio 0.09. Reading η alone, a larger population looks more efficient. The ratio says the larger population is further below its limit. At N = 5 and θ = 16 the limit is 1.25 and η is 1.79, ratio 1.44. The limit 4N/θ is the leading term, and a very weak spread can sit a bit above it.
        </Text>
      </Stack>

      <Divider />

      <Stack gap={8}>
        <H2>More phenotypes tied at fitness 1</H2>
        <Text tone="secondary" size="small">
          P = 33, N = 50, θ = 4, uniform weights. k phenotypes have fitness exactly 1. The other 33−k phenotypes share one lower fitness. The horizontal axis is k, the number of phenotypes in the fittest class.
        </Text>
        <LineChart
          categories={["1", "2", "4", "8", "12", "16", "24", "32"]}
          beginAtZero={false}
          yMin={0}
          yMax={24}
          height={280}
          series={[
            { name: "others at 0.5", data: [20.77, 19.47, 18.05, 16.46, 15.43, 14.64, 13.47, 12.6] },
            { name: "others at 0.1", data: [9.89, 9.37, 8.8, 8.15, 7.72, 7.4, 6.9, 6.52] },
            { name: "others at 0.01", data: [7.87, 7.47, 7.03, 6.53, 6.2, 5.94, 5.56, 5.26] },
            { name: "others at 0.0001", data: [7.53, 7.14, 6.72, 6.25, 5.93, 5.69, 5.32, 5.04] },
          ]}
        />
        <Text size="small" tone="tertiary">
          Horizontal axis: number of phenotypes with fitness 1. Vertical axis: maintenance efficiency η. Each line holds the background fitness fixed.
        </Text>
      </Stack>

      <Divider />

      <Stack gap={16}>
        <H2>Where the neutral weight sits changes η, once p is not uniform</H2>
        <Stack gap={8}>
          <H3>Neutral weight p_j of each phenotype</H3>
          <LineChart
            categories={PHENOTYPE}
            beginAtZero
            height={260}
            series={[
              { name: "binomial, C(32, j) / 2^32", data: P_BINOMIAL },
              { name: "uniform, 1/33", data: P_UNIFORM },
            ]}
          />
          <Text size="small" tone="tertiary">
            Horizontal axis: phenotype, the number of 1s among 32 loci. Vertical axis: neutral weight p_j. The binomial peaks at phenotype 16 with weight 0.140. The uniform weight is 0.0303 on every phenotype.
          </Text>
        </Stack>
        <Stack gap={8}>
          <H3>Control, then the same two fitness assignments on binomial weights</H3>
          <Text size="small" tone="secondary">
            Both panels draw the same three curves. The weight curve is the neutral distribution. The other two curves are two ways of handing out one list of 33 fitness numbers. Each curve is divided by its own maximum. Horizontal axis: phenotype, the number of 1s. Vertical axis: fraction of that curve’s maximum.
          </Text>
          <Grid columns={2} gap={16}>
            <Stack gap={6}>
              <Text weight="semibold">Control: uniform weights</Text>
              <LineChart
                categories={PHENOTYPE}
                beginAtZero
                yMin={0}
                yMax={1}
                height={280}
                series={[
                  { name: "neutral weight", data: P_UNIFORM.map(() => 1) },
                  { name: "fitness, highest at 16 ones", data: OMEGA_PEAK_SCALED },
                  { name: "fitness, rising toward 32 ones", data: OMEGA_QUANTILE_SCALED },
                ]}
              />
            </Stack>
            <Stack gap={6}>
              <Text weight="semibold">Binomial weights</Text>
              <LineChart
                categories={PHENOTYPE}
                beginAtZero
                yMin={0}
                yMax={1}
                height={280}
                series={[
                  { name: "neutral weight", data: P_BINOMIAL_SCALED },
                  { name: "fitness, highest at 16 ones", data: OMEGA_PEAK_SCALED },
                  { name: "fitness, rising toward 32 ones", data: OMEGA_QUANTILE_SCALED },
                ]}
              />
            </Stack>
          </Grid>
          <Text size="small" tone="tertiary">
            On the control the neutral weight is the same on every phenotype, so it is a horizontal line after scaling. Both fitness assignments then give the same η. On the binomial panel the weight is the bell around phenotype 16. The fitness curve that also peaks at 16 is one assignment. The fitness curve that keeps rising out to phenotype 32 is the other assignment.
          </Text>
          <Table
            headers={["case", "η", "D* (bits)", "η / (4N/θ)"]}
            columnAlign={["left", "right", "right", "right"]}
            rows={[
              ["uniform weights, either order of the 33 fitness numbers", "10.44", "19.64", "0.209"],
              ["binomial weights, highest fitness on phenotype 16", "13.34", "13.70", "0.267"],
              ["binomial weights, highest fitness on phenotype 32", "23.58", "47.65", "0.472"],
            ]}
            striped
          />
        </Stack>
        <Stack gap={8}>
          <H3>Same binomial weights, same 33 fitness numbers, highest fitness moved one phenotype at a time</H3>
          <PeakM />
          <LineChart
            categories={PEAK_AT}
            beginAtZero={false}
            yMin={10}
            yMax={26}
            height={260}
            series={[{ name: "η", data: ETA_BY_PEAK }]}
          />
          <Text size="small" tone="tertiary">
            Horizontal axis: phenotype that receives the highest fitness, ω = 8.72. Vertical axis: maintenance efficiency η. The axis starts at 10.
          </Text>
          <LineChart
            categories={PEAK_AT}
            beginAtZero={false}
            yMin={0}
            yMax={55}
            height={260}
            series={[{ name: "D* (bits)", data: D_BY_PEAK }]}
          />
          <Text size="small" tone="tertiary">
            Horizontal axis: phenotype that receives the highest fitness. Vertical axis: D* in bits.
          </Text>
          <LineChart
            categories={PEAK_AT}
            beginAtZero={false}
            yMin={0.018}
            yMax={0.044}
            height={260}
            series={[{ name: "⟨C⟩* (bits)", data: C_BY_PEAK }]}
          />
          <Text size="small" tone="tertiary">
            Horizontal axis: phenotype that receives the highest fitness. Vertical axis: cost ⟨C⟩* in bits per generation. The axis starts at 0.018.
          </Text>
          <Table
            headers={["phenotype with the highest fitness", "η", "D* (bits)", "⟨C⟩* (bits)", "η / (4N/θ)"]}
            columnAlign={["left", "right", "right", "right", "right"]}
            rows={[
              ["0", "23.58", "47.65", "0.04042", "0.472"],
              ["8", "12.37", "24.13", "0.03901", "0.247"],
              ["10, lowest η on this side", "11.84", "20.90", "0.03529", "0.237"],
              ["16, where the binomial weight is largest", "13.34", "13.70", "0.02053", "0.267"],
              ["22, lowest η on this side", "12.18", "20.73", "0.03404", "0.244"],
              ["32", "23.58", "47.65", "0.04042", "0.472"],
              ["valley: lowest fitness on phenotype 16, highest on 0 and 32", "19.43", "48.16", "0.04957", "0.389"],
            ]}
            striped
          />
          <Text size="small" tone="tertiary">
            η / (4N/θ) = η / 50. D* and the cost are both smallest when the highest fitness is on phenotype 16. The cost stays near 0.0404 bits while the highest fitness is out in either tail, then falls to 0.0205 bits at phenotype 16. η is smallest near phenotypes 10 and 22, where D* has already risen and the cost has not yet fallen as far.
          </Text>
        </Stack>
        <Stack gap={8}>
          <H3>The same sweep with 65 phenotypes</H3>
          <Text size="small" tone="secondary">
            Same population, N = 50 and θ = 4, and the same rule for handing out the fitness list. The neutral weights are now the binomial on 64 loci, p_j = C(64, j) / 2^64, which peaks at phenotype 32 with weight 0.099. The 65 fitness numbers are the Gaussian quantiles of log ω, mean 0 and standard deviation 1: the smallest is ω = 0.089 and the largest is ω = 11.28.
          </Text>
          <LineChart
            categories={PEAK65}
            beginAtZero={false}
            yMin={10}
            yMax={40}
            height={260}
            series={[{ name: "η", data: ETA65 }]}
          />
          <Text size="small" tone="tertiary">
            Horizontal axis: phenotype that receives the highest fitness, ω = 11.28. Vertical axis: maintenance efficiency η. The axis starts at 10.
          </Text>
          <LineChart
            categories={PEAK65}
            beginAtZero={false}
            yMin={0}
            yMax={85}
            height={260}
            series={[{ name: "D* (bits)", data: D65 }]}
          />
          <Text size="small" tone="tertiary">
            Horizontal axis: phenotype that receives the highest fitness. Vertical axis: D* in bits.
          </Text>
          <LineChart
            categories={PEAK65}
            beginAtZero={false}
            yMin={0.02}
            yMax={0.046}
            height={260}
            series={[{ name: "⟨C⟩* (bits)", data: C65 }]}
          />
          <Text size="small" tone="tertiary">
            Horizontal axis: phenotype that receives the highest fitness. Vertical axis: cost ⟨C⟩* in bits per generation. The axis starts at 0.02.
          </Text>
          <Table
            headers={["phenotype with the highest fitness", "η", "D* (bits)", "⟨C⟩* (bits)", "η / (4N/θ)"]}
            columnAlign={["left", "right", "right", "right", "right"]}
            rows={[
              ["0", "37.05", "79.84", "0.04310", "0.741"],
              ["24, lowest η on this side", "12.33", "20.94", "0.03398", "0.247"],
              ["32, where the binomial weight is largest", "13.73", "14.96", "0.02179", "0.275"],
              ["40, lowest η on this side", "12.56", "20.83", "0.03316", "0.251"],
              ["64", "37.05", "79.84", "0.04310", "0.741"],
              ["valley: lowest fitness on phenotype 32, highest toward 0 and 64", "31.03", "80.25", "0.05172", "0.621"],
            ]}
            striped
          />
          <Text size="small" tone="tertiary">
            The shape matches the 33-phenotype sweep. D* and the cost are smallest on phenotype 32, and the cost stays near 0.0431 bits through either tail. η is smallest at phenotypes 24 and 40. On the scale z = (number of 1s − 32) / 8 those phenotypes are z = −1 and z = +1. At 33 phenotypes the minima were at phenotypes 10 and 22, which are z = −1.06 and z = +1.06. η at the binomial peak stays near 13.7, and the off-peak minimum stays near 12.3. The edge is higher than before: D* there is 79.8 bits and η is 37.0, because phenotype 0 now carries weight 2^−64.
          </Text>
        </Stack>
      </Stack>

      <Stack gap={8}>
        <H2>What stays the same</H2>
        <Text>
          Raising N raises η, and raising θ lowers it, for every distribution tried. The fraction η / (4N/θ) moves the other way: larger N, or smaller θ, puts the population deeper into strong selection, further below the limit. Changing P from 9 to 129 barely moves η for the Gaussian and the two-point distribution. The heavy-tailed distribution does move, from 11.6 down to 9.2, because a larger P reaches further into the tail.
        </Text>
      </Stack>
    </Stack>
  );
}
