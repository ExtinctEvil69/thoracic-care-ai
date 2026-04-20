"use client";

import {
  PieChart,
  Pie,
  Cell,
  RadialBarChart,
  RadialBar,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  RadarChart,
  Radar,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  Legend,
  AreaChart,
  Area,
  LineChart,
  Line,
  ReferenceLine,
  ReferenceArea,
} from "recharts";

/* ── Clinical Color Palette ──────────────────────────────────────────────── */

const CLINICAL_COLORS = [
  "#2dd4bf", // teal
  "#60a5fa", // blue
  "#a78bfa", // violet
  "#34d399", // emerald
  "#f472b6", // pink
  "#38bdf8", // sky
  "#fbbf24", // amber
  "#818cf8", // indigo
  "#2dd4bf", // teal variant
  "#fb923c", // orange
  "#a3e635", // lime
  "#c084fc", // purple
  "#f97316", // deep orange
  "#22d3ee", // cyan
];

function getBarColor(value: number): string {
  if (value >= 60) return "#f87171";
  if (value >= 40) return "#fb923c";
  if (value >= 20) return "#fbbf24";
  return "#34d399";
}

const tooltipStyle = {
  borderRadius: "12px",
  border: "1px solid var(--border)",
  background: "var(--surface-1)",
  color: "var(--foreground)",
  fontSize: "0.75rem",
  boxShadow: "0 8px 32px rgba(0,0,0,0.2)",
  padding: "8px 12px",
};

/* ── Gauge Chart (radial) ──────────────────────────────────────────────── */

interface GaugeChartProps {
  value: number;
  maxValue?: number;
  label: string;
  sublabel?: string;
  color?: string;
  size?: number;
}

export function GaugeChart({
  value,
  maxValue = 100,
  label,
  sublabel,
  color,
  size = 200,
}: GaugeChartProps) {
  const pct = Math.min((value / maxValue) * 100, 100);
  const fillColor =
    color || (pct >= 60 ? "#f87171" : pct >= 30 ? "#fbbf24" : "#34d399");

  const data = [{ name: label, value: pct, fill: fillColor }];

  return (
    <div className="flex flex-col items-center">
      <ResponsiveContainer width={size} height={size}>
        <RadialBarChart
          cx="50%"
          cy="50%"
          innerRadius="70%"
          outerRadius="90%"
          startAngle={225}
          endAngle={-45}
          data={data}
          barSize={10}
        >
          <RadialBar
            dataKey="value"
            cornerRadius={5}
            background={{ fill: "var(--surface-3, #1a2236)" }}
          />
        </RadialBarChart>
      </ResponsiveContainer>
      <div className="flex flex-col items-center -mt-[calc(50%+16px)]">
        <span className="text-3xl font-bold text-foreground tabular-nums">
          {typeof value === "number" ? value.toFixed(0) : value}
          {maxValue === 100 ? "%" : ""}
        </span>
        {sublabel && (
          <span className="text-[10px] text-muted-foreground mt-0.5 uppercase tracking-wide">
            {sublabel}
          </span>
        )}
      </div>
      <div className="mt-12 text-xs font-medium text-muted-foreground">{label}</div>
    </div>
  );
}

/* ── Donut / Pie chart ─────────────────────────────────────────────────── */

interface DonutChartProps {
  data: { name: string; value: number }[];
  colors?: string[];
  size?: number;
}

export function DonutChart({ data, colors = CLINICAL_COLORS, size = 300 }: DonutChartProps) {
  return (
    <ResponsiveContainer width="100%" height={size}>
      <PieChart>
        <Pie
          data={data}
          cx="50%"
          cy="45%"
          innerRadius={55}
          outerRadius={85}
          paddingAngle={3}
          dataKey="value"
          strokeWidth={0}
        >
          {data.map((_, i) => (
            <Cell key={i} fill={colors[i % colors.length]} />
          ))}
        </Pie>
        <Tooltip
          formatter={(val) => `${Number(val).toFixed(1)}%`}
          contentStyle={tooltipStyle}
        />
        <Legend
          verticalAlign="bottom"
          iconType="circle"
          iconSize={6}
          wrapperStyle={{ paddingTop: 12 }}
          formatter={(value: string) => (
            <span className="text-[11px] text-muted-foreground">{value}</span>
          )}
        />
      </PieChart>
    </ResponsiveContainer>
  );
}

/* ── Horizontal Bar Chart ──────────────────────────────────────────────── */

interface HBarChartProps {
  data: { name: string; value: number }[];
  colorByValue?: boolean;
  color?: string;
  height?: number;
  maxValue?: number;
}

export function HBarChart({
  data,
  colorByValue = true,
  color = "#2dd4bf",
  height,
  maxValue,
}: HBarChartProps) {
  const chartHeight = height || Math.max(280, data.length * 34);
  const domain: [number, number] = maxValue ? [0, maxValue] : [0, 100];

  const chartData = data.map((d) => ({
    ...d,
    displayName: d.name
      .replace(/_/g, " ")
      .replace("Pleural Thickening", "Pl. Thickening"),
  }));

  return (
    <ResponsiveContainer width="100%" height={chartHeight}>
      <BarChart
        data={chartData}
        layout="vertical"
        margin={{ left: 20, right: 40, top: 5, bottom: 5 }}
      >
        <CartesianGrid strokeDasharray="3 3" opacity={0.08} horizontal={false} />
        <XAxis
          type="number"
          domain={domain}
          tickFormatter={(v) => `${v}%`}
          fontSize={10}
          stroke="var(--muted-foreground)"
          opacity={0.5}
        />
        <YAxis
          type="category"
          dataKey="displayName"
          width={120}
          fontSize={10}
          tick={{ fill: "var(--muted-foreground)" }}
          interval={0}
          axisLine={false}
          tickLine={false}
        />
        <Tooltip
          formatter={(val) => `${Number(val).toFixed(1)}%`}
          labelFormatter={(label) => String(label).replace(/_/g, " ")}
          contentStyle={tooltipStyle}
        />
        <Bar dataKey="value" radius={[0, 4, 4, 0]} maxBarSize={18}>
          {chartData.map((entry, i) => (
            <Cell key={i} fill={colorByValue ? getBarColor(entry.value) : color} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

/* ── Radar Chart ───────────────────────────────────────────────────────── */

interface RadarChartProps {
  data: { name: string; value: number }[];
  color?: string;
  maxValue?: number;
  size?: number;
}

export function ConditionRadarChart({
  data,
  color = "#2dd4bf",
  maxValue = 100,
  size = 380,
}: RadarChartProps) {
  const abbreviations: Record<string, string> = {
    Atelectasis: "Atelect.",
    Cardiomegaly: "Cardio.",
    Consolidation: "Consol.",
    Emphysema: "Emphy.",
    Infiltration: "Infilt.",
    Pleural_Thickening: "Pl. Thick.",
    Pneumonia: "Pneum.",
    Pneumothorax: "Pneumotx.",
  };

  const shortData = data.map((d) => ({
    ...d,
    shortName: abbreviations[d.name] || d.name.replace(/_/g, " "),
  }));

  return (
    <ResponsiveContainer width="100%" height={size}>
      <RadarChart data={shortData} cx="50%" cy="50%" outerRadius="60%">
        <PolarGrid strokeOpacity={0.1} />
        <PolarAngleAxis
          dataKey="shortName"
          fontSize={9}
          tick={{ fill: "var(--muted-foreground)" }}
        />
        <PolarRadiusAxis domain={[0, maxValue]} tick={false} axisLine={false} />
        <Radar
          dataKey="value"
          stroke={color}
          fill={color}
          fillOpacity={0.15}
          strokeWidth={1.5}
        />
        <Tooltip
          formatter={(val) => `${Number(val).toFixed(1)}%`}
          labelFormatter={(label) => String(label)}
          contentStyle={tooltipStyle}
        />
      </RadarChart>
    </ResponsiveContainer>
  );
}

/* ── Vertical Bar Chart (for risk factors) ────────────────────────────── */

interface VBarChartProps {
  data: { name: string; value: number; direction?: string }[];
  height?: number;
}

export function FactorsBarChart({ data, height = 250 }: VBarChartProps) {
  const chartData = data.map((d) => ({
    ...d,
    displayName: d.name.replace(/_/g, " "),
    fill: d.direction === "high_risk" ? "#f87171" : d.direction === "protective" ? "#34d399" : "#60a5fa",
  }));

  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart
        data={chartData}
        margin={{ left: 0, right: 10, top: 5, bottom: 40 }}
      >
        <CartesianGrid strokeDasharray="3 3" opacity={0.08} />
        <XAxis
          dataKey="displayName"
          fontSize={9}
          interval={0}
          angle={-35}
          textAnchor="end"
          height={70}
          tick={{ fill: "var(--muted-foreground)" }}
          axisLine={false}
          tickLine={false}
        />
        <YAxis fontSize={10} stroke="var(--muted-foreground)" opacity={0.5} axisLine={false} tickLine={false} />
        <Tooltip contentStyle={tooltipStyle} />
        <Bar dataKey="value" radius={[4, 4, 0, 0]} maxBarSize={32}>
          {chartData.map((entry, i) => (
            <Cell key={i} fill={entry.fill} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

/* ── Confidence Split (binary) ─────────────────────────────────────────── */

interface ConfidenceSplitProps {
  positive: number;
  negative: number;
  positiveLabel: string;
  negativeLabel: string;
}

export function ConfidenceSplit({
  positive,
  negative,
  positiveLabel,
  negativeLabel,
}: ConfidenceSplitProps) {
  const data = [
    { name: positiveLabel, value: positive * 100 },
    { name: negativeLabel, value: negative * 100 },
  ];
  const colors = [
    positive > negative ? "#f87171" : "#34d399",
    positive > negative ? "#34d399" : "#f87171",
  ];

  return (
    <ResponsiveContainer width="100%" height={220}>
      <PieChart>
        <Pie
          data={data}
          cx="50%"
          cy="45%"
          innerRadius={50}
          outerRadius={75}
          paddingAngle={4}
          dataKey="value"
          strokeWidth={0}
        >
          {data.map((_, i) => (
            <Cell key={i} fill={colors[i]} />
          ))}
        </Pie>
        <Tooltip
          formatter={(val) => `${Number(val).toFixed(1)}%`}
          contentStyle={tooltipStyle}
        />
        <Legend
          verticalAlign="bottom"
          iconType="circle"
          iconSize={6}
          wrapperStyle={{ paddingTop: 8 }}
          formatter={(value: string) => (
            <span className="text-[11px] text-muted-foreground">{value}</span>
          )}
        />
      </PieChart>
    </ResponsiveContainer>
  );
}

/* ── Severity Gradient Bar (for chest x-ray conditions) ──────────────── */

interface SeverityBarProps {
  data: { name: string; value: number; threshold?: number }[];
  threshold?: number;
  height?: number;
}

export function SeverityGradientBar({
  data,
  threshold = 30,
  height,
}: SeverityBarProps) {
  const chartHeight = height || Math.max(320, data.length * 36);
  const chartData = data.map((d) => ({
    ...d,
    displayName: d.name.replace(/_/g, " "),
    aboveThreshold: d.value >= threshold ? d.value : 0,
    belowThreshold: d.value < threshold ? d.value : 0,
  }));

  return (
    <ResponsiveContainer width="100%" height={chartHeight}>
      <BarChart
        data={chartData}
        layout="vertical"
        margin={{ left: 20, right: 50, top: 5, bottom: 5 }}
      >
        <CartesianGrid strokeDasharray="3 3" opacity={0.06} horizontal={false} />
        <XAxis
          type="number"
          domain={[0, 100]}
          tickFormatter={(v) => `${v}%`}
          fontSize={10}
          stroke="var(--muted-foreground)"
          opacity={0.5}
        />
        <YAxis
          type="category"
          dataKey="displayName"
          width={120}
          fontSize={10}
          tick={{ fill: "var(--muted-foreground)" }}
          interval={0}
          axisLine={false}
          tickLine={false}
        />
        <ReferenceLine x={threshold} stroke="#fbbf24" strokeDasharray="4 4" strokeWidth={1.5} label={{ value: `${threshold}%`, position: "top", fontSize: 9, fill: "#fbbf24" }} />
        <Tooltip
          formatter={(val, name) => [`${Number(val).toFixed(1)}%`, name === "aboveThreshold" ? "Detected" : "Below threshold"]}
          labelFormatter={(label) => String(label)}
          contentStyle={tooltipStyle}
        />
        <Bar dataKey="belowThreshold" stackId="a" radius={[0, 4, 4, 0]} maxBarSize={16} fill="#334155" />
        <Bar dataKey="aboveThreshold" stackId="a" radius={[0, 4, 4, 0]} maxBarSize={16}>
          {chartData.map((entry, i) => (
            <Cell key={i} fill={entry.value >= 60 ? "#ef4444" : entry.value >= 40 ? "#f97316" : "#fbbf24"} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

/* ── Grouped Category Chart (for skin cancer risk groups) ────────────── */

interface RiskGroupChartProps {
  dangerous: { name: string; value: number }[];
  benign: { name: string; value: number }[];
  height?: number;
}

export function RiskGroupChart({ dangerous, benign, height = 300 }: RiskGroupChartProps) {
  const data = [
    ...dangerous.map((d) => ({ ...d, group: "dangerous", fill: "#ef4444" })),
    ...benign.map((d) => ({ ...d, group: "benign", fill: "#34d399" })),
  ].sort((a, b) => b.value - a.value);

  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ left: 10, right: 30, top: 10, bottom: 5 }}>
        <CartesianGrid strokeDasharray="3 3" opacity={0.06} />
        <XAxis
          dataKey="name"
          fontSize={9}
          interval={0}
          angle={-25}
          textAnchor="end"
          height={60}
          tick={{ fill: "var(--muted-foreground)" }}
          axisLine={false}
          tickLine={false}
        />
        <YAxis
          domain={[0, 100]}
          tickFormatter={(v) => `${v}%`}
          fontSize={10}
          stroke="var(--muted-foreground)"
          opacity={0.5}
          axisLine={false}
          tickLine={false}
        />
        <Tooltip
          formatter={(val) => `${Number(val).toFixed(1)}%`}
          contentStyle={tooltipStyle}
        />
        <Bar dataKey="value" radius={[4, 4, 0, 0]} maxBarSize={36}>
          {data.map((entry, i) => (
            <Cell key={i} fill={entry.fill} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

/* ── Biomarker Range Indicator ───────────────────────────────────────── */

interface RangeItem {
  name: string;
  value: number;
  min: number;
  max: number;
  normalMin: number;
  normalMax: number;
  unit: string;
}

interface BiomarkerRangeProps {
  data: RangeItem[];
}

export function BiomarkerRange({ data }: BiomarkerRangeProps) {
  return (
    <div className="space-y-3">
      {data.map((item) => {
        const range = item.max - item.min;
        const normalStart = ((item.normalMin - item.min) / range) * 100;
        const normalWidth = ((item.normalMax - item.normalMin) / range) * 100;
        const valuePct = Math.min(Math.max(((item.value - item.min) / range) * 100, 0), 100);
        const isNormal = item.value >= item.normalMin && item.value <= item.normalMax;

        return (
          <div key={item.name} className="group">
            <div className="flex items-center justify-between mb-1">
              <span className="text-xs font-medium text-foreground">{item.name}</span>
              <span className={`text-xs font-mono tabular-nums ${isNormal ? "text-success" : "text-warning"}`}>
                {item.value} {item.unit}
              </span>
            </div>
            <div className="relative h-3 rounded-full bg-surface-3 overflow-hidden">
              {/* Normal range band */}
              <div
                className="absolute top-0 h-full bg-success/15 border-x border-success/30"
                style={{ left: `${normalStart}%`, width: `${normalWidth}%` }}
              />
              {/* Value marker */}
              <div
                className={`absolute top-0 h-full w-1.5 rounded-full ${isNormal ? "bg-success" : "bg-warning"}`}
                style={{ left: `${valuePct}%`, transform: "translateX(-50%)" }}
              />
            </div>
            <div className="flex justify-between mt-0.5">
              <span className="text-[9px] text-muted-foreground/50">{item.min}</span>
              <span className="text-[9px] text-success/60">normal: {item.normalMin}-{item.normalMax}</span>
              <span className="text-[9px] text-muted-foreground/50">{item.max}</span>
            </div>
          </div>
        );
      })}
    </div>
  );
}

/* ── Waterfall / Contribution Chart ──────────────────────────────────── */

interface WaterfallItem {
  name: string;
  value: number;
  direction: "risk" | "protective" | "neutral";
}

interface WaterfallChartProps {
  data: WaterfallItem[];
  height?: number;
}

export function WaterfallChart({ data, height = 280 }: WaterfallChartProps) {
  const chartData = data.map((d) => ({
    name: d.name,
    risk: d.direction === "risk" ? d.value : 0,
    protective: d.direction === "protective" ? d.value : 0,
    neutral: d.direction === "neutral" ? d.value : 0,
  }));

  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={chartData} margin={{ left: 10, right: 20, top: 10, bottom: 40 }}>
        <CartesianGrid strokeDasharray="3 3" opacity={0.06} />
        <XAxis
          dataKey="name"
          fontSize={9}
          interval={0}
          angle={-30}
          textAnchor="end"
          height={60}
          tick={{ fill: "var(--muted-foreground)" }}
          axisLine={false}
          tickLine={false}
        />
        <YAxis fontSize={10} stroke="var(--muted-foreground)" opacity={0.5} axisLine={false} tickLine={false} />
        <Tooltip contentStyle={tooltipStyle} />
        <Bar dataKey="risk" fill="#ef4444" radius={[4, 4, 0, 0]} maxBarSize={28} name="Risk Factor" />
        <Bar dataKey="protective" fill="#34d399" radius={[4, 4, 0, 0]} maxBarSize={28} name="Protective" />
        <Bar dataKey="neutral" fill="#60a5fa" radius={[4, 4, 0, 0]} maxBarSize={28} name="Neutral" />
      </BarChart>
    </ResponsiveContainer>
  );
}

/* ── Threshold Meter (for binary like pneumonia) ─────────────────────── */

interface ThresholdMeterProps {
  value: number;
  threshold?: number;
  leftLabel?: string;
  rightLabel?: string;
  height?: number;
}

export function ThresholdMeter({
  value,
  threshold = 50,
  leftLabel = "Normal",
  rightLabel = "Positive",
  height = 80,
}: ThresholdMeterProps) {
  const pct = Math.min(Math.max(value * 100, 0), 100);
  const isPositive = pct >= threshold;

  return (
    <div style={{ height }} className="flex flex-col justify-center">
      <div className="flex items-center justify-between text-[10px] text-muted-foreground mb-2">
        <span>{leftLabel}</span>
        <span className={`font-semibold tabular-nums ${isPositive ? "text-destructive" : "text-success"}`}>
          {pct.toFixed(1)}%
        </span>
        <span>{rightLabel}</span>
      </div>
      <div className="relative h-4 rounded-full overflow-hidden bg-gradient-to-r from-success/20 via-warning/20 to-destructive/20">
        {/* Threshold line */}
        <div
          className="absolute top-0 h-full w-0.5 bg-foreground/30 z-10"
          style={{ left: `${threshold}%` }}
        />
        {/* Fill */}
        <div
          className={`absolute top-0 left-0 h-full rounded-full transition-all duration-700 ${
            isPositive
              ? "bg-gradient-to-r from-warning to-destructive"
              : "bg-gradient-to-r from-success to-success/70"
          }`}
          style={{ width: `${pct}%` }}
        />
        {/* Marker */}
        <div
          className={`absolute top-1/2 -translate-y-1/2 h-6 w-2 rounded-full border-2 border-background shadow-lg z-20 ${
            isPositive ? "bg-destructive" : "bg-success"
          }`}
          style={{ left: `${pct}%`, transform: `translateX(-50%) translateY(-50%)` }}
        />
      </div>
      <div className="flex justify-center mt-1.5">
        <span className="text-[9px] text-muted-foreground/50">threshold: {threshold}%</span>
      </div>
    </div>
  );
}

/* ── Stacked Area Confidence (for multi-class) ───────────────────────── */

interface StackedConfidenceProps {
  data: { name: string; value: number }[];
  colors?: string[];
  height?: number;
}

export function StackedConfidence({ data, colors = CLINICAL_COLORS, height = 200 }: StackedConfidenceProps) {
  // Transform into a single-row chart showing the breakdown
  const total = data.reduce((acc, d) => acc + d.value, 0);
  let cumulative = 0;

  return (
    <div style={{ height }} className="flex flex-col justify-center px-2">
      {/* Stacked bar */}
      <div className="relative h-8 rounded-xl overflow-hidden flex">
        {data.map((d, i) => {
          const width = (d.value / total) * 100;
          cumulative += width;
          return (
            <div
              key={d.name}
              className="h-full relative group cursor-pointer transition-all hover:brightness-110"
              style={{ width: `${width}%`, backgroundColor: colors[i % colors.length] }}
              title={`${d.name}: ${d.value.toFixed(1)}%`}
            >
              {width > 8 && (
                <span className="absolute inset-0 flex items-center justify-center text-[9px] font-bold text-white/90">
                  {d.value.toFixed(0)}%
                </span>
              )}
            </div>
          );
        })}
      </div>
      {/* Legend below */}
      <div className="flex flex-wrap justify-center gap-x-4 gap-y-1 mt-3">
        {data.map((d, i) => (
          <div key={d.name} className="flex items-center gap-1.5">
            <div
              className="h-2 w-2 rounded-full shrink-0"
              style={{ backgroundColor: colors[i % colors.length] }}
            />
            <span className="text-[10px] text-muted-foreground">
              {d.name.replace(/_/g, " ")} ({d.value.toFixed(1)}%)
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

/* ── Mini Spark Bars (compact horizontal for condition groups) ────────── */

interface SparkBarProps {
  data: { name: string; value: number; color?: string }[];
}

export function SparkBars({ data }: SparkBarProps) {
  return (
    <div className="space-y-2">
      {data.map((d) => (
        <div key={d.name} className="flex items-center gap-2">
          <span className="w-28 text-[11px] text-muted-foreground truncate">{d.name.replace(/_/g, " ")}</span>
          <div className="flex-1 h-2.5 rounded-full bg-surface-3 overflow-hidden">
            <div
              className="h-full rounded-full transition-all duration-500"
              style={{
                width: `${Math.min(d.value, 100)}%`,
                backgroundColor: d.color || getBarColor(d.value),
              }}
            />
          </div>
          <span className="w-12 text-right text-[11px] font-mono tabular-nums text-muted-foreground">
            {d.value.toFixed(1)}%
          </span>
        </div>
      ))}
    </div>
  );
}
