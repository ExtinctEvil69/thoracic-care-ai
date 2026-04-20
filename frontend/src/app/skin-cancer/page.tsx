"use client";

import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Shield, Loader2, AlertTriangle, CheckCircle2, AlertCircle } from "lucide-react";
import ImageUploader from "@/components/ImageUploader";
import ResultCard from "@/components/ResultCard";
import DisclaimerBanner from "@/components/DisclaimerBanner";
import { DonutChart, HBarChart, RiskGroupChart } from "@/components/charts";
import { API_BASE } from "@/lib/utils";
import { fadeUp, stagger } from "@/lib/motion";

const CLASS_FULL_NAMES: Record<string, string> = {
  akiec: "Actinic Keratoses",
  bcc: "Basal Cell Carcinoma",
  bkl: "Benign Keratosis",
  df: "Dermatofibroma",
  mel: "Melanoma",
  nv: "Melanocytic Nevi",
  vasc: "Vascular Lesions",
};

const HIGH_RISK = new Set(["akiec", "bcc", "mel"]);

interface SkinResult {
  predicted_class?: string;
  predicted_class_name?: string;
  confidence?: number;
  risk_score?: number;
  risk_level: string;
  class_probabilities?: Record<string, number> | null;
  recommendation: string;
}

function riskColor(level: string): "green" | "yellow" | "red" {
  if (level === "Low") return "green";
  if (level === "Medium") return "yellow";
  return "red";
}

const DONUT_COLORS = [
  "#f87171", // akiec - red
  "#fb923c", // bcc - orange
  "#60a5fa", // bkl - blue
  "#34d399", // df - emerald
  "#ef4444", // mel - deep red
  "#a78bfa", // nv - violet
  "#2dd4bf", // vasc - teal
];

export default function SkinCancerPage() {
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<SkinResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function analyze() {
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch(`${API_BASE}/api/predict/skin-cancer`, {
        method: "POST",
        body: form,
      });
      if (!res.ok) {
        const data = await res.json().catch(() => null);
        throw new Error(data?.detail || "Analysis failed");
      }
      setResult(await res.json());
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Something went wrong");
    } finally {
      setLoading(false);
    }
  }

  const classProbabilities = result?.class_probabilities ?? {};
  const hasClassBreakdown = Object.keys(classProbabilities).length > 0;
  const resultLabel = result?.predicted_class_name || result?.predicted_class || "Skin Lesion Risk Assessment";
  const resultScore =
    typeof result?.confidence === "number"
      ? `${result.confidence}% confidence`
      : typeof result?.risk_score === "number"
      ? `${result.risk_score}% risk score`
      : null;

  const donutData = result
    ? Object.entries(classProbabilities).map(([key, val]) => ({
        name: CLASS_FULL_NAMES[key] || key,
        value: val,
      }))
    : [];

  const barData = result
    ? Object.entries(classProbabilities)
        .map(([key, val]) => ({ name: CLASS_FULL_NAMES[key] || key, value: val }))
        .sort((a, b) => b.value - a.value)
    : [];

  return (
    <div className="mx-auto max-w-3xl px-6 py-10">
      <div className="mb-8">
        <div className="inline-flex items-center gap-2 rounded-lg bg-warning/8 px-3 py-1 text-xs font-medium text-warning mb-3">
          <Shield className="h-3 w-3" />
          EfficientNetB4 · HAM10000 · 7-class
        </div>
        <h1 className="text-2xl font-bold text-foreground">Skin Lesion Classification</h1>
        <p className="mt-1.5 text-sm text-muted-foreground">
          Upload a dermoscopy image for 7-class skin lesion classification.
        </p>
      </div>

      <ImageUploader onFileSelect={setFile} />

      <AnimatePresence>
        {file && !result && (
          <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 8 }} className="mt-6 text-center">
            <button
              onClick={analyze}
              disabled={loading}
              className="inline-flex items-center gap-2 rounded-xl bg-primary px-8 py-3 text-sm font-semibold text-primary-foreground transition-all hover:brightness-110 active:scale-[0.98] disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {loading ? <><Loader2 className="h-4 w-4 animate-spin" /> Classifying...</> : "Classify Lesion"}
            </button>
          </motion.div>
        )}
      </AnimatePresence>

      <AnimatePresence>
        {error && (
          <motion.div initial={{ opacity: 0, y: -4 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} className="mt-6 rounded-xl border border-destructive/20 bg-destructive/5 px-4 py-3 text-sm text-destructive">
            {error}
          </motion.div>
        )}
      </AnimatePresence>

      <AnimatePresence>
        {result && (
          <motion.div initial="hidden" animate="visible" variants={stagger(0.08)} className="mt-8 space-y-5">
            {/* Primary result */}
            <ResultCard label={resultLabel} color={riskColor(result.risk_level)}>
              <div className="flex flex-col items-center gap-3 py-3">
                <div className={`inline-flex items-center gap-2 rounded-full px-3 py-1.5 text-xs font-semibold ${
                  result.risk_level === "High"
                    ? "bg-destructive/10 text-destructive border border-destructive/20"
                    : result.risk_level === "Medium"
                    ? "bg-warning/10 text-warning border border-warning/20"
                    : "bg-success/10 text-success border border-success/20"
                }`}>
                  {result.risk_level === "High" ? <AlertTriangle className="h-3.5 w-3.5" /> :
                   result.risk_level === "Medium" ? <AlertCircle className="h-3.5 w-3.5" /> :
                   <CheckCircle2 className="h-3.5 w-3.5" />}
                  {result.risk_level} Risk
                </div>
                <div className="text-center">
                  <div className="text-2xl font-bold text-foreground">{resultLabel}</div>
                  {resultScore && (
                    <div className="text-sm text-muted-foreground mt-1 tabular-nums">{resultScore}</div>
                  )}
                </div>
              </div>
              {result.recommendation && (
                <p className="mt-2 text-xs text-muted-foreground text-center px-2">{result.recommendation}</p>
              )}
            </ResultCard>

            {/* Donut */}
            {hasClassBreakdown && (
              <motion.div variants={fadeUp} custom={1} className="rounded-2xl border border-border bg-surface-1 p-5">
                <h3 className="text-sm font-semibold text-foreground mb-2 text-center">Class Probabilities</h3>
                <DonutChart data={donutData} colors={DONUT_COLORS} size={320} />
              </motion.div>
            )}

            {/* Risk Grouping Chart */}
            {hasClassBreakdown && (
              <motion.div variants={fadeUp} custom={2} className="rounded-2xl border border-border bg-surface-1 p-5">
                <h3 className="text-sm font-semibold text-foreground mb-1">Risk Classification</h3>
                <p className="text-xs text-muted-foreground mb-3">Dangerous (red) vs benign (green) lesion types.</p>
                <RiskGroupChart
                  dangerous={Object.entries(classProbabilities)
                    .filter(([key]) => HIGH_RISK.has(key))
                    .map(([key, val]) => ({ name: CLASS_FULL_NAMES[key] || key, value: val }))}
                  benign={Object.entries(classProbabilities)
                    .filter(([key]) => !HIGH_RISK.has(key))
                    .map(([key, val]) => ({ name: CLASS_FULL_NAMES[key] || key, value: val }))}
                />
              </motion.div>
            )}

            {/* All Classes Bar */}
            {hasClassBreakdown && (
              <motion.div variants={fadeUp} custom={3} className="rounded-2xl border border-border bg-surface-1 p-5">
                <h3 className="text-sm font-semibold text-foreground mb-4">All Classes</h3>
                <HBarChart data={barData} colorByValue={true} maxValue={100} />
                <div className="flex items-center gap-4 mt-4 text-[10px] text-muted-foreground justify-center">
                  <span className="flex items-center gap-1.5">
                    <span className="inline-block h-2 w-2 rounded-full bg-destructive" />
                    Dangerous
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="inline-block h-2 w-2 rounded-full bg-success" />
                    Benign
                  </span>
                </div>
              </motion.div>
            )}

            <DisclaimerBanner />
            <div className="text-center">
              <button onClick={() => { setFile(null); setResult(null); }} className="text-xs font-medium text-primary hover:underline">
                Classify another image
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
