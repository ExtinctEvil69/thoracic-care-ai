"use client";

import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Stethoscope, Loader2, AlertTriangle, CheckCircle, Info, ChevronDown } from "lucide-react";
import ImageUploader from "@/components/ImageUploader";
import ResultCard from "@/components/ResultCard";
import DisclaimerBanner from "@/components/DisclaimerBanner";
import { ConditionRadarChart, HBarChart, SeverityGradientBar, SparkBars } from "@/components/charts";
import { API_BASE } from "@/lib/utils";
import { fadeUp, scaleIn, stagger, ease, duration } from "@/lib/motion";

interface Finding {
  condition: string;
  probability: number;
  description: string;
}

interface ChestXrayResult {
  summary: string;
  risk_level: string;
  findings: Finding[];
  all_conditions: Record<string, number>;
  recommendation: string;
}

const riskMeta: Record<string, { color: "green" | "yellow" | "orange" | "red"; icon: React.ElementType }> = {
  Normal: { color: "green", icon: CheckCircle },
  Mild: { color: "yellow", icon: Info },
  Moderate: { color: "orange", icon: AlertTriangle },
  Significant: { color: "red", icon: AlertTriangle },
};

export default function ChestXrayPage() {
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<ChestXrayResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showAll, setShowAll] = useState(false);

  async function analyze() {
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch(`${API_BASE}/api/predict/chest-xray`, {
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

  const meta = riskMeta[result?.risk_level || "Normal"] || riskMeta.Moderate;

  return (
    <div className="mx-auto max-w-3xl px-6 py-10">
      {/* Header */}
      <div className="mb-8">
        <div className="inline-flex items-center gap-2 rounded-lg bg-primary/8 px-3 py-1 text-xs font-medium text-primary mb-3">
          <Stethoscope className="h-3 w-3" />
          EfficientNetB4 · 14-Label · 112K X-rays
        </div>
        <h1 className="text-2xl font-bold text-foreground">Chest X-ray Scanner</h1>
        <p className="mt-1.5 text-sm text-muted-foreground">
          Screen for 14 chest conditions from a single frontal X-ray.
        </p>
      </div>

      <ImageUploader onFileSelect={setFile} />

      {/* Analyze button */}
      <AnimatePresence>
        {file && !result && (
          <motion.div
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 8 }}
            className="mt-6 text-center"
          >
            <button
              onClick={analyze}
              disabled={loading}
              className="inline-flex items-center gap-2 rounded-xl bg-primary px-8 py-3 text-sm font-semibold text-primary-foreground transition-all hover:brightness-110 active:scale-[0.98] disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {loading ? (
                <><Loader2 className="h-4 w-4 animate-spin" /> Scanning 14 conditions...</>
              ) : "Scan X-Ray"}
            </button>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Error */}
      <AnimatePresence>
        {error && (
          <motion.div
            initial={{ opacity: 0, y: -4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            className="mt-6 rounded-xl border border-destructive/20 bg-destructive/5 px-4 py-3 text-sm text-destructive"
          >
            {error}
          </motion.div>
        )}
      </AnimatePresence>

      {/* Results */}
      <AnimatePresence>
        {result && (
          <motion.div
            initial="hidden"
            animate="visible"
            variants={stagger(0.08)}
            className="mt-8 space-y-5"
          >
            {/* Summary */}
            <ResultCard label={result.risk_level} color={meta.color}>
              <div className="flex items-start gap-4">
                <div className="flex-1">
                  <p className="text-sm text-foreground/80">{result.summary}</p>
                  <p className="mt-2 text-xs text-muted-foreground">{result.recommendation}</p>
                </div>
              </div>
            </ResultCard>

            {/* Findings */}
            {result.findings.length > 0 && (
              <motion.div variants={fadeUp} custom={1} className="rounded-2xl border border-border bg-surface-1 p-5">
                <h3 className="text-sm font-semibold text-foreground mb-4">
                  Detected Conditions ({result.findings.length})
                </h3>
                <div className="space-y-3">
                  {result.findings.map((f) => (
                    <div key={f.condition} className="flex items-start gap-3 rounded-xl bg-surface-2/50 p-3">
                      <div className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg text-xs font-bold text-white ${
                        f.probability >= 60 ? "bg-destructive" : f.probability >= 40 ? "bg-warning" : "bg-clinical-amber"
                      }`}>
                        {Math.round(f.probability)}%
                      </div>
                      <div>
                        <h4 className="text-sm font-medium text-foreground">{f.condition.replace("_", " ")}</h4>
                        <p className="text-xs text-muted-foreground mt-0.5">{f.description}</p>
                      </div>
                    </div>
                  ))}
                </div>
              </motion.div>
            )}

            {/* Severity Gradient Bar with Threshold */}
            <motion.div variants={fadeUp} custom={2} className="rounded-2xl border border-border bg-surface-1 p-5">
              <h3 className="text-sm font-semibold text-foreground mb-1">Severity Analysis</h3>
              <p className="text-xs text-muted-foreground mb-3">All 14 conditions with 30% detection threshold.</p>
              <SeverityGradientBar
                data={Object.entries(result.all_conditions)
                  .sort(([, a], [, b]) => b - a)
                  .map(([name, value]) => ({ name, value }))}
                threshold={30}
              />
            </motion.div>

            {/* Condition Grouping */}
            <motion.div variants={fadeUp} custom={3}>
              <div className="grid gap-4 sm:grid-cols-2">
                <div className="rounded-2xl border border-border bg-surface-1 p-5">
                  <h4 className="text-xs font-semibold text-destructive uppercase tracking-wide mb-3">Cardiac & Vascular</h4>
                  <SparkBars
                    data={["Cardiomegaly", "Edema", "Effusion"].filter(c => c in result.all_conditions).map(c => ({
                      name: c, value: result.all_conditions[c],
                    }))}
                  />
                </div>
                <div className="rounded-2xl border border-border bg-surface-1 p-5">
                  <h4 className="text-xs font-semibold text-warning uppercase tracking-wide mb-3">Infectious / Inflammatory</h4>
                  <SparkBars
                    data={["Pneumonia", "Consolidation", "Infiltration"].filter(c => c in result.all_conditions).map(c => ({
                      name: c, value: result.all_conditions[c],
                    }))}
                  />
                </div>
                <div className="rounded-2xl border border-border bg-surface-1 p-5">
                  <h4 className="text-xs font-semibold text-accent uppercase tracking-wide mb-3">Structural</h4>
                  <SparkBars
                    data={["Atelectasis", "Emphysema", "Fibrosis", "Pleural_Thickening", "Pneumothorax"].filter(c => c in result.all_conditions).map(c => ({
                      name: c, value: result.all_conditions[c],
                    }))}
                  />
                </div>
                <div className="rounded-2xl border border-border bg-surface-1 p-5">
                  <h4 className="text-xs font-semibold text-primary uppercase tracking-wide mb-3">Masses & Other</h4>
                  <SparkBars
                    data={["Mass", "Nodule", "Hernia"].filter(c => c in result.all_conditions).map(c => ({
                      name: c, value: result.all_conditions[c],
                    }))}
                  />
                </div>
              </div>
            </motion.div>

            {/* Radar */}
            <motion.div variants={fadeUp} custom={4} className="rounded-2xl border border-border bg-surface-1 p-5">
              <h3 className="text-sm font-semibold text-foreground mb-1">Condition Radar</h3>
              <p className="text-xs text-muted-foreground mb-3">Spider view of all 14 conditions.</p>
              <ConditionRadarChart
                data={Object.entries(result.all_conditions)
                  .sort(([, a], [, b]) => b - a)
                  .map(([name, value]) => ({ name, value }))}
              />
            </motion.div>

            {/* Full breakdown */}
            <motion.div variants={fadeUp} custom={5} className="rounded-2xl border border-border bg-surface-1 p-5">
              <button
                onClick={() => setShowAll(!showAll)}
                className="flex w-full items-center justify-between"
              >
                <h3 className="text-sm font-semibold text-foreground">Full 14-Condition Breakdown</h3>
                <motion.div animate={{ rotate: showAll ? 180 : 0 }} transition={{ duration: 0.2 }}>
                  <ChevronDown className="h-4 w-4 text-muted-foreground" />
                </motion.div>
              </button>
              <AnimatePresence>
                {showAll && (
                  <motion.div
                    initial={{ opacity: 0, height: 0 }}
                    animate={{ opacity: 1, height: "auto" }}
                    exit={{ opacity: 0, height: 0 }}
                    transition={{ duration: 0.3, ease: [0.22, 1, 0.36, 1] }}
                    className="overflow-hidden"
                  >
                    <div className="mt-4">
                      <HBarChart
                        data={Object.entries(result.all_conditions)
                          .sort(([, a], [, b]) => b - a)
                          .map(([name, value]) => ({ name, value }))}
                        maxValue={100}
                      />
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </motion.div>

            <DisclaimerBanner />

            <div className="text-center">
              <button
                onClick={() => { setFile(null); setResult(null); setShowAll(false); }}
                className="text-xs font-medium text-primary hover:underline"
              >
                Scan another X-ray
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
