"use client";

import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Wind, Loader2 } from "lucide-react";
import ImageUploader from "@/components/ImageUploader";
import ResultCard from "@/components/ResultCard";
import DisclaimerBanner from "@/components/DisclaimerBanner";
import { DonutChart, StackedConfidence, ThresholdMeter } from "@/components/charts";
import { API_BASE } from "@/lib/utils";
import { fadeUp, stagger } from "@/lib/motion";

interface LungResult {
  prediction: string;
  confidence: number;
  confidence_scores: Record<string, number>;
  recommendation: string;
}

const classColors: Record<string, "green" | "yellow" | "orange" | "red"> = {
  Normal: "green",
  Lung_Opacity: "yellow",
  "Viral Pneumonia": "orange",
  COVID: "red",
};

export default function LungDiseasePage() {
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<LungResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function analyze() {
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch(`${API_BASE}/api/predict/lung-disease`, {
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

  return (
    <div className="mx-auto max-w-3xl px-6 py-10">
      <div className="mb-8">
        <div className="inline-flex items-center gap-2 rounded-lg bg-accent/8 px-3 py-1 text-xs font-medium text-accent mb-3">
          <Wind className="h-3 w-3" />
          EfficientNetB3 · 21K X-rays · 4-class
        </div>
        <h1 className="text-2xl font-bold text-foreground">Lung Disease Screening</h1>
        <p className="mt-1.5 text-sm text-muted-foreground">
          Screen for COVID-19, Viral Pneumonia, Lung Opacity, or Normal from a chest X-ray.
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
              {loading ? <><Loader2 className="h-4 w-4 animate-spin" /> Analyzing...</> : "Analyze X-Ray"}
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
            <ResultCard label={result.prediction.replace("_", " ")} color={classColors[result.prediction] || "yellow"}>
              <div className="text-center py-2">
                <div className="text-3xl font-bold text-foreground tabular-nums">
                  {(result.confidence * 100).toFixed(1)}%
                </div>
                <div className="text-xs text-muted-foreground mt-1 uppercase tracking-wide">confidence</div>
              </div>
              {result.recommendation && (
                <p className="mt-3 text-xs text-muted-foreground text-center">{result.recommendation}</p>
              )}
            </ResultCard>

            {/* Donut */}
            <motion.div variants={fadeUp} custom={1} className="rounded-2xl border border-border bg-surface-1 p-5">
              <h3 className="text-sm font-semibold text-foreground mb-2 text-center">Class Probabilities</h3>
              <DonutChart
                data={Object.entries(result.confidence_scores).map(([name, score]) => ({
                  name: name.replace("_", " "),
                  value: (score as number) * 100,
                }))}
                colors={["#f87171", "#fbbf24", "#34d399", "#a78bfa"]}
              />
            </motion.div>

            {/* Stacked Confidence */}
            <motion.div variants={fadeUp} custom={2} className="rounded-2xl border border-border bg-surface-1 p-5">
              <h3 className="text-sm font-semibold text-foreground mb-3">Confidence Distribution</h3>
              <StackedConfidence
                data={Object.entries(result.confidence_scores)
                  .map(([name, score]) => ({
                    name: name.replace("_", " "),
                    value: (score as number) * 100,
                  }))
                  .sort((a, b) => b.value - a.value)}
                colors={["#f87171", "#fbbf24", "#34d399", "#a78bfa"]}
                height={120}
              />
            </motion.div>

            {/* Detailed Score Breakdown */}
            <motion.div variants={fadeUp} custom={3} className="rounded-2xl border border-border bg-surface-1 p-5">
              <h3 className="text-sm font-semibold text-foreground mb-4">Detailed Scores</h3>
              <div className="space-y-4">
                {Object.entries(result.confidence_scores)
                  .sort(([, a], [, b]) => (b as number) - (a as number))
                  .map(([cls, score]) => {
                    const pct = (score as number) * 100;
                    const isTop = cls === result.prediction;
                    return (
                      <div key={cls}>
                        <div className="flex items-center justify-between mb-1.5">
                          <div className="flex items-center gap-2">
                            <span className={`text-xs font-medium ${isTop ? "text-foreground" : "text-muted-foreground"}`}>
                              {cls.replace("_", " ")}
                            </span>
                            {isTop && (
                              <span className="text-[9px] font-semibold uppercase tracking-wider bg-primary/10 text-primary px-1.5 py-0.5 rounded">
                                predicted
                              </span>
                            )}
                          </div>
                          <span className={`text-xs font-mono tabular-nums ${isTop ? "text-foreground font-semibold" : "text-muted-foreground"}`}>
                            {pct.toFixed(1)}%
                          </span>
                        </div>
                        <div className="h-2.5 rounded-full bg-surface-3 overflow-hidden">
                          <motion.div
                            className={`h-full rounded-full ${
                              isTop ? "bg-primary" : "bg-muted-foreground/30"
                            }`}
                            initial={{ width: 0 }}
                            animate={{ width: `${pct}%` }}
                            transition={{ duration: 0.8, ease: [0.22, 1, 0.36, 1] }}
                          />
                        </div>
                      </div>
                    );
                  })}
              </div>
            </motion.div>

            <DisclaimerBanner />
            <div className="text-center">
              <button onClick={() => { setFile(null); setResult(null); }} className="text-xs font-medium text-primary hover:underline">
                Analyze another image
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
