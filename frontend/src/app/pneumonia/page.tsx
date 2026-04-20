"use client";

import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Stethoscope, Loader2 } from "lucide-react";
import ImageUploader from "@/components/ImageUploader";
import ResultCard from "@/components/ResultCard";
import DisclaimerBanner from "@/components/DisclaimerBanner";
import { ConfidenceSplit, ThresholdMeter, GaugeChart } from "@/components/charts";
import { API_BASE } from "@/lib/utils";
import { fadeUp, stagger } from "@/lib/motion";

interface PneumoniaResult {
  prediction: string;
  confidence: number;
  probability_pneumonia: number;
  recommendation: string;
}

export default function PneumoniaPage() {
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<PneumoniaResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function analyze() {
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch(`${API_BASE}/api/predict/pneumonia`, {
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
        <div className="inline-flex items-center gap-2 rounded-lg bg-primary/8 px-3 py-1 text-xs font-medium text-primary mb-3">
          <Stethoscope className="h-3 w-3" />
          ResNet50 · 5.8K X-rays · 93.6% accuracy
        </div>
        <h1 className="text-2xl font-bold text-foreground">Pneumonia Detection</h1>
        <p className="mt-1.5 text-sm text-muted-foreground">
          Binary classification of chest X-rays for pneumonia detection.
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
            <ResultCard
              label={result.prediction}
              color={result.prediction === "NORMAL" ? "green" : "red"}
            >
              <div className="text-center py-2">
                <div className="text-3xl font-bold text-foreground tabular-nums">
                  {(result.confidence * 100).toFixed(1)}%
                </div>
                <div className="text-xs text-muted-foreground mt-1 uppercase tracking-wide">confidence</div>
              </div>

              <div className="mt-3">
                <ConfidenceSplit
                  positive={result.probability_pneumonia}
                  negative={1 - result.probability_pneumonia}
                  positiveLabel="Pneumonia"
                  negativeLabel="Normal"
                />
              </div>

              {result.recommendation && (
                <p className="mt-3 text-xs text-muted-foreground text-center">{result.recommendation}</p>
              )}
            </ResultCard>

            {/* Threshold Meter */}
            <motion.div variants={fadeUp} custom={1} className="rounded-2xl border border-border bg-surface-1 p-5">
              <h3 className="text-sm font-semibold text-foreground mb-1">Decision Threshold</h3>
              <p className="text-xs text-muted-foreground mb-4">Probability mapped against the 50% classification boundary.</p>
              <ThresholdMeter
                value={result.probability_pneumonia}
                threshold={50}
                leftLabel="Normal"
                rightLabel="Pneumonia"
                height={80}
              />
            </motion.div>

            {/* Confidence Gauge */}
            <motion.div variants={fadeUp} custom={2} className="rounded-2xl border border-border bg-surface-1 p-5">
              <h3 className="text-sm font-semibold text-foreground mb-2 text-center">Model Confidence</h3>
              <div className="flex justify-center">
                <GaugeChart
                  value={result.confidence * 100}
                  label={result.prediction}
                  sublabel="confidence"
                  color={result.prediction === "PNEUMONIA" ? "#f87171" : "#34d399"}
                  size={180}
                />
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
