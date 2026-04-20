"use client";

import { useState } from "react";
import { motion } from "framer-motion";
import { HeartPulse, Loader2, RotateCcw, Info } from "lucide-react";
import ResultCard from "@/components/ResultCard";
import DisclaimerBanner from "@/components/DisclaimerBanner";
import { GaugeChart, FactorsBarChart, BiomarkerRange } from "@/components/charts";
import { API_BASE } from "@/lib/utils";
import { fadeUp } from "@/lib/motion";

interface KeyFactor {
  feature: string;
  impact: string;
  direction: string;
  score: number;
}

interface HFResult {
  survival_probability: number;
  risk_level: string;
  key_factors: KeyFactor[];
  recommendation: string;
}

const initialForm = {
  age: 60, anaemia: 0, creatinine_phosphokinase: 250, diabetes: 0,
  ejection_fraction: 38, high_blood_pressure: 0, platelets: 250000,
  serum_creatinine: 1.1, serum_sodium: 137, sex: 1, smoking: 0, time: 100,
};

const tooltips: Record<string, string> = {
  age: "Patient's age in years",
  anaemia: "Decrease of red blood cells (hemoglobin < 13 g/dL for men, < 12 for women)",
  creatinine_phosphokinase: "Level of CPK enzyme in blood (mcg/L). Normal: 10-120",
  diabetes: "Whether the patient has diabetes",
  ejection_fraction: "Percentage of blood leaving the heart at each contraction. Normal: 55-70%",
  high_blood_pressure: "Whether the patient has hypertension",
  platelets: "Platelet count in blood (kiloplatelets/mL). Normal: 150,000-400,000",
  serum_creatinine: "Level of creatinine in blood (mg/dL). Normal: 0.7-1.2",
  serum_sodium: "Level of sodium in blood (mEq/L). Normal: 135-145",
  sex: "0 = Female, 1 = Male",
  smoking: "Whether the patient smokes",
  time: "Follow-up period in days",
};

function InputField({ label, name, value, onChange, min, max, step: inputStep }: {
  label: string; name: string; value: number; onChange: (v: number) => void;
  min?: number; max?: number; step?: number;
}) {
  return (
    <div>
      <div className="flex items-center gap-1.5 mb-1.5">
        <label className="text-xs font-medium text-foreground">{label}</label>
        <div className="group relative">
          <Info className="h-3 w-3 text-muted-foreground/50 cursor-help" />
          <div className="absolute bottom-full left-1/2 -translate-x-1/2 mb-1 hidden group-hover:block w-48 rounded-xl bg-surface-1 border border-border text-xs text-muted-foreground p-2.5 z-10 shadow-lg">
            {tooltips[name]}
          </div>
        </div>
      </div>
      <input
        type="number"
        value={value}
        min={min}
        max={max}
        step={inputStep}
        onChange={(e) => onChange(+e.target.value)}
        className="w-full rounded-xl border border-border bg-background px-3 py-2.5 text-sm focus:ring-2 focus:ring-primary/20 focus:border-primary outline-none transition-colors tabular-nums"
      />
    </div>
  );
}

function riskColor(level: string): "green" | "yellow" | "orange" | "red" {
  if (level === "Low") return "green";
  if (level === "Moderate") return "yellow";
  if (level === "High") return "orange";
  return "red";
}

export default function HeartFailurePage() {
  const [form, setForm] = useState(initialForm);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<HFResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  function set(key: string, value: number) {
    setForm((prev) => ({ ...prev, [key]: value }));
  }

  async function submit() {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`${API_BASE}/api/predict/heart-failure`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(form),
      });
      if (!res.ok) {
        const data = await res.json().catch(() => null);
        throw new Error(data?.detail || "Prediction failed");
      }
      setResult(await res.json());
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Something went wrong");
    } finally {
      setLoading(false);
    }
  }

  if (result) {
    return (
      <div className="mx-auto max-w-3xl px-6 py-10 space-y-5">
        <ResultCard label={result.risk_level} color={riskColor(result.risk_level)}>
          <div className="flex justify-center py-3">
            <GaugeChart
              value={result.survival_probability * 100}
              label="Survival Probability"
              sublabel="predicted survival"
              color={result.survival_probability > 0.75 ? "#34d399" : result.survival_probability > 0.5 ? "#fbbf24" : "#f87171"}
            />
          </div>
          {result.key_factors.length > 0 && (
            <div className="mt-4">
              <h4 className="text-xs font-semibold text-foreground/60 uppercase tracking-wide mb-3">Key Contributing Factors</h4>
              <FactorsBarChart
                data={result.key_factors.map((f) => ({
                  name: f.feature,
                  value: f.score,
                  direction: f.direction,
                }))}
              />
              <div className="mt-3 flex items-center justify-center gap-5 text-[10px] text-muted-foreground">
                <span className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-destructive" /> High Risk</span>
                <span className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-success" /> Protective</span>
              </div>
            </div>
          )}
          {result.recommendation && <p className="mt-4 text-xs text-muted-foreground">{result.recommendation}</p>}
        </ResultCard>
        {/* Biomarker Range Indicators */}
        <div className="rounded-2xl border border-border bg-surface-1 p-5">
          <h3 className="text-sm font-semibold text-foreground mb-1">Clinical Biomarker Ranges</h3>
          <p className="text-xs text-muted-foreground mb-4">Your values mapped against normal clinical ranges. Green band = normal range.</p>
          <BiomarkerRange
            data={[
              { name: "Ejection Fraction", value: form.ejection_fraction, min: 10, max: 80, normalMin: 55, normalMax: 70, unit: "%" },
              { name: "Serum Creatinine", value: form.serum_creatinine, min: 0.1, max: 10, normalMin: 0.7, normalMax: 1.2, unit: "mg/dL" },
              { name: "Serum Sodium", value: form.serum_sodium, min: 100, max: 160, normalMin: 135, normalMax: 145, unit: "mEq/L" },
              { name: "CPK Enzyme", value: form.creatinine_phosphokinase, min: 1, max: 7000, normalMin: 10, normalMax: 120, unit: "mcg/L" },
              { name: "Platelets", value: form.platelets / 1000, min: 10, max: 900, normalMin: 150, normalMax: 400, unit: "K/mL" },
              { name: "Age", value: form.age, min: 20, max: 100, normalMin: 20, normalMax: 70, unit: "years" },
            ]}
          />
        </div>

        {/* Binary Flags Summary */}
        <div className="rounded-2xl border border-border bg-surface-1 p-5">
          <h3 className="text-sm font-semibold text-foreground mb-3">Clinical Flags</h3>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
            {[
              { label: "Anaemia", value: form.anaemia },
              { label: "Diabetes", value: form.diabetes },
              { label: "High BP", value: form.high_blood_pressure },
              { label: "Smoking", value: form.smoking },
              { label: "Male Sex", value: form.sex },
            ].map(({ label, value }) => (
              <div
                key={label}
                className={`rounded-xl border px-3 py-2 text-center text-xs font-medium ${
                  value === 1
                    ? "border-destructive/20 bg-destructive/5 text-destructive"
                    : "border-success/20 bg-success/5 text-success"
                }`}
              >
                {label}: {value === 1 ? "Yes" : "No"}
              </div>
            ))}
          </div>
        </div>

        <DisclaimerBanner />
        <div className="text-center">
          <button onClick={() => { setResult(null); setForm(initialForm); }} className="inline-flex items-center gap-2 text-xs font-medium text-primary hover:underline">
            <RotateCcw className="h-3.5 w-3.5" /> Start Over
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-2xl px-6 py-10">
      <div className="mb-8">
        <div className="inline-flex items-center gap-2 rounded-lg bg-success/8 px-3 py-1 text-xs font-medium text-success mb-3">
          <HeartPulse className="h-3 w-3" />
          Ensemble + SHAP · 12 biomarkers
        </div>
        <h1 className="text-2xl font-bold text-foreground">Heart Failure Prediction</h1>
        <p className="mt-1.5 text-sm text-muted-foreground">
          Enter clinical biomarkers for SHAP-explainable survival prediction.
        </p>
      </div>

      <motion.div
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        className="rounded-2xl border border-border bg-surface-1 p-6"
      >
        <div className="grid gap-4 sm:grid-cols-2">
          <InputField label="Age" name="age" value={form.age} onChange={(v) => set("age", v)} min={20} max={100} />
          <InputField label="Ejection Fraction (%)" name="ejection_fraction" value={form.ejection_fraction} onChange={(v) => set("ejection_fraction", v)} min={10} max={80} />
          <InputField label="Serum Creatinine (mg/dL)" name="serum_creatinine" value={form.serum_creatinine} onChange={(v) => set("serum_creatinine", v)} min={0.1} max={10} step={0.1} />
          <InputField label="Serum Sodium (mEq/L)" name="serum_sodium" value={form.serum_sodium} onChange={(v) => set("serum_sodium", v)} min={100} max={160} />
          <InputField label="CPK (mcg/L)" name="creatinine_phosphokinase" value={form.creatinine_phosphokinase} onChange={(v) => set("creatinine_phosphokinase", v)} min={1} />
          <InputField label="Platelets (kp/mL)" name="platelets" value={form.platelets} onChange={(v) => set("platelets", v)} min={10000} />
          <InputField label="Follow-up (days)" name="time" value={form.time} onChange={(v) => set("time", v)} min={1} />
        </div>

        {/* Binary toggles */}
        <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 mt-5">
          {[
            { key: "anaemia", label: "Anaemia" },
            { key: "diabetes", label: "Diabetes" },
            { key: "high_blood_pressure", label: "High BP" },
            { key: "smoking", label: "Smoking" },
            { key: "sex", label: "Male" },
          ].map(({ key, label }) => (
            <button
              key={key}
              onClick={() => set(key, form[key as keyof typeof form] === 1 ? 0 : 1)}
              className={`rounded-xl border px-3 py-2 text-xs font-medium transition-all ${
                form[key as keyof typeof form] === 1
                  ? "border-primary/30 bg-primary/8 text-primary"
                  : "border-border bg-surface-2 text-muted-foreground hover:text-foreground"
              }`}
            >
              {label}: {form[key as keyof typeof form] === 1 ? "Yes" : "No"}
            </button>
          ))}
        </div>

        {error && (
          <div className="mt-4 rounded-xl border border-destructive/20 bg-destructive/5 px-3 py-2 text-xs text-destructive">{error}</div>
        )}

        <div className="mt-6 pt-4 border-t border-border text-center">
          <button
            onClick={submit}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-xl bg-primary px-8 py-3 text-sm font-semibold text-primary-foreground disabled:opacity-50 transition-all hover:brightness-110 active:scale-[0.98]"
          >
            {loading ? <><Loader2 className="h-4 w-4 animate-spin" /> Predicting...</> : "Predict Survival"}
          </button>
        </div>
      </motion.div>
    </div>
  );
}
