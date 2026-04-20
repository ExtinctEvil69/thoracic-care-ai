"use client";

import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Heart, Loader2, ArrowRight, ArrowLeft, RotateCcw } from "lucide-react";
import ResultCard from "@/components/ResultCard";
import DisclaimerBanner from "@/components/DisclaimerBanner";
import { GaugeChart, SparkBars } from "@/components/charts";
import { API_BASE } from "@/lib/utils";
import { fadeUp, stagger, ease, duration } from "@/lib/motion";

interface HeartResult {
  risk_percentage: number;
  risk_level: string;
  top_risk_factors: string[];
  recommendation: string;
}

const initialForm = {
  BMI: 25, Smoking: "No", AlcoholDrinking: "No", Stroke: "No",
  PhysicalHealth: 0, MentalHealth: 0, DiffWalking: "No", Sex: "Male",
  AgeCategory: "40-44", Race: "White", Diabetic: "No", PhysicalActivity: "Yes",
  GenHealth: "Good", SleepTime: 7, Asthma: "No", KidneyDisease: "No", SkinCancer: "No",
};

const ageCategories = ["18-24","25-29","30-34","35-39","40-44","45-49","50-54","55-59","60-64","65-69","70-74","75-79","80 or older"];
const races = ["White","Black","Hispanic","Asian","American Indian/Alaskan Native","Other"];
const genHealthOptions = ["Excellent","Very good","Good","Fair","Poor"];

function Toggle({ value, onChange, label }: { value: string; onChange: (v: string) => void; label: string }) {
  return (
    <div className="flex items-center justify-between py-2.5 border-b border-border/50 last:border-0">
      <span className="text-sm text-foreground">{label}</span>
      <button
        type="button"
        onClick={() => onChange(value === "Yes" ? "No" : "Yes")}
        className={`relative h-6 w-11 rounded-full transition-colors ${value === "Yes" ? "bg-primary" : "bg-surface-3"}`}
      >
        <div className={`absolute top-0.5 h-5 w-5 rounded-full bg-white shadow-sm transition-transform ${value === "Yes" ? "translate-x-5" : "translate-x-0.5"}`} />
      </button>
    </div>
  );
}

function riskColor(level: string): "green" | "yellow" | "orange" | "red" {
  if (level === "Low") return "green";
  if (level === "Moderate") return "yellow";
  return "red";
}

export default function HeartDiseasePage() {
  const [form, setForm] = useState(initialForm);
  const [step, setStep] = useState(0);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<HeartResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  function set(key: string, value: string | number) {
    setForm((prev) => ({ ...prev, [key]: value }));
  }

  async function submit() {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`${API_BASE}/api/predict/heart-disease`, {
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
        <ResultCard label={result.risk_level + " Risk"} color={riskColor(result.risk_level)}>
          <div className="flex justify-center py-3">
            <GaugeChart value={result.risk_percentage} label={result.risk_level + " Risk"} sublabel="heart disease risk" />
          </div>
          {result.top_risk_factors.length > 0 && (
            <div className="mt-4">
              <h4 className="text-xs font-semibold text-foreground/60 uppercase tracking-wide mb-2">Top Risk Factors</h4>
              <ul className="space-y-1.5">
                {result.top_risk_factors.map((f) => (
                  <li key={f} className="text-sm flex items-center gap-2 text-foreground/80">
                    <span className="h-1.5 w-1.5 rounded-full bg-destructive shrink-0" />
                    {f}
                  </li>
                ))}
              </ul>
            </div>
          )}
          {result.recommendation && <p className="mt-4 text-xs text-muted-foreground">{result.recommendation}</p>}
        </ResultCard>
        {/* Lifestyle Summary */}
        <div className="rounded-2xl border border-border bg-surface-1 p-5">
          <h3 className="text-sm font-semibold text-foreground mb-3">Your Input Summary</h3>
          <div className="grid grid-cols-2 gap-3">
            <div className="rounded-xl bg-surface-2/50 p-3">
              <div className="text-[10px] font-semibold text-muted-foreground uppercase tracking-wide mb-2">Metrics</div>
              <SparkBars data={[
                { name: "BMI", value: Math.min((form.BMI / 50) * 100, 100), color: form.BMI > 30 ? "#f87171" : form.BMI > 25 ? "#fbbf24" : "#34d399" },
                { name: "Sleep", value: Math.min((form.SleepTime / 12) * 100, 100), color: form.SleepTime < 6 || form.SleepTime > 9 ? "#fbbf24" : "#34d399" },
                { name: "Physical Health", value: Math.min(((30 - form.PhysicalHealth) / 30) * 100, 100), color: form.PhysicalHealth > 15 ? "#f87171" : "#34d399" },
                { name: "Mental Health", value: Math.min(((30 - form.MentalHealth) / 30) * 100, 100), color: form.MentalHealth > 15 ? "#f87171" : "#34d399" },
              ]} />
            </div>
            <div className="rounded-xl bg-surface-2/50 p-3">
              <div className="text-[10px] font-semibold text-muted-foreground uppercase tracking-wide mb-2">Flags</div>
              <div className="space-y-1.5">
                {[
                  { label: "Smoking", val: form.Smoking },
                  { label: "Diabetes", val: form.Diabetic },
                  { label: "Stroke History", val: form.Stroke },
                  { label: "Kidney Disease", val: form.KidneyDisease },
                  { label: "Physical Activity", val: form.PhysicalActivity },
                ].map(({ label, val }) => (
                  <div key={label} className="flex items-center justify-between text-xs">
                    <span className="text-muted-foreground">{label}</span>
                    <span className={`font-medium ${val === "Yes" ? (label === "Physical Activity" ? "text-success" : "text-destructive") : (label === "Physical Activity" ? "text-warning" : "text-success")}`}>
                      {val}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>

        <DisclaimerBanner />
        <div className="text-center">
          <button onClick={() => { setResult(null); setStep(0); setForm(initialForm); }} className="inline-flex items-center gap-2 text-xs font-medium text-primary hover:underline">
            <RotateCcw className="h-3.5 w-3.5" /> Start Over
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-2xl px-6 py-10">
      <div className="mb-8">
        <div className="inline-flex items-center gap-2 rounded-lg bg-destructive/8 px-3 py-1 text-xs font-medium text-destructive mb-3">
          <Heart className="h-3 w-3" />
          Ensemble ML · 320K records · AUC 0.84
        </div>
        <h1 className="text-2xl font-bold text-foreground">Heart Disease Risk</h1>
        <p className="mt-1.5 text-sm text-muted-foreground">
          Answer a few questions for AI-powered cardiovascular risk scoring.
        </p>
      </div>

      {/* Step indicator */}
      <div className="flex items-center gap-3 mb-6">
        {["Personal", "History", "Health"].map((s, i) => (
          <div key={s} className="flex items-center gap-2">
            <div className={`flex h-7 w-7 items-center justify-center rounded-full text-xs font-semibold transition-colors ${
              i <= step ? "bg-primary text-primary-foreground" : "bg-surface-3 text-muted-foreground"
            }`}>
              {i + 1}
            </div>
            <span className={`text-xs ${i <= step ? "text-foreground font-medium" : "text-muted-foreground"}`}>{s}</span>
            {i < 2 && <div className="h-px w-6 bg-border" />}
          </div>
        ))}
      </div>

      <AnimatePresence mode="wait">
        <motion.div
          key={step}
          initial={{ opacity: 0, x: 16 }}
          animate={{ opacity: 1, x: 0 }}
          exit={{ opacity: 0, x: -16 }}
          transition={{ duration: duration.normal, ease: ease.out }}
          className="rounded-2xl border border-border bg-surface-1 p-6"
        >
          {step === 0 && (
            <div className="space-y-4">
              <h3 className="text-sm font-semibold text-foreground">Personal Information</h3>
              <div>
                <label className="text-xs text-muted-foreground">Age Category</label>
                <select value={form.AgeCategory} onChange={(e) => set("AgeCategory", e.target.value)} className="mt-1 w-full rounded-xl border border-border bg-background px-3 py-2.5 text-sm focus:ring-2 focus:ring-primary/20 focus:border-primary transition-colors">
                  {ageCategories.map((a) => <option key={a}>{a}</option>)}
                </select>
              </div>
              <div className="flex items-center justify-between py-2">
                <span className="text-sm text-foreground">Sex</span>
                <div className="flex gap-1 bg-surface-3 rounded-xl p-0.5">
                  {["Male", "Female"].map((s) => (
                    <button key={s} onClick={() => set("Sex", s)} className={`rounded-lg px-4 py-1.5 text-xs font-medium transition-all ${form.Sex === s ? "bg-primary text-primary-foreground shadow-sm" : "text-muted-foreground hover:text-foreground"}`}>
                      {s}
                    </button>
                  ))}
                </div>
              </div>
              <div>
                <label className="text-xs text-muted-foreground">Race</label>
                <select value={form.Race} onChange={(e) => set("Race", e.target.value)} className="mt-1 w-full rounded-xl border border-border bg-background px-3 py-2.5 text-sm focus:ring-2 focus:ring-primary/20 focus:border-primary transition-colors">
                  {races.map((r) => <option key={r}>{r}</option>)}
                </select>
              </div>
              <div>
                <div className="flex items-center justify-between">
                  <label className="text-xs text-muted-foreground">BMI</label>
                  <span className="text-xs font-mono tabular-nums text-foreground">{form.BMI}</span>
                </div>
                <input type="range" min={10} max={60} value={form.BMI} onChange={(e) => set("BMI", +e.target.value)} className="mt-1 w-full accent-primary" />
              </div>
            </div>
          )}

          {step === 1 && (
            <div className="space-y-0">
              <h3 className="text-sm font-semibold text-foreground mb-3">Health History</h3>
              <Toggle label="Smoking" value={form.Smoking} onChange={(v) => set("Smoking", v)} />
              <Toggle label="Alcohol Drinking" value={form.AlcoholDrinking} onChange={(v) => set("AlcoholDrinking", v)} />
              <Toggle label="Previous Stroke" value={form.Stroke} onChange={(v) => set("Stroke", v)} />
              <Toggle label="Diabetic" value={form.Diabetic} onChange={(v) => set("Diabetic", v)} />
              <Toggle label="Kidney Disease" value={form.KidneyDisease} onChange={(v) => set("KidneyDisease", v)} />
              <Toggle label="Skin Cancer" value={form.SkinCancer} onChange={(v) => set("SkinCancer", v)} />
              <Toggle label="Asthma" value={form.Asthma} onChange={(v) => set("Asthma", v)} />
            </div>
          )}

          {step === 2 && (
            <div className="space-y-4">
              <h3 className="text-sm font-semibold text-foreground">Current Health</h3>
              {[
                { key: "PhysicalHealth", label: "Physical Health (bad days/month)", max: 30 },
                { key: "MentalHealth", label: "Mental Health (bad days/month)", max: 30 },
                { key: "SleepTime", label: "Sleep Time (hrs)", max: 24 },
              ].map(({ key, label, max }) => (
                <div key={key}>
                  <div className="flex items-center justify-between">
                    <label className="text-xs text-muted-foreground">{label}</label>
                    <span className="text-xs font-mono tabular-nums text-foreground">{(form as Record<string, unknown>)[key] as number}</span>
                  </div>
                  <input type="range" min={key === "SleepTime" ? 1 : 0} max={max} value={(form as Record<string, unknown>)[key] as number} onChange={(e) => set(key, +e.target.value)} className="mt-1 w-full accent-primary" />
                </div>
              ))}
              <Toggle label="Physical Activity" value={form.PhysicalActivity} onChange={(v) => set("PhysicalActivity", v)} />
              <Toggle label="Difficulty Walking" value={form.DiffWalking} onChange={(v) => set("DiffWalking", v)} />
              <div>
                <label className="text-xs text-muted-foreground">General Health</label>
                <select value={form.GenHealth} onChange={(e) => set("GenHealth", e.target.value)} className="mt-1 w-full rounded-xl border border-border bg-background px-3 py-2.5 text-sm focus:ring-2 focus:ring-primary/20 focus:border-primary transition-colors">
                  {genHealthOptions.map((g) => <option key={g}>{g}</option>)}
                </select>
              </div>
            </div>
          )}

          {error && (
            <div className="mt-4 rounded-xl border border-destructive/20 bg-destructive/5 px-3 py-2 text-xs text-destructive">{error}</div>
          )}

          <div className="flex justify-between mt-6 pt-4 border-t border-border">
            <button onClick={() => setStep(Math.max(0, step - 1))} disabled={step === 0} className="inline-flex items-center gap-1 text-xs font-medium text-muted-foreground hover:text-foreground disabled:opacity-30 transition-colors">
              <ArrowLeft className="h-3.5 w-3.5" /> Back
            </button>
            {step < 2 ? (
              <button onClick={() => setStep(step + 1)} className="inline-flex items-center gap-1 rounded-xl bg-primary px-5 py-2 text-xs font-semibold text-primary-foreground transition-all hover:brightness-110 active:scale-[0.98]">
                Next <ArrowRight className="h-3.5 w-3.5" />
              </button>
            ) : (
              <button onClick={submit} disabled={loading} className="inline-flex items-center gap-2 rounded-xl bg-primary px-6 py-2 text-xs font-semibold text-primary-foreground disabled:opacity-50 transition-all hover:brightness-110 active:scale-[0.98]">
                {loading ? <><Loader2 className="h-3.5 w-3.5 animate-spin" /> Predicting...</> : "Get Risk Score"}
              </button>
            )}
          </div>
        </motion.div>
      </AnimatePresence>
    </div>
  );
}
