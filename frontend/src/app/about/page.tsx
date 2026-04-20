"use client";

import { motion } from "framer-motion";
import {
  Brain, Database, Shield, Activity, Stethoscope, Wind,
  Heart, HeartPulse, CheckCircle2, TrendingUp, Info,
} from "lucide-react";
import { fadeUp, stagger } from "@/lib/motion";

const models = [
  {
    name: "Chest X-ray Scanner", icon: Stethoscope, accent: "text-primary", accentBg: "bg-primary/8",
    arch: "EfficientNetB4 (Transfer Learning, 2-Phase)", dataset: "NIH ChestX-ray14 — 112,000 X-ray images",
    output: "14 chest conditions with per-condition probabilities", type: "Multi-label Image Classification",
    metric: "0.7707", metricLabel: "Mean AUC",
    training: "86K images, AdamW + CutOut augmentation, TTA evaluation, sqrt-dampened class weights",
  },
  {
    name: "Lung Disease Classifier", icon: Wind, accent: "text-accent", accentBg: "bg-accent/8",
    arch: "EfficientNetB3 (Transfer Learning)", dataset: "COVID-19 Radiography Dataset — 21,165 X-ray images",
    output: "COVID-19, Normal, Lung Opacity, Viral Pneumonia", type: "Multi-class Image Classification",
    metric: "94.71%", metricLabel: "Test Accuracy",
    training: "3% train-val gap, ImageNet pretrained backbone",
  },
  {
    name: "Pneumonia Detector", icon: Stethoscope, accent: "text-primary", accentBg: "bg-primary/8",
    arch: "ResNet50 (Transfer Learning)", dataset: "Chest X-ray Dataset — 5,800+ images",
    output: "Normal vs Pneumonia", type: "Binary Image Classification",
    metric: "93.59%", metricLabel: "Test Accuracy",
    training: "2-phase fine-tuning, balanced dataset",
  },
  {
    name: "Skin Lesion Classifier", icon: Shield, accent: "text-warning", accentBg: "bg-warning/8",
    arch: "EfficientNetB4 (Transfer Learning, 2-Phase)", dataset: "HAM10000 — 10,015 real RGB dermoscopy images",
    output: "7 lesion types: Melanoma, BCC, Actinic Keratoses, Benign Keratosis, Dermatofibroma, Melanocytic Nevi, Vascular Lesions",
    type: "Multi-class Image Classification", metric: "83.13%", metricLabel: "Test Accuracy",
    training: "Balanced Accuracy 84.44%, Macro F1 81.94%, heavy augmentation, 2-phase fine-tuning on HAM10000",
  },
  {
    name: "Heart Disease Predictor", icon: Heart, accent: "text-destructive", accentBg: "bg-destructive/8",
    arch: "Gradient Boosting", dataset: "CDC BRFSS 2020 — 320,000 survey records",
    output: "Heart Disease Risk % with top risk factors", type: "Tabular Binary Classification",
    metric: "0.8400", metricLabel: "Test AUC",
    training: "Feature engineering, 2.3% train-test gap, no overfitting",
  },
  {
    name: "Heart Failure Predictor", icon: HeartPulse, accent: "text-success", accentBg: "bg-success/8",
    arch: "Random Forest", dataset: "Heart Failure Clinical Records — 299 patients, 12 biomarkers",
    output: "Survival Probability with explainable key factors", type: "Clinical Outcome Prediction",
    metric: "0.9063", metricLabel: "Test AUC",
    training: "Clinical-feature model with strong discrimination and explainable key factors",
  },
];

export default function AboutPage() {
  return (
    <div className="mx-auto max-w-4xl px-6 py-12">
      {/* Header */}
      <motion.div initial="hidden" animate="visible" variants={stagger(0.08)} className="mb-14">
        <motion.h1 variants={fadeUp} custom={0} className="text-3xl font-bold text-foreground">
          About MediCare AI
        </motion.h1>
        <motion.p variants={fadeUp} custom={1} className="mt-2 text-sm text-muted-foreground max-w-2xl">
          A production-grade medical screening platform powered by 6 AI models,
          trained on over 700,000 medical records and images across 5 disease areas.
        </motion.p>
      </motion.div>

      {/* Stats */}
      <motion.div initial="hidden" whileInView="visible" viewport={{ once: true }} variants={stagger(0.06)} className="grid grid-cols-2 sm:grid-cols-4 gap-3 mb-14">
        {[
          { icon: Brain, value: "6", label: "AI Models", accent: "text-primary" },
          { icon: Database, value: "700K+", label: "Training Samples", accent: "text-accent" },
          { icon: Shield, value: "5", label: "Disease Areas", accent: "text-warning" },
          { icon: Activity, value: "< 3s", label: "Avg. Inference", accent: "text-destructive" },
        ].map((stat, i) => {
          const Icon = stat.icon;
          return (
            <motion.div key={stat.label} variants={fadeUp} custom={i} className="rounded-2xl border border-border bg-surface-1 p-4 text-center">
              <Icon className={`h-4 w-4 mx-auto mb-2 ${stat.accent}`} />
              <div className="text-xl font-bold text-foreground tabular-nums">{stat.value}</div>
              <div className="text-[10px] text-muted-foreground uppercase tracking-wide">{stat.label}</div>
            </motion.div>
          );
        })}
      </motion.div>

      {/* Architecture */}
      <motion.div initial="hidden" whileInView="visible" viewport={{ once: true }} variants={stagger(0.06)} className="mb-14">
        <motion.h2 variants={fadeUp} custom={0} className="text-lg font-bold text-foreground mb-1">Architecture</motion.h2>
        <motion.p variants={fadeUp} custom={1} className="text-xs text-muted-foreground mb-5 max-w-2xl">
          Deep learning for medical imaging, classical ML for clinical data. Screening models run locally on your machine, while the optional chat assistant can use a configured cloud or local LLM backend.
        </motion.p>
        <div className="grid sm:grid-cols-3 gap-3">
          {[
            { icon: TrendingUp, title: "Deep Learning", items: ["EfficientNetB3/B4", "ResNet50", "Transfer Learning", "2-Phase Fine-tuning"] },
            { icon: Brain, title: "Machine Learning", items: ["XGBoost", "LightGBM", "Random Forest", "Stacking Ensembles"] },
            { icon: CheckCircle2, title: "Explainability", items: ["SHAP Values", "Risk Factor Ranking", "Confidence Scores", "Per-class AUC"] },
          ].map((col, i) => {
            const Icon = col.icon;
            return (
              <motion.div key={col.title} variants={fadeUp} custom={i + 2} className="rounded-2xl border border-border bg-surface-1 p-4">
                <Icon className="h-4 w-4 text-primary mb-2.5" />
                <h3 className="text-sm font-semibold text-foreground mb-2">{col.title}</h3>
                <ul className="space-y-1">
                  {col.items.map((item) => (
                    <li key={item} className="flex items-center gap-2 text-xs text-muted-foreground">
                      <div className="h-1 w-1 rounded-full bg-primary/30 shrink-0" />
                      {item}
                    </li>
                  ))}
                </ul>
              </motion.div>
            );
          })}
        </div>
      </motion.div>

      {/* Models */}
      <h2 className="text-lg font-bold text-foreground mb-5">Our Models</h2>
      <motion.div initial="hidden" whileInView="visible" viewport={{ once: true }} variants={stagger(0.06)} className="space-y-3">
        {models.map((model, i) => {
          const Icon = model.icon;
          return (
            <motion.div key={model.name} variants={fadeUp} custom={i} className="rounded-2xl border border-border bg-surface-1 p-5">
              <div className="flex items-start gap-3">
                <div className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-xl ${model.accentBg}`}>
                  <Icon className={`h-4 w-4 ${model.accent}`} />
                </div>
                <div className="flex-1 min-w-0">
                  <div className="flex items-center justify-between gap-3 flex-wrap">
                    <h3 className="text-sm font-semibold text-foreground">{model.name}</h3>
                    <div className="inline-flex items-center gap-1.5 rounded-lg bg-primary/8 px-2.5 py-1 text-[10px] font-semibold text-primary">
                      {model.metricLabel}: {model.metric}
                    </div>
                  </div>
                  <div className="mt-2.5 grid gap-1.5 sm:grid-cols-2 text-xs">
                    <div><span className="text-muted-foreground">Architecture: </span><span className="text-foreground">{model.arch}</span></div>
                    <div><span className="text-muted-foreground">Type: </span><span className="text-foreground">{model.type}</span></div>
                    <div className="sm:col-span-2"><span className="text-muted-foreground">Dataset: </span><span className="text-foreground">{model.dataset}</span></div>
                    <div className="sm:col-span-2"><span className="text-muted-foreground">Output: </span><span className="text-foreground">{model.output}</span></div>
                    <div className="sm:col-span-2"><span className="text-muted-foreground">Training: </span><span className="text-foreground">{model.training}</span></div>
                  </div>
                </div>
              </div>
            </motion.div>
          );
        })}
      </motion.div>

      {/* Tech Stack */}
      <motion.div initial="hidden" whileInView="visible" viewport={{ once: true }} variants={stagger(0.06)} className="mt-14 mb-12">
        <motion.h2 variants={fadeUp} custom={0} className="text-lg font-bold text-foreground mb-5">Tech Stack</motion.h2>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
          {[
            { label: "Backend", items: ["FastAPI", "Python 3.11"] },
            { label: "ML/DL", items: ["TensorFlow", "scikit-learn", "XGBoost", "LightGBM"] },
            { label: "Frontend", items: ["Next.js 16", "TypeScript", "Tailwind CSS"] },
            { label: "Infra", items: ["Local inference", "Metal GPU", "Ollama (LLM)"] },
          ].map((col, i) => (
            <motion.div key={col.label} variants={fadeUp} custom={i + 1} className="rounded-xl border border-border bg-surface-1 p-3.5">
              <div className="text-[10px] font-bold text-primary uppercase tracking-wider mb-2">{col.label}</div>
              {col.items.map((item) => (
                <div key={item} className="text-xs text-muted-foreground py-0.5">{item}</div>
              ))}
            </motion.div>
          ))}
        </div>
      </motion.div>

      {/* Disclaimer */}
      <div className="rounded-2xl bg-surface-2/50 border border-border p-8 text-center">
        <h3 className="text-sm font-semibold text-foreground mb-2">Important Notice</h3>
        <p className="text-xs text-muted-foreground max-w-2xl mx-auto leading-relaxed">
          MediCare AI is a screening tool designed to assist healthcare professionals.
          All predictions are probabilistic and should be validated by qualified medical practitioners.
          This platform is not FDA-approved and should not be used as the sole basis for clinical decisions.
        </p>
      </div>
    </div>
  );
}
