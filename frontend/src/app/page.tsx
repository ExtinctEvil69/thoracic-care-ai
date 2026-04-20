"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import {
  Activity,
  Wind,
  Stethoscope,
  Shield,
  Heart,
  HeartPulse,
  ArrowRight,
  Sparkles,
  Brain,
  Upload,
  FileCheck,
  MessageCircle,
} from "lucide-react";
import { fadeUp, stagger, hoverLift, ease, duration } from "@/lib/motion";

const tools = [
  {
    href: "/chest-xray",
    icon: Stethoscope,
    title: "Chest X-ray Scanner",
    description: "Screen for 14 chest conditions from a single X-ray using EfficientNetB4 AI.",
    badge: "Image AI",
    accent: "text-primary",
    accentBg: "bg-primary/8",
  },
  {
    href: "/lung-disease",
    icon: Wind,
    title: "Lung Disease",
    description: "Detect COVID-19, Viral Pneumonia, Lung Opacity, and Normal from X-rays.",
    badge: "Image AI",
    accent: "text-accent",
    accentBg: "bg-accent/8",
  },
  {
    href: "/pneumonia",
    icon: Stethoscope,
    title: "Pneumonia Detection",
    description: "Binary classification of chest X-rays with high-accuracy ResNet50.",
    badge: "Image AI",
    accent: "text-primary",
    accentBg: "bg-primary/8",
  },
  {
    href: "/skin-cancer",
    icon: Shield,
    title: "Skin Lesion Analysis",
    description: "7-class dermoscopy classification trained on 10,000+ HAM10000 images.",
    badge: "Image AI",
    accent: "text-warning",
    accentBg: "bg-warning/8",
  },
  {
    href: "/heart-disease",
    icon: Heart,
    title: "Heart Disease Risk",
    description: "Predict cardiovascular risk from lifestyle data using ensemble ML.",
    badge: "Clinical AI",
    accent: "text-destructive",
    accentBg: "bg-destructive/8",
  },
  {
    href: "/heart-failure",
    icon: HeartPulse,
    title: "Heart Failure",
    description: "Survival prediction using 12 biomarkers with SHAP-explainable analysis.",
    badge: "Clinical AI",
    accent: "text-success",
    accentBg: "bg-success/8",
  },
];

const steps = [
  { icon: Upload, title: "Upload or Enter Data", description: "Medical image or clinical parameters through an intuitive interface." },
  { icon: Brain, title: "AI Analysis", description: "Dedicated deep learning and ML models analyze your data in seconds." },
  { icon: FileCheck, title: "Get Results", description: "Detailed predictions with confidence scores and recommendations." },
];

export default function HomePage() {
  return (
    <div className="relative">
      {/* Hero */}
      <section className="relative overflow-hidden">
        <div className="ambient-mesh" />
        <div className="relative mx-auto max-w-5xl px-6 py-20 sm:py-28 lg:py-36">
          <motion.div
            className="text-center"
            initial="hidden"
            animate="visible"
            variants={stagger(0.1)}
          >
            <motion.div
              variants={fadeUp}
              custom={0}
              className="inline-flex items-center gap-2 rounded-full border border-primary/15 bg-primary/5 px-4 py-1.5 text-xs font-medium text-primary mb-8"
            >
              <Sparkles className="h-3.5 w-3.5" />
              Powered by 6 AI Models
            </motion.div>

            <motion.h1
              variants={fadeUp}
              custom={1}
              className="text-4xl font-bold tracking-tight text-foreground sm:text-5xl lg:text-6xl leading-[1.1]"
            >
              Intelligent Medical{" "}
              <span className="bg-gradient-to-r from-primary to-accent bg-clip-text text-transparent">
                Screening
              </span>
            </motion.h1>

            <motion.p
              variants={fadeUp}
              custom={2}
              className="mt-6 text-base leading-relaxed text-muted-foreground max-w-2xl mx-auto"
            >
              Screen for lung diseases, pneumonia, skin cancer, and heart conditions
              using state-of-the-art AI trained on{" "}
              <span className="text-foreground font-medium">700,000+ medical records</span>.
            </motion.p>

            <motion.div
              variants={fadeUp}
              custom={3}
              className="mt-10 flex flex-col sm:flex-row items-center justify-center gap-3"
            >
              <Link
                href="/chest-xray"
                className="inline-flex items-center gap-2 rounded-xl bg-primary px-6 py-3 text-sm font-semibold text-primary-foreground transition-all hover:brightness-110 active:scale-[0.98]"
              >
                Start Screening
                <ArrowRight className="h-4 w-4" />
              </Link>
              <Link
                href="/about"
                className="inline-flex items-center gap-2 rounded-xl border border-border bg-surface-1 px-6 py-3 text-sm font-semibold text-foreground transition-all hover:bg-surface-2"
              >
                View Models
              </Link>
            </motion.div>
          </motion.div>
        </div>
      </section>

      {/* Stats */}
      <section className="border-y border-border bg-surface-1/50 backdrop-blur-sm">
        <div className="mx-auto max-w-5xl px-6 py-5">
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4 text-center">
            {[
              { value: "6", label: "AI Models" },
              { value: "700K+", label: "Training Samples" },
              { value: "4", label: "Image Classifiers" },
              { value: "2", label: "Clinical Predictors" },
            ].map((stat) => (
              <div key={stat.label}>
                <div className="text-xl font-bold text-primary tabular-nums">{stat.value}</div>
                <div className="text-[11px] text-muted-foreground uppercase tracking-wide">{stat.label}</div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Tool cards */}
      <section className="mx-auto max-w-5xl px-6 py-16">
        <motion.div
          initial="hidden"
          whileInView="visible"
          viewport={{ once: true }}
          variants={stagger(0.06)}
          className="text-center mb-12"
        >
          <motion.h2 variants={fadeUp} custom={0} className="text-2xl font-bold text-foreground">
            Screening Tools
          </motion.h2>
          <motion.p variants={fadeUp} custom={1} className="mt-2 text-sm text-muted-foreground max-w-lg mx-auto">
            Each tool is powered by a dedicated model trained on real medical data.
          </motion.p>
        </motion.div>

        <motion.div
          initial="hidden"
          whileInView="visible"
          viewport={{ once: true, margin: "-40px" }}
          variants={stagger(0.06)}
          className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3"
        >
          {tools.map((tool, i) => {
            const Icon = tool.icon;
            return (
              <motion.div key={tool.href} variants={fadeUp} custom={i}>
                <Link
                  href={tool.href}
                  className="group relative flex flex-col h-full rounded-2xl border border-border bg-surface-1 p-5 transition-all hover:border-primary/20 hover:bg-surface-2/50 hover:shadow-lg hover:shadow-black/5 dark:hover:shadow-black/20"
                >
                  <div className="flex items-start justify-between mb-3">
                    <div className={`flex h-10 w-10 items-center justify-center rounded-xl ${tool.accentBg}`}>
                      <Icon className={`h-5 w-5 ${tool.accent}`} />
                    </div>
                    <span className="text-[10px] font-medium uppercase tracking-wider text-muted-foreground/60 bg-surface-3 rounded-md px-2 py-0.5">
                      {tool.badge}
                    </span>
                  </div>
                  <h3 className="text-sm font-semibold text-foreground group-hover:text-primary transition-colors">
                    {tool.title}
                  </h3>
                  <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground flex-1">
                    {tool.description}
                  </p>
                  <div className="mt-4 flex items-center text-xs font-medium text-primary opacity-0 group-hover:opacity-100 transition-opacity">
                    Open <ArrowRight className="ml-1 h-3 w-3" />
                  </div>
                </Link>
              </motion.div>
            );
          })}
        </motion.div>
      </section>

      {/* How it works */}
      <section className="border-t border-border bg-surface-1/30">
        <div className="mx-auto max-w-5xl px-6 py-16">
          <motion.div
            initial="hidden"
            whileInView="visible"
            viewport={{ once: true }}
            variants={stagger(0.08)}
          >
            <motion.h2 variants={fadeUp} custom={0} className="text-2xl font-bold text-foreground text-center">
              How It Works
            </motion.h2>
            <motion.p variants={fadeUp} custom={1} className="mt-2 text-sm text-muted-foreground text-center mb-10">
              Three steps to AI-powered medical insights.
            </motion.p>

            <div className="grid gap-6 sm:grid-cols-3">
              {steps.map((step, i) => {
                const Icon = step.icon;
                return (
                  <motion.div
                    key={step.title}
                    variants={fadeUp}
                    custom={i + 2}
                    className="text-center"
                  >
                    <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-primary/8 text-primary mb-4">
                      <Icon className="h-5 w-5" />
                    </div>
                    <div className="text-[10px] font-bold text-primary uppercase tracking-wider mb-1.5">
                      Step {i + 1}
                    </div>
                    <h3 className="text-sm font-semibold text-foreground">{step.title}</h3>
                    <p className="mt-1.5 text-xs text-muted-foreground leading-relaxed">{step.description}</p>
                  </motion.div>
                );
              })}
            </div>
          </motion.div>
        </div>
      </section>

      {/* CTA */}
      <section className="mx-auto max-w-5xl px-6 py-16">
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }}
          className="rounded-2xl bg-gradient-to-br from-primary/10 to-accent/10 border border-primary/15 p-10 text-center"
        >
          <h2 className="text-2xl font-bold text-foreground">Ready to Screen?</h2>
          <p className="mt-3 text-sm text-muted-foreground max-w-md mx-auto">
            Get started with any of our 6 AI-powered screening tools. Fast, accurate, and explainable.
          </p>
          <div className="mt-6 flex flex-col sm:flex-row items-center justify-center gap-3">
            <Link
              href="/lung-disease"
              className="inline-flex items-center gap-2 rounded-xl bg-primary px-6 py-3 text-sm font-semibold text-primary-foreground transition-all hover:brightness-110 active:scale-[0.98]"
            >
              Get Started <ArrowRight className="h-4 w-4" />
            </Link>
            <Link
              href="/chat"
              className="inline-flex items-center gap-2 rounded-xl border border-border bg-surface-1 px-6 py-3 text-sm font-semibold text-foreground transition-all hover:bg-surface-2"
            >
              <MessageCircle className="h-4 w-4" />
              Ask AI Assistant
            </Link>
          </div>
        </motion.div>
      </section>
    </div>
  );
}
