"use client";

import { motion } from "framer-motion";
import { cn } from "@/lib/utils";
import { scaleIn } from "@/lib/motion";

interface ResultCardProps {
  label: string;
  color: "green" | "yellow" | "orange" | "red";
  children: React.ReactNode;
}

const colorMap = {
  green: {
    card: "border-success/20 bg-success/4",
    badge: "bg-success/10 text-success border border-success/20",
    glow: "shadow-[0_0_40px_-12px] shadow-success/10",
  },
  yellow: {
    card: "border-warning/20 bg-warning/4",
    badge: "bg-warning/10 text-warning border border-warning/20",
    glow: "shadow-[0_0_40px_-12px] shadow-warning/10",
  },
  orange: {
    card: "border-orange-500/20 bg-orange-500/4",
    badge: "bg-orange-500/10 text-orange-500 border border-orange-500/20",
    glow: "shadow-[0_0_40px_-12px] shadow-orange-500/10",
  },
  red: {
    card: "border-destructive/20 bg-destructive/4",
    badge: "bg-destructive/10 text-destructive border border-destructive/20",
    glow: "shadow-[0_0_40px_-12px] shadow-destructive/10",
  },
};

export default function ResultCard({ label, color, children }: ResultCardProps) {
  const styles = colorMap[color];

  return (
    <motion.div
      variants={scaleIn}
      initial="hidden"
      animate="visible"
      className={cn(
        "rounded-2xl border p-6 backdrop-blur-sm",
        styles.card,
        styles.glow
      )}
    >
      <div className="flex items-center gap-3 mb-5">
        <div className={cn("h-2 w-2 rounded-full", {
          "bg-success": color === "green",
          "bg-warning": color === "yellow",
          "bg-orange-500": color === "orange",
          "bg-destructive": color === "red",
        })} />
        <span className={cn("rounded-lg px-3 py-1 text-xs font-semibold tracking-wide", styles.badge)}>
          {label}
        </span>
      </div>
      {children}
    </motion.div>
  );
}
