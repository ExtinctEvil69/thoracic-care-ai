"use client";

import { motion } from "framer-motion";
import { ShieldAlert } from "lucide-react";
import { fadeIn } from "@/lib/motion";

export default function DisclaimerBanner() {
  return (
    <motion.div
      variants={fadeIn}
      initial="hidden"
      animate="visible"
      className="rounded-xl border border-warning/15 bg-warning/4 px-4 py-3"
    >
      <div className="flex items-start gap-3">
        <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-warning/10 mt-0.5">
          <ShieldAlert className="h-3.5 w-3.5 text-warning" />
        </div>
        <div>
          <p className="text-xs font-medium text-foreground/80 mb-0.5">Medical Disclaimer</p>
          <p className="text-[11px] leading-relaxed text-muted-foreground">
            This tool provides AI-assisted screening results for informational purposes only.
            It is not a substitute for professional medical advice, diagnosis, or treatment.
            Always consult a qualified healthcare provider.
          </p>
        </div>
      </div>
    </motion.div>
  );
}
