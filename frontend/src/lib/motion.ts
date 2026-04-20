/**
 * MediCare AI — Motion System
 * Premium, restrained animations for a clinical interface.
 * All durations/easings tuned for perceived performance and trust.
 */

// ── Easings ──────────────────────────────────────────────────────────────
export const ease = {
  /** Default — smooth deceleration */
  out: [0.22, 1, 0.36, 1] as const,
  /** Entrance — subtle spring feel */
  spring: [0.34, 1.56, 0.64, 1] as const,
  /** Interaction — snappy press/release */
  snap: [0.4, 0, 0.2, 1] as const,
  /** Gentle — for slow ambient motion */
  gentle: [0.45, 0, 0.55, 1] as const,
};

// ── Durations ────────────────────────────────────────────────────────────
export const duration = {
  fast: 0.15,
  normal: 0.25,
  slow: 0.4,
  page: 0.5,
};

// ── Variant factories ────────────────────────────────────────────────────

/** Fade up — default page section entrance */
export const fadeUp = {
  hidden: { opacity: 0, y: 16 },
  visible: (i: number = 0) => ({
    opacity: 1,
    y: 0,
    transition: {
      delay: i * 0.06,
      duration: duration.slow,
      ease: ease.out,
    },
  }),
};

/** Fade in — no vertical movement */
export const fadeIn = {
  hidden: { opacity: 0 },
  visible: (i: number = 0) => ({
    opacity: 1,
    transition: {
      delay: i * 0.06,
      duration: duration.normal,
      ease: ease.out,
    },
  }),
};

/** Scale in — for cards, modals */
export const scaleIn = {
  hidden: { opacity: 0, scale: 0.96 },
  visible: {
    opacity: 1,
    scale: 1,
    transition: { duration: duration.normal, ease: ease.out },
  },
  exit: {
    opacity: 0,
    scale: 0.96,
    transition: { duration: duration.fast, ease: ease.snap },
  },
};

/** Slide in from right — for panels */
export const slideInRight = {
  hidden: { opacity: 0, x: 24 },
  visible: {
    opacity: 1,
    x: 0,
    transition: { duration: duration.normal, ease: ease.out },
  },
  exit: {
    opacity: 0,
    x: 24,
    transition: { duration: duration.fast, ease: ease.snap },
  },
};

/** Stagger container */
export const stagger = (staggerDelay = 0.06) => ({
  hidden: {},
  visible: {
    transition: { staggerChildren: staggerDelay },
  },
});

// ── Interaction presets ──────────────────────────────────────────────────

/** Subtle hover lift for cards */
export const hoverLift = {
  whileHover: { y: -2, transition: { duration: duration.fast, ease: ease.snap } },
  whileTap: { scale: 0.985, transition: { duration: 0.1, ease: ease.snap } },
};

/** Button press */
export const buttonPress = {
  whileTap: { scale: 0.97, transition: { duration: 0.1, ease: ease.snap } },
};

/** Gentle pulse for status indicators */
export const pulse = {
  animate: {
    scale: [1, 1.05, 1],
    opacity: [0.7, 1, 0.7],
    transition: { duration: 2, repeat: Infinity, ease: ease.gentle },
  },
};
