"use client";

import { useCallback, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Upload, X, ImageIcon } from "lucide-react";
import { cn } from "@/lib/utils";
import { scaleIn, ease, duration } from "@/lib/motion";

interface ImageUploaderProps {
  onFileSelect: (file: File | null) => void;
  accept?: string;
  maxSizeMB?: number;
}

export default function ImageUploader({
  onFileSelect,
  accept = "image/png,image/jpeg,image/jpg",
  maxSizeMB = 10,
}: ImageUploaderProps) {
  const [preview, setPreview] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleFile = useCallback(
    (file: File) => {
      setError(null);
      if (!file.type.startsWith("image/")) {
        setError("Please upload an image file (PNG, JPG).");
        return;
      }
      if (file.size > maxSizeMB * 1024 * 1024) {
        setError(`File size must be under ${maxSizeMB}MB.`);
        return;
      }
      const url = URL.createObjectURL(file);
      setPreview(url);
      onFileSelect(file);
    },
    [maxSizeMB, onFileSelect]
  );

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setDragActive(false);
      const file = e.dataTransfer.files?.[0];
      if (file) handleFile(file);
    },
    [handleFile]
  );

  const handleChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      if (file) handleFile(file);
    },
    [handleFile]
  );

  function clear() {
    setPreview(null);
    setError(null);
    onFileSelect(null);
  }

  return (
    <div className="w-full">
      <AnimatePresence mode="wait">
        {preview ? (
          <motion.div
            key="preview"
            variants={scaleIn}
            initial="hidden"
            animate="visible"
            exit="exit"
            className="relative rounded-2xl border border-border bg-surface-1 overflow-hidden glow-soft"
          >
            <div className="bg-surface-2/50 p-3">
              <img
                src={preview}
                alt="Upload preview"
                className="w-full max-h-72 object-contain rounded-xl"
              />
            </div>
            <motion.button
              whileHover={{ scale: 1.05 }}
              whileTap={{ scale: 0.95 }}
              onClick={clear}
              className="absolute top-4 right-4 flex h-8 w-8 items-center justify-center rounded-xl bg-surface-1/90 backdrop-blur-sm border border-border text-muted-foreground hover:text-destructive hover:border-destructive/30 transition-colors"
            >
              <X className="h-4 w-4" />
            </motion.button>
            <div className="px-4 py-3 border-t border-border flex items-center gap-2 text-xs text-muted-foreground">
              <ImageIcon className="h-3.5 w-3.5" />
              Image loaded — ready for analysis
            </div>
          </motion.div>
        ) : (
          <motion.label
            key="dropzone"
            variants={scaleIn}
            initial="hidden"
            animate="visible"
            exit="exit"
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={handleDrop}
            className={cn(
              "flex flex-col items-center justify-center gap-4 rounded-2xl border-2 border-dashed p-12 cursor-pointer transition-all",
              dragActive
                ? "border-primary bg-primary/4 glow-teal"
                : "border-border hover:border-primary/40 hover:bg-surface-2/50"
            )}
          >
            <motion.div
              animate={dragActive ? { scale: 1.05, y: -2 } : { scale: 1, y: 0 }}
              transition={{ duration: duration.fast, ease: ease.snap }}
              className="flex h-14 w-14 items-center justify-center rounded-2xl bg-primary/8 text-primary"
            >
              <Upload className="h-6 w-6" />
            </motion.div>
            <div className="text-center">
              <p className="text-sm font-medium text-foreground">
                Drop your medical image here
              </p>
              <p className="text-xs text-muted-foreground mt-1.5">
                or click to browse — PNG, JPG up to {maxSizeMB}MB
              </p>
            </div>
            <input
              type="file"
              accept={accept}
              onChange={handleChange}
              className="hidden"
            />
          </motion.label>
        )}
      </AnimatePresence>

      <AnimatePresence>
        {error && (
          <motion.p
            initial={{ opacity: 0, y: -4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -4 }}
            className="mt-2 text-xs text-destructive"
          >
            {error}
          </motion.p>
        )}
      </AnimatePresence>
    </div>
  );
}
