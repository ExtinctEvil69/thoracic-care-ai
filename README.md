# MediCare AI — A Multi-Model Medical Screening Platform

**INFO 523 Final Project · Group 1 · University of Arizona**
**Repository:** <https://github.com/ExtinctEvil69/thoracic-care-ai>

MediCare AI unifies **six trained predictive models** behind a single REST API and a reactive Next.js frontend. Four convolutional networks handle medical imaging and two tree-ensembles handle cardiovascular risk. Together the models are trained on **469,250 labelled samples** drawn from six public biomedical benchmarks.

| Deliverable | File |
|---|---|
| Final project report (PDF, 18 pages) | [`Group1_finalprojectreport.pdf`](Group1_finalprojectreport.pdf) |
| LaTeX source for the report | [`Group1_finalprojectreport.tex`](Group1_finalprojectreport.tex) |
| Executable Jupyter notebook (25 / 25 cells, pre-executed) | [`Group1_scriptfile.ipynb`](Group1_scriptfile.ipynb) |
| Training-history and analysis figures | [`models/`](models/) |

---

## 1. Project at a Glance

The project is structured around **two data-mining questions** per the INFO 523 guidelines:

* **Question 1.** Does a single transfer-learning recipe (pretrained CNN + two-phase fine-tune + class-weighted loss + heavy augmentation) generalise across four heterogeneous medical-imaging tasks — 14-label chest X-ray, 4-class lung disease, binary pneumonia, and 7-class dermoscopy — and which techniques are most load-bearing?

* **Question 2.** Do ensemble methods (bagging, boosting, stacking) deliver reliable cardiovascular risk prediction at both population scale (CDC BRFSS 2020, 319,795 rows) and clinical scale (UCI Heart Failure, 299 patients), and which features drive the predictions?

### Headline results (held-out test splits)

| Model | Dataset | Task | Primary metric | Value |
|---|---|---|---|---|
| Chest X-ray | NIH ChestX-ray14 | 14-label multi-path | mean ROC-AUC | **0.7707** |
| Lung Disease | COVID-19 Radiography | 4-class | accuracy / macro-F1 | **0.9471** / 0.94 |
| Pneumonia | Kermany Paediatric CXR | binary | accuracy / ROC-AUC | **0.9359** / **0.96** |
| Skin Lesion | HAM10000 | 7-class | balanced accuracy | **0.8444** |
| Heart Disease | CDC BRFSS 2020 | binary | ROC-AUC (Stacking) | **0.8411** |
| Heart Failure | UCI Heart Failure | binary | ROC-AUC (Random Forest) | **0.9063** |

---

## 2. Question 1 — Imaging Models

### 2.1 Chest X-ray Scanner (14 pathologies)

EfficientNet-B4 backbone at 224×224 with two-phase fine-tune, dampened inverse-frequency class weights `w_k = √(n⁻/n⁺)`, label smoothing ε = 0.05, and two-crop test-time augmentation. Mean ROC-AUC **0.7707** on the held-out test split.

![Chest X-ray training dynamics and per-class AUC](models/chest_xray_history.png)

*Fig. 1 — Two-phase training dynamics. Phase 1 trains only the head (10 epochs), Phase 2 unfreezes the top 40 % of the backbone (25 epochs).*

![Per-pathology AUC, sorted](models/chest_xray_per_class_auc.png)

*Fig. 2 — Per-pathology test AUC. Cardiomegaly / Edema at 0.86 (global silhouettes) down to Infiltration at 0.70 (noisy ground-truth label). Hernia AUC is high but low-confidence because it has only 227 positives in 112,120 images.*

### 2.2 Lung Disease Classifier (4 classes)

EfficientNet-B3 (12.3 M parameters — chosen over B4 to avoid overfitting on 21k images) with end-to-end training plus label smoothing ε = 0.1. Test accuracy **94.71 %**, macro-F1 ≈ 0.94. Dominant residual confusion is COVID-19 vs Viral Pneumonia (≈ 3 % of test cases).

![Lung Disease training curves](models/lung_disease_history.png)

*Fig. 3 — Train / validation accuracy and loss across the two-phase curriculum. The vertical line marks Phase 2 onset where the backbone unfreezes.*

### 2.3 Pneumonia Binary Detector

ResNet50 backbone with minority oversampling of the Normal class; deployed threshold **0.40** (not 0.50) to bias toward recall (≥ 0.95) at the cost of 3–4 specificity points. Test accuracy **93.59 %**, ROC-AUC **≈ 0.96**.

![Pneumonia training curves](models/pneumonia_history.png)

*Fig. 4 — Training curves across 20 epochs.*

![Pneumonia ROC curve](models/pneumonia_roc.png)

*Fig. 5 — ROC curve (validation AUC ≈ 0.98, test AUC ≈ 0.96).*

### 2.4 Skin Lesion Classifier (7 classes)

EfficientNet-B4 with class-weighted categorical cross-entropy `w_k = N/(K·n_k)` and heavy augmentation (flip×2, rot ±20°, zoom ±15 %, shear, brightness, contrast, saturation). Balanced accuracy **84.44 %**, macro-F1 0.8194 on HAM10000. Without augmentation, validation plateaus at 77 % — heavy augmentation alone contributes ≈ 8 balanced-accuracy points.

![Skin lesion training dynamics](models/skin_cancer_v2_history.png)

*Fig. 6 — Training dynamics. The train / validation gap narrows sharply once heavy augmentation enters at epoch 10.*

![Skin lesion per-class scores](models/skin_cancer_scores.png)

*Fig. 7 — Per-class test score breakdown. Classes with support < 3 % (df, vasc) are responsible for most of the residual macro-F1 gap.*

---

## 3. Question 2 — Cardiovascular Ensembles

### 3.1 Heart Disease Risk Predictor (BRFSS 2020, 319,795 rows)

Five-candidate head-to-head comparison on the validation fold: Logistic Regression 0.818 → Random Forest 0.830 → LightGBM 0.838 → XGBoost 0.838 → Gradient Boosting 0.840 → **Stacking 0.8411** (LR meta over four tree base learners). Ten engineered features (BMI × Age, Health × Sleep, composite health score, BMI bucket, etc.) reduce the train/test AUC gap from 4.0 pp to 2.3 pp.

![Top engineered and raw feature importances for the Heart Disease predictor](models/heart_disease_features.png)

*Fig. 8 — LightGBM top-15 feature importances. BMI × Age, raw BMI, and Health × Sleep — the top three positions — are all engineered interaction features, validating the feature-engineering layer.*

### 3.2 Heart Failure Survival Predictor (UCI, 299 patients)

Repeated 10 × 5-fold CV on five candidates; **Random Forest** wins at ROC-AUC **0.9063**, narrowly ahead of Stacking (0.903), Gradient Boosting (0.893), XGBoost (0.880), Logistic Regression (0.846). Random Forest is preferred on grounds of parsimony + SHAP interpretability; the bootstrap 95 % CI is wide (≈ ± 0.04) so differences < 0.02 AUC are not statistically significant.

![Heart Failure model comparison across candidates](models/heart_failure_comparison.png)

*Fig. 9 — Candidate AUCs under repeated 10 × 5-fold CV.*

![Heart Failure SHAP feature importance](models/heart_failure_shap.png)

*Fig. 10 — SHAP summary. The top three drivers — `time × ejection_fraction`, raw `time`, and `ejection_fraction` — are clinically canonical; Random Forest MCC ≈ 0.68 on held-out data exceeds Chicco & Jurman's published 2-feature benchmark of 0.59.*

---

## 4. Challenges Addressed and How We Overcame Them

### 4.1 Real-world healthcare challenges solved

1. **Uneven specialist access** — single REST layer returns probabilities for four imaging modalities plus two tabular risk models in < 300 ms on laptop hardware.
2. **Triage bottleneck** — 14-label Chest X-ray scanner returns all pathology probabilities simultaneously, converting sequential review into a ranked-attention problem.
3. **Inconsistent cardiovascular scoring** — stacked ensemble plus SHAP replaces opaque calculator arithmetic with reproducible, per-feature-auditable risk.
4. **Opacity of AI recommendations** — top-3 SHAP contributors ship with every tabular prediction; image models expose the full per-class distribution.
5. **Offline / privacy constraints** — RAG chat falls back from Gemini to on-device Ollama with identical transport; all six models run on-device.
6. **Binary-decision rigidity** — Pneumonia ships at 0.40 threshold, Heart Disease is deployed as a ranker, every UI shows population context rather than a hard label.

### 4.2 Data-mining challenges overcome

| Challenge | Mitigation | Ablation impact |
|---|---|---|
| Severe class imbalance (Hernia 0.2 %, nv 67 %, BRFSS 8.6 %) | dampened inverse-frequency weights + oversampling | –0.027 AUC removed (Chest X-ray), –0.043 BalAcc (Skin) |
| Train / val overfit | heavy augmentation + label smoothing + dropout | –0.081 BalAcc (Skin, aug removed) |
| Noisy labels (ChestX-ray14 NLP-extracted, ~10 % noise) | label smoothing + per-class AUC reporting | caps Infiltration AUC at 0.70 |
| Small-sample variance (n = 299) | 10 × 5-fold repeated CV + bootstrap CIs | differences < 0.02 AUC not significant |
| ImageNet → medical transfer gap | two-phase fine-tune, BatchNorm frozen, 40 % unfreeze | ratio chosen empirically against 20/60/100 % |
| Feature-engineering lift | 10 interaction features on BRFSS | gap closed 4.0 → 2.3 pp |
| Model-family mismatch across scales | five-candidate head-to-head per problem | Stacking wins BRFSS, RF wins HF |

---

## 5. Datasets

| Model | Dataset | # Samples | Classes | Balance |
|---|---|---:|---:|---|
| Chest X-ray | NIH ChestX-ray14 | 112,120 | 14 | severely imbalanced |
| Lung Disease | COVID-19 Radiography | 21,165 | 4 | moderate |
| Pneumonia | Kermany Paediatric CXR | 5,856 | 2 | imbalanced (73 %) |
| Skin Lesion | HAM10000 | 10,015 | 7 | severely imbalanced (67 % nv) |
| Heart Disease | CDC BRFSS 2020 | 319,795 | 2 | 8.6 % positive |
| Heart Failure | UCI Heart Failure | 299 | 2 | 32 % positive |
| **Total** | | **469,250** | | |

---

## 6. How to Reproduce

### 6.1 Report (PDF)

```bash
pdflatex Group1_finalprojectreport.tex
pdflatex Group1_finalprojectreport.tex     # second pass for cross-references
```

### 6.2 Notebook (runs end-to-end in < 5 min with cached artefacts)

```bash
pip install -r requirements.txt            # numpy, pandas, scikit-learn 1.4, xgboost 2.1, lightgbm 4.5, tensorflow 2.16, shap 0.46
jupyter nbconvert --to notebook --execute Group1_scriptfile.ipynb
```

All random seeds are fixed at 42; the notebook ships with cached model artefacts so inference demos, plotting, and SHAP attribution run without re-training. Full end-to-end training takes ≈ 35 hours on an Apple M-series laptop with the Metal GPU plugin.

### 6.3 Full-stack backend (optional)

```bash
source venv/bin/activate
uvicorn backend.main:app --host 0.0.0.0 --port 8000     # REST API on :8000
cd frontend && npm install && npm run dev               # Next.js frontend on :3000
ollama pull gemma4                                       # or export GEMINI_API_KEY for hosted chat
```

---

## 7. Technology Stack

| Layer | Library / Runtime | Responsibility |
|---|---|---|
| Frontend | Next.js 16 + TypeScript 5 + Tailwind 4 + Recharts 2 | SSR, streaming chat, 11 chart primitives |
| Backend | FastAPI 0.115 + Uvicorn | REST + Server-Sent Events |
| Deep learning | TensorFlow / Keras 2.16 (Metal GPU) | 4 CNN inference graphs |
| Classical ML | scikit-learn 1.4, XGBoost 2.1, LightGBM 4.5 | tabular ensembles + stacking |
| Explainability | SHAP 0.46 | per-prediction feature attribution |
| Retrieval | sentence-transformers 3.0 (MiniLM-L6-v2) + ChromaDB 0.5 | RAG chat |
| LLM | Google Gemini 2.0 Flash (hosted) / Ollama + Gemma 4 (local) | chat generator with automatic failover |

---

## 8. Compute Budget

| Model | Parameters | Train time | Inference latency | On-disk size |
|---|---:|---:|---:|---:|
| Chest X-ray (EfficientNet-B4) | 19.5 M | 18 h | 220 ms / image | 315 MB |
| Lung Disease (EfficientNet-B3) | 12.3 M | 4 h | 180 ms / image | 117 MB |
| Pneumonia (ResNet50) | 25.6 M | 2 h | 120 ms / image | 243 MB |
| Skin Lesion (EfficientNet-B4) | 19.5 M | 8 h | 260 ms / image | 169 MB |
| Heart Disease (Stacking) | — | 20 min | < 5 ms / row | 2.2 MB |
| Heart Failure (Random Forest) | — | < 1 min | < 1 ms / row | 620 KB |

---

## 9. Medical Disclaimer

MediCare AI is a screening and educational tool only. All predictions are probabilistic and must be validated by a qualified medical practitioner. The platform is **not FDA-approved** and must not be used as the sole basis for clinical decisions, triage, or self-diagnosis. In case of emergency, contact local emergency services immediately.

---

## 10. References

1. Wang et al. *ChestX-ray8: Hospital-scale chest X-ray database*. IEEE CVPR 2017.
2. Rajpurkar et al. *CheXNet: Radiologist-level pneumonia detection*. arXiv:1711.05225, 2017.
3. Tan & Le. *EfficientNet: Rethinking model scaling*. ICML 2019.
4. He et al. *Deep residual learning for image recognition*. IEEE CVPR 2016.
5. Kermany et al. *Identifying medical diagnoses by image-based deep learning*. Cell 172(5), 2018.
6. Chowdhury et al. *Can AI help in screening viral and COVID-19 pneumonia?* IEEE Access 8, 2020.
7. Tschandl et al. *HAM10000 dataset*. Scientific Data 5, 2018.
8. Chicco & Jurman. *ML can predict heart failure survival from serum creatinine and EF alone*. BMC Med Inform Decis Mak 20, 2020.
9. CDC. *Behavioral Risk Factor Surveillance System (BRFSS) 2020*.
10. Breiman. *Random Forests*. Machine Learning 45(1), 2001.
11. Chen & Guestrin. *XGBoost: A scalable tree boosting system*. KDD 2016.
12. Ke et al. *LightGBM*. NeurIPS 2017.
13. Lundberg & Lee. *A unified approach to interpreting model predictions*. NeurIPS 2017.
