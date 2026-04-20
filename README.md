# MediCare AI — Intelligent Medical Diagnosis Platform

A production-grade medical AI screening platform powered by **6 deep learning and machine learning models**, trained on over **700,000 medical records and images** across **5 disease areas**. Built with FastAPI, Next.js 16, TensorFlow, and scikit-learn.

---

## Models Overview

### 1. Chest X-ray Scanner (CheXNet)

| Detail | Value |
|--------|-------|
| **Architecture** | DenseNet121 (CheXNet-style) |
| **Dataset** | NIH ChestX-ray14 — 112,000 frontal X-ray images |
| **Training Data** | 86,000 images (77K train / 8.6K val / 25.6K test) |
| **Output** | 14 chest conditions with per-condition probabilities |
| **Type** | Multi-label Image Classification |
| **Performance** | Mean AUC 0.76+ (v3, 2-phase transfer learning) |
| **Training** | Phase 1: frozen DenseNet121 (8 epochs), Phase 2: fine-tune top 80 layers (12 epochs) |
| **Features** | Weighted binary cross-entropy for class imbalance, ModelCheckpoint, EarlyStopping |

**14 Conditions Detected:** Atelectasis, Cardiomegaly, Consolidation, Edema, Effusion, Emphysema, Fibrosis, Hernia, Infiltration, Mass, Nodule, Pleural Thickening, Pneumonia, Pneumothorax

---

### 2. Lung Disease Classifier

| Detail | Value |
|--------|-------|
| **Architecture** | EfficientNetB0 (Transfer Learning, ImageNet) |
| **Dataset** | COVID-19 Radiography Dataset — 21,165 X-ray images |
| **Output** | 4-class: COVID-19, Normal, Lung Opacity, Viral Pneumonia |
| **Type** | Multi-class Image Classification |
| **Performance** | ~90% validation accuracy, 3% train-val gap |
| **Training** | Transfer learning with EfficientNetB0 backbone |

---

### 3. Pneumonia Detector

| Detail | Value |
|--------|-------|
| **Architecture** | DenseNet121 (Transfer Learning) |
| **Dataset** | Chest X-ray Dataset — 5,800+ images |
| **Output** | Binary: Normal vs Pneumonia + confidence score |
| **Type** | Binary Image Classification |
| **Performance** | 91.0% test accuracy |
| **Training** | 2-phase fine-tuning on balanced dataset |

---

### 4. Skin Lesion Classifier

| Detail | Value |
|--------|-------|
| **Architecture** | EfficientNetB0 (Transfer Learning, 2-Phase) |
| **Dataset** | HAM10000 — 10,015 real RGB dermoscopy images |
| **Output** | 7 lesion types with per-class probabilities |
| **Type** | Multi-class Image Classification |
| **Training** | Phase 1: frozen EfficientNetB0 (10 epochs), Phase 2: fine-tune top 40 layers (15 epochs) |
| **Features** | Class-weighted loss for severe imbalance, heavy augmentation (flip, rotate, brightness, contrast, saturation) |

**7 Lesion Types:** Actinic Keratoses (akiec), Basal Cell Carcinoma (bcc), Benign Keratosis (bkl), Dermatofibroma (df), Melanoma (mel), Melanocytic Nevi (nv), Vascular Lesions (vasc)

---

### 5. Heart Disease Risk Predictor

| Detail | Value |
|--------|-------|
| **Architecture** | 4-Model Stacking Ensemble (LightGBM, XGBoost, Random Forest, Gradient Boosting) |
| **Dataset** | CDC BRFSS 2020 — 320,000 survey records |
| **Output** | Heart disease risk % + top 5 risk factors |
| **Type** | Tabular Binary Classification |
| **Performance** | AUC 0.840, 2.3% train-test gap |
| **Feature Engineering** | BMI categories, sleep categories, health score, age ordinal, risk factor count, interaction features (BMI x Age, Health x Sleep, PhysActivity x BMI) |

**Input:** 17 clinical & lifestyle parameters (BMI, smoking, age, sleep, exercise, etc.)

---

### 6. Heart Failure Survival Predictor

| Detail | Value |
|--------|-------|
| **Architecture** | 5-Model Ensemble (XGBoost, Random Forest, SVM, GBM, Logistic Regression) + SHAP |
| **Dataset** | Heart Failure Clinical Records — 299 patients, 12 biomarkers |
| **Output** | Survival probability + 3 key contributing factors with direction |
| **Type** | Clinical Outcome Prediction |
| **Explainability** | SHAP values for feature importance |
| **Risk Tiers** | Low (>75%), Moderate (50-75%), High (30-50%), Critical (<30%) |

**Input:** 12 clinical biomarkers (age, ejection fraction, serum creatinine, serum sodium, CPK, platelets, follow-up time, anaemia, diabetes, high BP, smoking, sex)

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| **Backend** | FastAPI (Python 3.11), Uvicorn |
| **Frontend** | Next.js 16 (App Router), TypeScript, Tailwind CSS 4 |
| **Deep Learning** | TensorFlow 2.16 + Metal GPU (Apple Silicon), Keras |
| **Machine Learning** | scikit-learn, XGBoost, LightGBM |
| **UI Components** | Radix UI, Framer Motion, Recharts |
| **LLM Chat** | Ollama (Gemma 4 8B, local), streaming SSE |
| **Explainability** | SHAP |

---

## Project Structure

```
medicare/
├── backend/
│   ├── main.py                    # FastAPI app, CORS, route registration
│   ├── routes/
│   │   ├── chest_xray.py          # POST /api/predict/chest-xray
│   │   ├── lung_disease.py        # POST /api/predict/lung-disease
│   │   ├── pneumonia.py           # POST /api/predict/pneumonia
│   │   ├── skin_cancer.py         # POST /api/predict/skin-cancer
│   │   ├── heart_disease.py       # POST /api/predict/heart-disease
│   │   ├── heart_failure.py       # POST /api/predict/heart-failure
│   │   └── chat.py                # POST /api/chat (streaming Ollama)
│   ├── inference/
│   │   ├── chest_xray.py          # ChestXrayClassifier (DenseNet121)
│   │   ├── lung_disease.py        # LungDiseaseClassifier (EfficientNetB0)
│   │   ├── pneumonia.py           # PneumoniaClassifier (DenseNet121)
│   │   ├── skin_cancer.py         # SkinCancerClassifier (EfficientNetB0 7-class)
│   │   ├── heart_disease.py       # HeartDiseasePredictor (Ensemble)
│   │   └── heart_failure.py       # HeartFailurePredictor (Ensemble+SHAP)
│   └── training/
│       ├── train_chest_xray.py    # CheXNet v3 training script
│       ├── train_lung_disease.py  # EfficientNetB0 training
│       ├── train_pneumonia.py     # DenseNet121 training
│       ├── train_skin_cancer.py   # Anomaly detection training
│       ├── train_heart_disease.py # Stacking ensemble training
│       └── train_heart_failure.py # Ensemble + SHAP training
├── frontend/
│   └── src/
│       ├── app/
│       │   ├── page.tsx           # Hero landing page
│       │   ├── about/page.tsx     # Model details + accuracy numbers
│       │   ├── chat/page.tsx      # AI chat assistant (Gemma 4)
│       │   ├── chest-xray/page.tsx
│       │   ├── lung-disease/page.tsx
│       │   ├── pneumonia/page.tsx
│       │   ├── skin-cancer/page.tsx
│       │   ├── heart-disease/page.tsx
│       │   └── heart-failure/page.tsx
│       └── components/
│           ├── Navbar.tsx          # Navigation with 7 links + dark mode
│           ├── Footer.tsx          # Disclaimer footer
│           ├── ImageUploader.tsx   # Drag-and-drop image upload
│           ├── ResultCard.tsx      # Color-coded result container
│           ├── DisclaimerBanner.tsx # Medical disclaimer
│           └── charts.tsx          # Recharts: Gauge, Donut, Radar, Bar, etc.
├── models/                        # Trained model files (~360 MB)
├── cdc_brfss/                     # CDC BRFSS heart disease training data
├── covid19_radiography/           # COVID-19 Radiography Dataset
├── ham10000/                      # HAM10000 skin lesion training data
├── heart_failure_clinical_records/# Heart failure clinical dataset
├── nih_chest_xray14/              # NIH ChestX-ray14 training data
├── pneumonia_chest_xray/          # Pneumonia chest X-ray training data
├── demo_data/                     # 20 sample inputs per model
│   ├── chest_xray/                # 20 chest X-ray PNGs
│   ├── lung_disease/              # 20 images (5 per class)
│   ├── pneumonia/                 # 20 images (10 per class)
│   ├── skin_cancer/               # 20 dermoscopy JPGs
│   ├── heart_disease/samples.json # 20 JSON inputs
│   └── heart_failure/samples.json # 20 JSON inputs
└── venv/                          # Python 3.11 virtual environment
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/health` | Health check |
| `POST` | `/api/predict/chest-xray` | Chest X-ray 14-condition scan (image upload) |
| `POST` | `/api/predict/lung-disease` | Lung disease 4-class classifier (image upload) |
| `POST` | `/api/predict/pneumonia` | Pneumonia binary detection (image upload) |
| `POST` | `/api/predict/skin-cancer` | Skin lesion 7-class classification (image upload) |
| `POST` | `/api/predict/heart-disease` | Heart disease risk % (JSON body) |
| `POST` | `/api/predict/heart-failure` | Heart failure survival prediction (JSON body) |
| `POST` | `/api/chat` | Streaming AI chat via Ollama Gemma 4 |
| `GET` | `/api/chat/health` | Ollama / Gemma 4 availability check |

---

## Frontend Pages

| Page | URL | Description |
|------|-----|-------------|
| Home | `/` | Hero landing page, 6 model cards, stats, how-it-works |
| About | `/about` | All 6 models with real accuracy numbers, architecture, tech stack |
| Chest X-ray | `/chest-xray` | Upload X-ray, radar chart + bar chart for 14 conditions |
| Lung Disease | `/lung-disease` | Upload X-ray, donut chart for 4-class probabilities |
| Pneumonia | `/pneumonia` | Upload X-ray, confidence split donut chart |
| Skin Cancer | `/skin-cancer` | Upload dermoscopy image, donut chart + bar chart for 7-class probabilities |
| Heart Disease | `/heart-disease` | 3-step form wizard, gauge chart for risk % |
| Heart Failure | `/heart-failure` | 12-biomarker form, gauge chart + factors bar chart |
| AI Chat | `/chat` | Streaming chat with Gemma 4, suggestions, status indicator |

---

## Data Visualization

Every results page includes rich Recharts visualizations:

- **Gauge Charts** — Radial progress for risk scores and survival probability
- **Radar Chart** — 14-condition overview for chest X-ray (abbreviated labels)
- **Horizontal Bar Chart** — Sorted condition probabilities with color coding
- **Donut Chart** — Class probability distribution for lung disease and skin lesion classification
- **Confidence Split** — Binary outcome donut for pneumonia
- **Factors Bar Chart** — Risk/protective factor comparison for heart failure
- **7-Class Skin Lesion** — Donut + sorted bar chart with dangerous/benign color coding

---

## Quick Start

### Prerequisites
- Python 3.11
- Node.js 18+
- Ollama with Gemma 4 (`ollama pull gemma4`)

### Backend
```bash
cd medicare
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

### Open
- Frontend: http://localhost:3000
- API docs: http://localhost:8000/docs
- AI Chat: http://localhost:3000/chat

---

## Training Summary

| Model | Dataset Size | Key Metric | Status |
|-------|-------------|------------|--------|
| Chest X-ray14 v3 | 86K images | Mean AUC 0.76+ | Training (Phase 2) |
| Lung Disease | 21K images | ~90% val accuracy | Done |
| Pneumonia v2 | 5.8K images | 91.0% test accuracy | Done |
| Skin Lesion v2 | 10K images (HAM10000) | 7-class classification | Training |
| Heart Disease v3 | 320K records | AUC 0.840 | Done |
| Heart Failure | 299 records | SHAP-explainable ensemble | Done |

---

## Demo Data

The `demo_data/` folder contains 20 real samples per model for testing:
- **Image models:** drag and drop files into the frontend upload areas
- **Tabular models:** copy JSON values from `samples.json` into the forms
- Ground truth labels are included as `_label` / `_label_death` fields

---

## Important Disclaimer

MediCare AI is a screening tool designed to assist healthcare professionals. All predictions are probabilistic and should be validated by qualified medical practitioners. This platform is not FDA-approved and should not be used as the sole basis for clinical decisions.

---

## Future Roadmap

- [ ] RAG pipeline (ChromaDB + embeddings) for patient result retrieval
- [ ] Patient database with result history
- [ ] Appointment scheduling
- [ ] WhatsApp integration via Twilio
- [ ] PDF report export
- [ ] Login / authentication system
