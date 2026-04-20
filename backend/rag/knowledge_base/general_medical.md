# General Medical Knowledge — MediCare AI

## About MediCare AI
MediCare AI is an intelligent medical screening platform powered by 6 AI models trained on over 700,000 medical records and images across 5 disease areas. The platform runs entirely locally — no patient data leaves the user's machine. All models provide probabilistic screening results and are NOT substitutes for professional medical diagnosis.

## The 6 AI Models

### 1. Chest X-ray Scanner
- **Architecture:** EfficientNetB4 with 2-phase transfer learning
- **Dataset:** NIH ChestX-ray14 — 112,120 frontal-view X-ray images
- **Output:** 14 chest conditions with per-condition probabilities
- **Performance:** Mean AUC ~0.77
- **Conditions:** Atelectasis, Cardiomegaly, Consolidation, Edema, Effusion, Emphysema, Fibrosis, Hernia, Infiltration, Mass, Nodule, Pleural Thickening, Pneumonia, Pneumothorax

### 2. Lung Disease Classifier
- **Architecture:** EfficientNetB3 with transfer learning
- **Dataset:** COVID-19 Radiography Dataset — 21,165 images
- **Output:** COVID-19, Lung Opacity, Normal, Viral Pneumonia
- **Performance:** 94.71% test accuracy

### 3. Pneumonia Detector
- **Architecture:** ResNet50 with 2-phase transfer learning
- **Dataset:** Chest X-ray dataset — 5,800+ images
- **Output:** Normal vs Pneumonia (binary)
- **Performance:** 93.59% test accuracy

### 4. Skin Lesion Classifier
- **Architecture:** EfficientNetB4 with 2-phase transfer learning
- **Dataset:** HAM10000 — 10,015 dermoscopy images
- **Output:** 7 skin lesion types
- **Performance:** 83.13% test accuracy, 84.44% balanced accuracy

### 5. Heart Disease Risk Predictor
- **Architecture:** Gradient Boosting ensemble
- **Dataset:** CDC BRFSS 2020 — 320,000 survey records
- **Output:** Heart disease risk percentage + top risk factors
- **Performance:** AUC 0.84

### 6. Heart Failure Survival Predictor
- **Architecture:** Random Forest
- **Dataset:** Heart Failure Clinical Records — 299 patients, 12 biomarkers
- **Output:** Survival probability + key contributing factors
- **Performance:** AUC 0.9063

## Understanding AI Screening Results

### What Does "Confidence" Mean?
Confidence represents the model's certainty in its prediction, expressed as a percentage. Higher confidence generally correlates with clearer, more definitive features in the input data. However, high confidence does NOT guarantee correctness, and low confidence does not necessarily mean the prediction is wrong. AI confidence is different from clinical certainty — always correlate with clinical findings.

### What is AUC?
AUC (Area Under the ROC Curve) measures a model's ability to distinguish between positive and negative cases. AUC = 1.0 is perfect discrimination, AUC = 0.5 is random chance. In medical context: AUC >0.9 is excellent, 0.8-0.9 is good, 0.7-0.8 is fair. Our models range from 0.77 to 0.91 AUC, indicating good to excellent discrimination ability.

### False Positives and False Negatives
- **False Positive:** The model flags a condition that is not actually present. This leads to unnecessary follow-up but is generally safer than missing disease.
- **False Negative:** The model misses a condition that is actually present. This is more dangerous as it may lead to delayed diagnosis.
- Medical AI models are typically tuned to be sensitive (fewer false negatives) at the cost of specificity (more false positives). This is appropriate for screening tools.

### When to Trust vs Question Results
Trust the results more when: confidence is high (>80%), clinical symptoms are concordant, the input data quality is good (clear images, accurate lab values).
Question the results when: confidence is low or borderline, clinical presentation contradicts the prediction, input data quality is poor (blurry images, extreme values), or the patient has conditions that may confuse the model.

## General Health Guidelines

### When to Seek Emergency Care
- Chest pain or pressure lasting more than a few minutes
- Sudden severe shortness of breath
- Sudden weakness or numbness, especially on one side
- Sudden severe headache with no known cause
- Sudden vision changes
- Persistent vomiting or severe abdominal pain
- Signs of anaphylaxis (difficulty breathing, swelling, rash)

### Preventive Health Screening Recommendations
- Blood pressure: Every 1-2 years (annually if elevated)
- Cholesterol: Every 4-6 years (more frequently if risk factors)
- Blood glucose/diabetes: Every 3 years starting at age 35
- Colorectal cancer: Starting at age 45
- Breast cancer (mammogram): Every 2 years starting at age 40-50
- Cervical cancer (Pap smear): Every 3 years starting at age 21
- Lung cancer CT: Annually for heavy smokers aged 50-80
- Skin check: Annual full-body exam by dermatologist
- Eye exam: Every 1-2 years
- Dental check: Every 6-12 months

## Important Disclaimer
MediCare AI is designed as a screening and educational tool to assist healthcare professionals and patients. All AI predictions are probabilistic and should be validated by qualified medical practitioners. The platform is not FDA-approved and should not be used as the sole basis for clinical decisions. Always consult with a healthcare provider for medical advice, diagnosis, and treatment. In case of emergency, call your local emergency number immediately.
