# Heart Failure Survival Prediction Guide

## About the Model
MediCare AI's Heart Failure Predictor uses a Random Forest model trained on the Heart Failure Clinical Records dataset containing 299 patient records with 12 clinical biomarkers. The model achieves an AUC of 0.9063 for predicting mortality during the follow-up period. It provides a survival probability score with explainable key contributing factors.

## What is Heart Failure?
Heart failure is a chronic condition where the heart cannot pump blood efficiently enough to meet the body's needs. It does not mean the heart has stopped working, but rather that it is weakened or stiff. Heart failure affects approximately 6.2 million adults in the US and is a leading cause of hospitalization in adults over 65. It can be classified as:
- **HFrEF (Heart Failure with Reduced Ejection Fraction):** EF ≤40%, the heart muscle is weakened
- **HFpEF (Heart Failure with Preserved Ejection Fraction):** EF ≥50%, the heart muscle is stiff
- **HFmrEF (Heart Failure with Mid-Range EF):** EF 41-49%

## The 12 Clinical Biomarkers

### Age
Age is a significant predictor of heart failure outcomes. Mortality risk increases with age due to declining cardiac reserve, increased comorbidities, and reduced physiological resilience. Patients over 70 have approximately 2x higher mortality compared to younger patients. However, age alone should not determine treatment intensity — functional status and overall health are equally important.

### Anaemia
Anaemia (low hemoglobin/red blood cell count) is present in 30-50% of heart failure patients. It worsens heart failure by reducing oxygen delivery, triggering compensatory mechanisms (increased heart rate, fluid retention), and exacerbating myocardial ischemia. Causes in HF patients include chronic disease, iron deficiency, renal impairment, hemodilution, and medication effects. Correction of iron deficiency (IV iron) improves symptoms, exercise capacity, and quality of life in HFrEF patients, even without frank anaemia.

### Creatinine Phosphokinase (CPK)
CPK is an enzyme found in the heart, brain, and skeletal muscle. Elevated CPK in heart failure may indicate myocardial injury, skeletal muscle wasting (cardiac cachexia), or medication side effects (statins). Very high CPK levels suggest acute myocardial infarction or rhabdomyolysis. Normal range: 10-120 mcg/L. In heart failure prognostication, persistently elevated CPK may indicate ongoing myocardial damage. Serial measurements help assess disease trajectory.

### Diabetes
Diabetes is present in approximately 40% of heart failure patients and significantly worsens prognosis. It promotes microvascular disease, myocardial fibrosis, and diabetic cardiomyopathy. In HF patients with diabetes, mortality increases by 30-60%. SGLT2 inhibitors (dapagliflozin, empagliflozin) have revolutionized treatment as they improve HF outcomes regardless of diabetes status, reducing HF hospitalization by 25-30% and cardiovascular death.

### Ejection Fraction (EF)
Ejection fraction is the percentage of blood pumped out of the left ventricle with each heartbeat. Normal EF: 55-70%. EF is the single most important prognostic marker in heart failure. Very low EF (<20%) carries high mortality risk. However, patients with HFpEF (normal EF) can have equally poor outcomes. Treatment implications: EF ≤35% — consider ICD (implantable cardioverter-defibrillator). EF ≤35% with LBBB — consider CRT (cardiac resynchronization therapy). All HFrEF patients should receive guideline-directed medical therapy (GDMT): ACE inhibitor/ARNI, beta-blocker, mineralocorticoid receptor antagonist, and SGLT2 inhibitor.

### High Blood Pressure (Hypertension)
Hypertension is a major cause and consequence of heart failure. Chronic pressure overload causes left ventricular hypertrophy, eventually leading to diastolic and then systolic dysfunction. In established HF, blood pressure tends to decrease due to reduced cardiac output. Paradoxically, higher blood pressure in HF may indicate better cardiac function and is associated with better prognosis than hypotension. Target BP in HF: systolic 110-130 mmHg. Medications: ACE inhibitors/ARBs/ARNI, beta-blockers, and diuretics serve dual roles of BP control and HF treatment.

### Platelets
Platelet count reflects bone marrow function and can be affected by medications, liver disease, and systemic illness. In heart failure, low platelet count (thrombocytopenia) may indicate liver congestion, hypersplenism, medication effects (heparin), or advanced disease. Normal range: 150,000-400,000 per microliter. Extremely low or high values may indicate complications requiring separate management. Platelet function abnormalities in HF may contribute to the increased thromboembolic risk seen in these patients.

### Serum Creatinine
Serum creatinine reflects kidney function and is one of the strongest predictors of outcomes in heart failure. Normal range: 0.7-1.2 mg/dL for men, 0.5-1.0 mg/dL for women. Elevated creatinine indicates renal impairment (cardiorenal syndrome), which is present in approximately 50% of HF patients. Worsening renal function during HF treatment is common and must be balanced against the need for adequate decongestion. Factors increasing creatinine in HF: reduced cardiac output, venous congestion, neurohormonal activation, and medications (ACE inhibitors, diuretics). Estimated GFR provides a more accurate assessment of renal function than creatinine alone.

### Serum Sodium
Serum sodium level is a critical prognostic marker in heart failure. Normal range: 135-145 mEq/L. Hyponatremia (sodium <135) occurs in 20-25% of hospitalized HF patients and is associated with significantly increased mortality. It reflects neurohormonal activation (elevated ADH/vasopressin) and disease severity. Causes in HF: dilutional hyponatremia from water retention, diuretic-induced sodium loss, and neurohormonal activation. Management includes fluid restriction, adjustment of diuretics, and in severe cases, vasopressin receptor antagonists (tolvaptan). Sodium <130 mEq/L carries particularly poor prognosis.

### Sex
Heart failure affects both sexes but with important differences. Men develop HF earlier and more commonly have HFrEF (ischemic etiology). Women more commonly develop HFpEF and tend to present later with more hypertensive etiology. Women generally have better survival than men at each stage of HF, possibly due to hormonal factors and differences in cardiac remodeling. However, women are underrepresented in HF clinical trials, and treatment responses may differ.

### Smoking
Smoking damages the cardiovascular system through multiple mechanisms: endothelial dysfunction, accelerated atherosclerosis, increased sympathetic activity, oxidative stress, and carbon monoxide-mediated reduction in oxygen delivery. In heart failure, continued smoking worsens prognosis significantly. Smoking cessation at any stage improves outcomes. For HF patients, cessation resources should include pharmacotherapy (nicotine replacement, bupropion, varenicline) and behavioral counseling.

### Time (Follow-up Period)
The follow-up period (in days) from diagnosis to the last known status. Longer follow-up generally indicates better survival. The initial 90 days after HF diagnosis carry the highest mortality risk. Patients surviving beyond 1 year have increasingly better prognosis. This variable is important in the model as it provides temporal context for outcome prediction. Regular follow-up visits (every 1-2 weeks after discharge, then monthly) are critical for medication titration, volume assessment, and early detection of decompensation.

## Understanding Survival Probability
- **>75% (Low Risk):** Favorable indicators. Continue current treatment plan.
- **50-75% (Moderate Risk):** Some concerning indicators. Discuss treatment optimization.
- **30-50% (High Risk):** Multiple concerning factors. Urgent specialist consultation.
- **<30% (Critical Risk):** Critical indicators. Immediate medical attention needed.

## Heart Failure Management
1. **Medications (Guideline-Directed Medical Therapy):** ACE inhibitor/ARB/ARNI + Beta-blocker + MRA + SGLT2 inhibitor (the "4 pillars")
2. **Diuretics:** For volume management (furosemide, bumetanide, torsemide)
3. **Lifestyle:** Sodium restriction (<2g/day), fluid restriction if hyponatremic, daily weights, cardiac rehabilitation
4. **Devices:** ICD for EF ≤35%, CRT for EF ≤35% + LBBB + QRS ≥150ms
5. **Advanced therapies:** Mechanical circulatory support (LVAD), heart transplantation
6. **Monitoring:** Daily weights, symptom diary, remote monitoring, regular BNP/NT-proBNP levels
