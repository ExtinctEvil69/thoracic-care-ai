# Heart Disease Risk Prediction Guide

## About the Model
MediCare AI's Heart Disease Risk Predictor uses a Gradient Boosting ensemble model trained on the CDC BRFSS 2020 dataset containing 320,000 survey records. The model achieves an AUC of 0.84 with only 2.3% train-test gap. It takes 17 lifestyle and clinical features as input and produces a heart disease risk percentage with identified risk factors.

## Cardiovascular Disease Overview
Cardiovascular disease (CVD) is the leading cause of death globally, accounting for approximately 17.9 million deaths per year (31% of all global deaths). Heart disease includes coronary artery disease, heart rhythm problems (arrhythmias), heart valve disease, and heart failure. Many forms of heart disease can be prevented or managed with healthy lifestyle choices.

## Risk Factors Explained

### BMI (Body Mass Index)
BMI is a measure of body fat based on height and weight. Categories: Underweight (<18.5), Normal (18.5-24.9), Overweight (25-29.9), Obese Class I (30-34.9), Obese Class II (35-39.9), Obese Class III (≥40). Obesity significantly increases heart disease risk by promoting hypertension, dyslipidemia, type 2 diabetes, and systemic inflammation. Each 5 kg/m² increase in BMI above 25 raises CVD risk by approximately 30%. Weight management through diet and exercise is a cornerstone of cardiovascular prevention.

### Smoking
Smoking is one of the strongest modifiable risk factors for heart disease. Cigarette smoking damages blood vessel walls, promotes atherosclerosis, increases blood pressure and heart rate, reduces HDL cholesterol, promotes blood clot formation, and reduces oxygen-carrying capacity. Smokers have 2-4x the risk of heart disease compared to non-smokers. Secondhand smoke exposure also increases risk by 25-30%. Benefits of quitting begin immediately — within 1 year, excess CVD risk drops by 50%. By 15 years, risk approaches that of a never-smoker.

### Physical Activity
Regular physical activity reduces heart disease risk by improving blood pressure, cholesterol levels, blood sugar control, body weight, and mental health. The AHA recommends at least 150 minutes/week of moderate-intensity aerobic activity or 75 minutes/week of vigorous activity. Physical inactivity increases heart disease risk by 30-50%. Even modest increases in activity provide benefit — replacing 30 minutes of sitting with light activity reduces CVD risk. Exercise also reduces stress, anxiety, and depression, which are independent CVD risk factors.

### Sleep
Sleep quality and duration affect cardiovascular health. Both short sleep (<6 hours) and long sleep (>9 hours) are associated with increased heart disease risk. Sleep deprivation increases cortisol, blood pressure, inflammation, and insulin resistance. Sleep apnea (untreated) doubles CVD risk due to intermittent hypoxia, sympathetic activation, and oxidative stress. Recommended sleep duration for adults: 7-9 hours per night. Good sleep hygiene includes consistent schedule, cool dark room, limiting screen time, and avoiding caffeine/alcohol before bed.

### Diabetes
Diabetes significantly increases heart disease risk — 2-4x for type 2 diabetes. High blood sugar damages blood vessels and nerves that control the heart. Diabetic patients often have concurrent risk factors (hypertension, dyslipidemia, obesity). HbA1c control reduces microvascular complications; each 1% reduction in HbA1c reduces CVD risk by ~25%. Type 2 diabetes prevention/management includes weight loss, physical activity, metformin, and newer agents (SGLT2 inhibitors, GLP-1 agonists) that have shown cardiovascular benefits. Regular monitoring of blood glucose, blood pressure, and lipids is essential.

### Stroke History
Previous stroke indicates established cerebrovascular disease and significantly elevated risk for subsequent cardiac events. Stroke and heart disease share common risk factors (hypertension, diabetes, smoking, dyslipidemia). Patients with prior stroke should receive aggressive risk factor management, antiplatelet therapy (aspirin, clopidogrel), statins, and blood pressure control. Atrial fibrillation screening is important as it is a major cause of embolic stroke and requires anticoagulation.

### Kidney Disease
Chronic kidney disease (CKD) is both a risk factor for and consequence of cardiovascular disease. CKD accelerates atherosclerosis, promotes hypertension, and causes electrolyte imbalances. Even mild kidney impairment (GFR 60-89) increases CVD risk by 40%. Advanced CKD (GFR <30) increases CVD mortality 10-fold. Management includes blood pressure control (ACE inhibitors/ARBs preferred), diabetes management, lipid management, and avoiding nephrotoxic drugs. Dialysis patients have the highest cardiovascular mortality rate of any patient group.

### General Health
Self-reported general health correlates with objective health measures and outcomes. Patients rating their health as "Poor" or "Fair" have significantly higher mortality and hospitalization rates. This reflects the cumulative burden of chronic conditions, functional limitations, and psychosocial factors. While subjective, general health perception is a validated predictor in epidemiological studies.

### Mental Health
Mental health directly impacts cardiovascular risk. Depression increases heart disease risk by 60-80% and worsens prognosis after cardiac events. Chronic stress activates the sympathetic nervous system and HPA axis, increasing cortisol, blood pressure, inflammation, and platelet activation. Anxiety disorders are associated with 26% increased risk of coronary artery disease. Mental health treatment (therapy, medication) can improve cardiovascular outcomes. Integrated care addressing both physical and mental health is increasingly recognized as essential.

## Interpreting Results
- **Low Risk (<30%):** Favorable risk profile. Continue healthy lifestyle. Routine check-ups.
- **Moderate Risk (30-60%):** Some concerning factors. Consider lifestyle modifications and discuss with doctor.
- **High Risk (>60%):** Multiple risk factors present. Prompt medical consultation recommended for evaluation and management planning.

## Prevention Strategies
1. Quit smoking (single most impactful modifiable risk factor)
2. Regular physical activity (150+ min/week moderate intensity)
3. Healthy diet (Mediterranean or DASH diet)
4. Maintain healthy BMI (18.5-24.9)
5. Control blood pressure (<130/80 mmHg)
6. Manage cholesterol (LDL <100 mg/dL for high risk)
7. Manage diabetes (HbA1c <7%)
8. Adequate sleep (7-9 hours)
9. Stress management and mental health care
10. Limit alcohol (≤1 drink/day women, ≤2 men)
