# Pneumonia Detection Guide

## About the Model
MediCare AI's Pneumonia Detector uses a ResNet50 deep learning model trained on a dataset of 5,800+ chest X-ray images for binary classification (Normal vs Pneumonia). The model achieves 93.59% test accuracy using 2-phase transfer learning with ImageNet pretrained weights and balanced dataset training.

## What is Pneumonia?
Pneumonia is an infection that inflames the air sacs (alveoli) in one or both lungs. The air sacs may fill with fluid or pus, causing cough with phlegm, fever, chills, and difficulty breathing. Pneumonia can range from mild to life-threatening and is most serious for infants, older adults, and people with weakened immune systems.

## Types of Pneumonia
- **Community-Acquired Pneumonia (CAP):** Acquired outside healthcare settings. Most common type. Causative agents include Streptococcus pneumoniae (most common bacterial), Mycoplasma pneumoniae (atypical), influenza virus, and respiratory syncytial virus.
- **Hospital-Acquired Pneumonia (HAP):** Develops 48+ hours after hospital admission. Often more serious due to resistant organisms like MRSA and Pseudomonas.
- **Ventilator-Associated Pneumonia (VAP):** Develops 48+ hours after endotracheal intubation and mechanical ventilation.
- **Aspiration Pneumonia:** Results from inhalation of food, gastric acid, or secretions into the lungs. Common in patients with impaired consciousness, dysphagia, or GERD.
- **Walking Pneumonia:** Mild form (atypical pneumonia) often caused by Mycoplasma. Patients can remain ambulatory.

## Symptoms
- Productive cough (green, yellow, or bloody sputum)
- Fever, sweating, and shaking chills
- Shortness of breath, especially with exertion
- Pleuritic chest pain (sharp, worse with breathing)
- Fatigue and weakness
- Nausea, vomiting, or diarrhea (more common in atypical)
- Confusion (especially in older adults)

## Diagnosis
- **Chest X-ray:** Primary imaging modality — shows consolidation, infiltrates, air bronchograms
- **Blood tests:** CBC (elevated WBC), blood cultures, procalcitonin
- **Sputum culture:** Identifies causative organism
- **CT scan:** Used when X-ray is inconclusive or complications suspected
- **Pulse oximetry:** Assesses oxygen saturation
- **CURB-65 score:** Severity assessment (Confusion, Uremia, Respiratory rate, Blood pressure, Age ≥65)

## Treatment
- **Bacterial:** Antibiotics (amoxicillin for mild CAP, macrolides for atypical, fluoroquinolones or beta-lactam + macrolide for moderate-severe)
- **Viral:** Supportive care, antivirals if indicated (oseltamivir for influenza)
- **Supportive:** Rest, fluids, oxygen supplementation, analgesics
- **Severe cases:** ICU admission, IV antibiotics, mechanical ventilation
- **Follow-up X-ray:** Recommended at 6 weeks to confirm resolution

## Prevention
- Pneumococcal vaccine (PCV13, PPSV23) for at-risk groups
- Annual influenza vaccine
- COVID-19 vaccination
- Good hand hygiene and respiratory etiquette
- Smoking cessation (smoking increases risk 4-fold)
- Aspiration precautions for at-risk patients

## Risk Factors
- Age (very young or elderly >65)
- Chronic lung disease (COPD, asthma, bronchiectasis)
- Immunosuppression (HIV, chemotherapy, organ transplant)
- Smoking and alcohol use
- Recent viral respiratory infection
- Hospitalization and mechanical ventilation
- Dysphagia and aspiration risk

## Understanding Model Results
The model outputs a probability of pneumonia (0-100%). Confidence above 50% suggests pneumonia. Higher confidence correlates with more obvious radiographic findings. However, early or atypical pneumonia may be missed, and the model cannot distinguish between types of pneumonia. Clinical correlation with symptoms, lab results, and patient history is essential. A "Normal" result does not exclude pneumonia if clinical suspicion is high.
