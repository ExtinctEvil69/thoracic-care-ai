# Lung Disease Screening — COVID-19 Radiography

## About the Model
MediCare AI's Lung Disease Classifier uses an EfficientNetB3 deep learning model trained on the COVID-19 Radiography Dataset containing 21,165 chest X-ray images. The model classifies X-rays into 4 categories: COVID-19, Lung Opacity, Normal, and Viral Pneumonia. It achieves 94.71% test accuracy with a minimal 3% train-val gap indicating no overfitting. The model uses ImageNet pretrained weights with 2-phase fine-tuning.

## COVID-19
COVID-19 (Coronavirus Disease 2019) is caused by SARS-CoV-2. Chest X-ray findings in COVID-19 typically include bilateral peripheral ground-glass opacities, often in the lower lobes initially, progressing to consolidation in severe cases. The pattern tends to be peripheral and posterior, distinguishing it from many other pneumonias. Chest X-ray has moderate sensitivity (around 60-70%) for COVID-19 detection compared to CT (80-90%), but is more practical and widely available. Clinical presentation includes fever, dry cough, fatigue, loss of taste/smell, shortness of breath, and in severe cases, acute respiratory distress syndrome (ARDS). Diagnosis is confirmed with RT-PCR testing. Treatment includes supportive care, antiviral medications (remdesivir, nirmatrelvir/ritonavir), corticosteroids (dexamethasone for severe cases), and supplemental oxygen. Prevention includes vaccination and infection control measures.

## Viral Pneumonia
Viral pneumonia is a lung infection caused by viruses such as influenza, RSV (respiratory syncytial virus), adenovirus, parainfluenza, and others. On chest X-ray, viral pneumonia typically shows bilateral diffuse interstitial infiltrates (reticular or reticulonodular pattern), which differs from the typical lobar consolidation seen in bacterial pneumonia. Ground-glass opacities and peribronchial thickening are common. Viral pneumonia may also present with bronchiolitis pattern. Symptoms include fever, cough (often dry initially), myalgias, headache, and progressive dyspnea. Treatment is largely supportive — rest, fluids, antipyretics. Antivirals (oseltamivir for influenza) may be used in specific cases. Secondary bacterial infection is a common complication requiring antibiotics.

## Lung Opacity
Lung opacity is a general radiological term for any area that preferentially attenuates the X-ray beam, appearing white or hazy on the radiograph. Opacities can represent many pathological processes including infection, inflammation, fluid, fibrosis, atelectasis, or tumor. The specific pattern (focal, multifocal, diffuse, interstitial, alveolar) and clinical context help narrow the differential diagnosis. Common causes include pneumonia (consolidation), pulmonary edema (bilateral hazy opacities), pulmonary hemorrhage, organizing pneumonia, and drug reactions. When the model classifies an image as "Lung Opacity," it indicates an abnormal density is detected but the specific pathology requires clinical correlation and potentially additional imaging (CT scan) for definitive diagnosis.

## Normal
A normal chest X-ray shows clear lung fields without focal opacities, consolidation, or other abnormalities. The heart size is within normal limits (cardiothoracic ratio <0.5), mediastinal contours are normal, costophrenic angles are sharp (no pleural effusion), and the diaphragm appears normal. Normal findings are reassuring but do not completely exclude pathology — some conditions may be radiographically occult or very early stage. If clinical symptoms persist despite a normal X-ray, further evaluation with CT scan or other modalities may be warranted. Regular screening with chest X-ray is not routinely recommended for asymptomatic individuals except in specific high-risk populations (e.g., occupational exposure screening).

## When to Seek Medical Attention
- If COVID-19 is detected, isolate and contact healthcare provider for testing
- Viral Pneumonia findings warrant clinical evaluation, especially with respiratory symptoms
- Lung Opacity requires follow-up imaging and clinical correlation
- Even "Normal" results should not replace clinical judgment if symptoms are present
