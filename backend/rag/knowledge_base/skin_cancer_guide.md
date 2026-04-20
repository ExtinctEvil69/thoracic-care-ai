# Skin Cancer Classification — HAM10000

## About the Model
MediCare AI's Skin Lesion Classifier uses an EfficientNetB4 deep learning model trained on the HAM10000 dataset containing 10,015 real RGB dermoscopy images of 7 types of skin lesions. The model achieves 83.13% test accuracy (balanced accuracy 84.44%, macro F1 81.94%) using 2-phase transfer learning with heavy augmentation. It classifies lesions into 7 categories.

## The 7 Skin Lesion Types

### Melanoma (mel) — HIGH RISK
Melanoma is the most dangerous form of skin cancer, arising from melanocytes (pigment-producing cells). It accounts for only 1% of skin cancers but causes the majority of skin cancer deaths. Risk factors include UV exposure, fair skin, many moles (>50), family history, and history of severe sunburns. The ABCDE criteria for clinical assessment: Asymmetry, Border irregularity, Color variation, Diameter >6mm, Evolving. In dermoscopy, melanoma may show atypical pigment network, blue-white structures, irregular dots/globules, regression structures, and multiple colors. Treatment: surgical excision with adequate margins. Advanced melanoma may require immunotherapy (pembrolizumab, nivolumab), targeted therapy (BRAF/MEK inhibitors), or radiation. 5-year survival rate for localized melanoma is >99%, but drops to 32% for distant metastases. Early detection is critical.

### Basal Cell Carcinoma (bcc) — HIGH RISK
Basal cell carcinoma is the most common form of skin cancer worldwide. It arises from the basal cells of the epidermis, typically in sun-exposed areas (face, scalp, ears, neck). It grows slowly and rarely metastasizes but can be locally destructive, invading surrounding tissue. In dermoscopy, BCC shows arborizing (tree-like) vessels, blue-gray ovoid nests, leaf-like structures, spoke wheel areas, and ulceration. Risk factors include chronic UV exposure, fair skin, history of radiation, and immunosuppression. Treatment includes surgical excision, Mohs micrographic surgery (for facial lesions), cryotherapy, topical agents (imiquimod, 5-FU), or photodynamic therapy. Prognosis is excellent with treatment.

### Actinic Keratoses (akiec) — HIGH RISK (Pre-cancerous)
Actinic keratoses are rough, scaly patches on the skin caused by years of sun exposure. They are considered pre-cancerous because 5-10% may progress to squamous cell carcinoma if untreated. Commonly found on face, scalp, ears, hands, and forearms. In dermoscopy, they show "strawberry" pattern with pseudo-network, white-yellow scales, rosettes, and targetoid hair follicles. Risk factors: cumulative UV exposure, fair skin, older age, immunosuppression. Treatment includes cryotherapy (liquid nitrogen), topical agents (5-fluorouracil, imiquimod, diclofenac), photodynamic therapy, chemical peels, or excision/curettage. Regular dermatologic follow-up is recommended.

### Benign Keratosis (bkl) — LOW RISK
Benign keratoses include seborrheic keratoses, solar lentigines, and lichen planus-like keratoses. Seborrheic keratoses are the most common benign skin tumors, appearing as waxy, "stuck-on" brown to black growths. They are extremely common in older adults and have no malignant potential. In dermoscopy, they show comedo-like openings, milia-like cysts, fissures and ridges, moth-eaten borders, and brain-like appearance. Solar lentigines (age spots/sun spots) are flat brown spots from sun exposure. These are benign but should be differentiated from lentigo maligna (melanoma). Treatment is usually cosmetic — cryotherapy, laser, curettage — and not medically necessary.

### Dermatofibroma (df) — LOW RISK
Dermatofibroma is a common benign skin nodule composed of fibrous tissue. It typically presents as a firm, round, brownish-red nodule, often on the legs. The "dimple sign" — central depression when squeezed laterally — is characteristic. In dermoscopy, dermatofibroma shows a central white scar-like patch with a peripheral delicate pigment network. Cause is uncertain but may be related to insect bites or minor trauma. Dermatofibromas are harmless and do not require treatment unless symptomatic, cosmetically concerning, or diagnostic uncertainty exists. Surgical excision is curative but leaves a scar.

### Melanocytic Nevi (nv) — LOW RISK
Melanocytic nevi (moles) are benign proliferations of melanocytes. They are the most common skin lesions, with the average person having 10-40 moles. Types include junctional nevi (flat, brown), compound nevi (raised, brown), and intradermal nevi (flesh-colored, dome-shaped). In dermoscopy, typical nevi show regular pigment network, symmetric globular pattern, or homogeneous pattern with uniform color. Atypical/dysplastic nevi have irregular features and may warrant monitoring or biopsy. Risk factors for malignant transformation include large congenital nevi, >50 total nevi, atypical mole syndrome, and family history of melanoma. The "ugly duckling sign" (a mole that looks different from the patient's other moles) should prompt evaluation.

### Vascular Lesions (vasc) — LOW RISK
Vascular lesions include cherry angiomas, angiokeratomas, and pyogenic granulomas. Cherry angiomas are bright red, dome-shaped papules extremely common in adults (>75% of adults over 75). In dermoscopy, they show red-blue lacunae with white septa. Angiokeratomas present as dark-red to black papules with a warty surface, showing red-blue lacunae with white veil in dermoscopy. Pyogenic granulomas are rapidly growing red vascular nodules, often after minor trauma. While vascular lesions are generally benign, some (like pyogenic granulomas) may bleed significantly and require treatment. Angiosarcoma (malignant) must be considered in rapidly growing, irregular vascular lesions, especially in elderly or immunosuppressed patients.

## Risk Classification
- **High Risk (mel, bcc, akiec):** Potentially dangerous — prompt dermatologist evaluation recommended. May require biopsy and treatment.
- **Low Risk (bkl, df, nv, vasc):** Benign — regular monitoring and annual skin checks recommended. Biopsy if any changes noted.

## Understanding Model Results
The model provides 7 class probabilities. The predicted class is the one with the highest probability. Confidence below 50% indicates uncertainty — consider clinical correlation. The model works best on dermoscopy images; regular photos may reduce accuracy. Always correlate with clinical appearance, patient history, and dermoscopic features. When in doubt, biopsy is the gold standard for definitive diagnosis.

## Skin Self-Examination Tips
- Examine entire body monthly, including scalp, soles of feet, between toes, and nails
- Use the ABCDE criteria for any concerning moles
- Watch for the "ugly duckling sign"
- Note any new, changing, or symptomatic lesions
- See a dermatologist annually for full-body skin exam
- Photograph concerning lesions to track changes over time
