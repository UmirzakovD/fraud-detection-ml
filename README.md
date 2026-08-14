# IEEE-CIS Fraud Detection

End-to-end fraud detection pipeline: EDA → feature engineering → 4 model (Logistic
Regression, XGBoost, LightGBM, CatBoost) → Optuna hyperparameter tuning → threshold
optimization → production considerations (inference latency). Time-based split bilan
leakage'siz, to'liq ishga tushirilgan va natijalari hujjatlashtirilgan.

**Best model: LightGBM — Test ROC-AUC 0.8991 (0.9047 to'liq 590k datasetda) · PR-AUC 0.5308**

| | |
|---|---|
| ![Target distribution](images/target_distribution.png) | ![Precision-Recall curve](images/precision_recall_curve.png) |
| ![LightGBM feature importance](images/feature_importance_lgbm.png) | ![Correlation matrix](images/correlation.png) |

To'liq bajarilgan notebooklar (grafik/jadval/xulosalari bilan) — [`notebooks/`](notebooks/):
[01 EDA](notebooks/01_eda.ipynb) · [02 Preprocessing](notebooks/02_preprocessing.ipynb) ·
[03 Models](notebooks/03_models.ipynb) · [04 Tuning](notebooks/04_tuning.ipynb)

---

## Project Description

Kredit karta tranzaksiyalarini **fraud** (firibgarlik) yoki **legitimate** deb
tasniflaydigan machine learning loyihasi, Kaggle'ning IEEE-CIS Fraud Detection
raqobatiga asoslangan. Loyiha EDA'dan tortib, feature engineering, bir nechta
gradient boosting modelini o'qitish va hyperparameter tuning'gacha to'liq
pipeline'ni qamrab oladi.

## Dataset

- Manba: Kaggle `ieee-fraud-detection` (`train_transaction.csv` + `train_identity.csv`)
- ~590,540 tranzaksiya x 434 ustun (join'dan keyin)
- Target: `isFraud` (0 = legitimate, 1 = fraud), **~3.5% fraud** — kuchli imbalanced
- Vaqt tejash uchun 200,000 qatorlik tasodifiy namuna bilan ishlandi
  (`USE_FULL_DATA = False` konstantasi orqali istalgan vaqtda to'liq datasetga o'tish mumkin)

## Problem Statement

Bank/to'lov tizimi uchun har bir tranzaksiyani real vaqtda "fraud xavfi bor" yoki
"yo'q" deb baholaydigan model qurish. Asosiy qiyinchilik — kuchli class imbalance
(3.5% fraud) va noto'g'ri bashorat narxining assimetrik ekanligi (o'tkazib
yuborilgan fraud — to'g'ridan-to'g'ri moliyaviy zarar; noto'g'ri bloklangan
legitimate tranzaksiya — mijoz noqulayligi).

## EDA Summary

- 200,000 qatorlik namunada 7,099 ta fraud (**3.55%**) — `train_identity`da esa
  jami 590,540 tranzaksiyaning atigi 24.4% i uchun yozuv bor → **LEFT JOIN**
  `train_transaction` asosida qilindi (identity yo'qligi ham ma'noli signal:
  `DeviceType` yo'q tranzaksiyalarda fraud darajasi 2.09%, "mobile"da esa 10.58%).
- 432 feature ustunidan 110 tasi A guruhda (<5% missing), 108 tasi B guruhda
  (5-50%), **214 tasi (49.5%) C guruhda** (>50% missing) — guruh bo'yicha
  differensial strategiya qo'llanildi.
- `TransactionAmt` o'ng tomonga kuchli cho'zilgan: mean=135.19 median'dan
  (68.95) 1.96x yuqori, 99-percentile=1104 lekin max=31,937 — log-transform
  taqsimotni muvozanatliroq qiladi.
- `ProductCD` bo'yicha fraud darajasi 2.03% (`W`) dan 12.08% (`C`) gacha
  o'zgaradi (~6x farq); `card1` kesimida ham fraud darajasi keskin farqlanadi —
  bu ustunlar kuchli signal beradi (drop qilinmadi).
- Xom ustunlarning target bilan chiziqli korrelyatsiyasi kuchsiz (eng kuchlisi
  `V44` +0.259) → fraud signali non-linear o'zaro ta'sirlarda yashiringan,
  boosting modellarni asoslaydi.

To'liq tahlil: [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)

## Preprocessing

- **Time-based split** (`TransactionDT` bo'yicha): train (birinchi 70%) / validation
  (keyingi 15%) / test (oxirgi 15%). Random split ISHLATILMADI, chunki fraud
  naqshlari vaqt bo'yicha drift qiladi — random split real production sharoitini
  haqiqiydan yaxshiroq ko'rsatib, natijani noto'g'ri optimistik qilar edi.
- **Feature selection**: 439 ustundan **179 tasi drop qilindi** (id_like: 1,
  constant: 1, almost_constant: 23, high_missing: 3, **duplicate: 151** — eng
  katta toifa, drop'ning 84% i), **260 ustun qoldi**. `card1`, `addr1`,
  `DeviceInfo` esa EDA natijasiga asosan ataylab SAQLAB QOLINDI.
- **Categorical encoding**: label + frequency encoding, FAQAT train qismida fit
  qilinib, val/test'ga qo'llanildi (leakage oldini olish uchun).

To'liq kod: [`notebooks/02_preprocessing.ipynb`](notebooks/02_preprocessing.ipynb),
[`src/preprocessing.py`](src/preprocessing.py)

## Feature Engineering

- `TransactionAmt_log` — log1p transform
- `hour`, `dayofweek` — `TransactionDT`dan olingan davriy signal
- `card1_freq` — `card1` uchun frequency encoding
- `nan_count` — qator bo'yicha missing ustunlar soni (identity-missing fraud signali)

## Models

| Model | Kutubxona | Muhim parametrlar |
|---|---|---|
| Logistic Regression | scikit-learn | `class_weight='balanced'`, standardized features |
| XGBoost | xgboost | `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, GPU→CPU auto-fallback |
| LightGBM | lightgbm | `num_leaves`, `max_depth`, `min_child_samples`, GPU→CPU auto-fallback |
| CatBoost | catboost | native categorical features, `depth`, `l2_leaf_reg`, GPU→CPU auto-fallback |

Barcha boosting modellar `early_stopping_rounds=100` bilan o'qitildi (fixed
`n_estimators` emas). GPU mavjud bo'lmagan muhitda (bu loyiha Apple Silicon
noutbukda ishlab chiqilgan, CUDA GPU yo'q) kod avtomatik CPU rejimiga tushadi.

To'liq kod va natijalar: [`notebooks/03_models.ipynb`](notebooks/03_models.ipynb)

## Hyperparameter Tuning

Vaqt byudjeti tufayli Optuna orqali faqat **LightGBM** tuning qilindi
(`n_trials=10`, `timeout=600`s, TPE sampler, 10 trial ~169s da tugadi).
GridSearchCV/RandomizedSearchCV ISHLATILMADI (juda sekin). LightGBM uchun
topilgan parametr mantig'i (o'xshash `learning_rate`, ekvivalent chuqurlik
`2^max_depth ≈ num_leaves`, regularizatsiya nisbati) XGBoost va CatBoost uchun
qo'lda moslashtirildi.

| Model | Before tuning (val ROC-AUC) | After tuning (val ROC-AUC) | Delta | Yakuniy qaror |
|---|---|---|---|---|
| LightGBM (Optuna bilan tuning qilindi) | 0.9091 | 0.9115 | +0.0025 | tuned qabul qilindi |
| XGBoost (qo'lda moslashtirildi) | 0.9059 | 0.9127 | +0.0068 | tuned qabul qilindi |
| CatBoost (qo'lda moslashtirildi) | 0.8919 | 0.8891 | **−0.0028** | **default saqlab qolindi** |

**Observation:** LightGBM'da topilgan yo'nalish (past `learning_rate` ≈ 0.012,
kattaroq daraxt, kuchliroq subsample/colsample regularizatsiyasi) XGBoost'ga
ham yaxshi umumlashdi (Delta +0.0068). CatBoost'da esa aksincha — moslashtirilgan
parametrlar CatBoost'ning o'z default'idan yomonroq natija berdi (sabab:
CatBoost'ning yagona `l2_leaf_reg`si LightGBM'ning ikkita alohida `reg_alpha`/
`reg_lambda`sining o'rtachasi bilan almashtirildi — bu taxminiy moslashtirish
CatBoost'ning ordered-boosting heuristikasi bilan yaxshi mos kelmadi). **Shu
sababli CatBoost uchun moslashtirilgan emas, 03-notebookdagi default
parametrlar yakuniy deb qabul qilindi** — bu ongli qaror: bitta kutubxonada
topilgan optimal parametrlar boshqasiga har doim ham to'g'ridan-to'g'ri
ko'chmaydi.

To'liq kod: [`notebooks/04_tuning.ipynb`](notebooks/04_tuning.ipynb)

## Results

Final baholash **test set**da (model development davomida hech qachon ko'rilmagan,
faqat shu yakuniy baholashda bir marta ishlatilgan) — 200k qatorlik namunada,
time-based split (train 140k / val 30k / test 30k):

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.8253 | 0.1703 | 0.1271 | 0.6928 | 0.2148 |
| XGBoost | 0.8964 | 0.5243 | 0.7965 | 0.3355 | 0.4721 |
| **LightGBM** | **0.8991** | **0.5308** | 0.8136 | 0.3382 | 0.4778 |
| CatBoost | 0.8862 | 0.5179 | 0.8009 | 0.3263 | 0.4637 |

**Eng yaxshi model: LightGBM** (test ROC-AUC 0.8991, PR-AUC 0.5308) —
XGBoost'dan (0.8964) +0.0027, **CatBoost'dan (0.8862, uchala boosting orasida
eng past) +0.0129** ROC-AUC bo'yicha yuqori. CatBoost'ning pastroq natijasi
02-notebookda kategorik ustunlar allaqachon label+frequency encoding bilan
songa aylantirilgani bilan izohlanadi — CatBoost'ning asosiy afzalligi (xom
string kategoriyalar ustidagi o'zining ichki target-statistics encoding'i)
shu bilan katta qismini yo'qotadi. Uchala boosting model Logistic Regression
baseline'dan (0.8253/0.1703) sezilarli ustun keldi — PR-AUC bo'yicha LightGBM
deyarli 3.1x yaxshi, bu fraud signalining featurelar orasidagi non-linear
o'zaro ta'sirda joylashganini tasdiqlaydi. Model tanlashda accuracy emas,
ROC-AUC/PR-AUC/Recall asos qilib olindi — chunki 3.5% fraud sharoitida "hamma
narsani legitimate" deb bashorat qiladigan trivial model ham ~96.5% accuracy
ko'rsatar edi, lekin Recall=0 bo'lardi.

**Overfitting (train vs validation ROC-AUC):**

| Model | Train ROC-AUC | Val ROC-AUC | Gap |
|---|---|---|---|
| Logistic Regression | 0.8727 | 0.8469 | 0.0258 |
| XGBoost | 0.9899 | 0.9059 | 0.0840 |
| LightGBM | 0.9937 | 0.9091 | 0.0847 |
| CatBoost | 0.9569 | 0.8919 | 0.0650 |

`early_stopping_rounds=100` gap'ni nazorat ostida ushlab turdi (masalan XGBoost
`best_iteration=720`, LightGBM `best_iteration=317` — belgilangan yuqori chegara
3000ga yetmasdan to'xtagan). Gap'ni yanada kamaytirish uchun 4 ta usul
(`03_models.ipynb`da batafsil): regularizatsiyani kuchaytirish, feature sonini
kamaytirish, ko'proq training data, agressivroq early stopping + time-based CV.

### Threshold optimizatsiyasi

Barcha yuqoridagi Precision/Recall raqamlari default `threshold=0.5`da
hisoblangan. Validation setda F1-optimal threshold qidirilganda **0.193**
chiqdi (0.5 emas) — bu shuni ko'rsatadiki, default threshold F1'ni
maksimallashtirmaydi:

| Metric | @0.50 | @0.193 | Delta |
|---|---|---|---|
| Precision | 0.8136 | 0.5580 | −0.2556 |
| Recall | 0.3382 | 0.4649 | **+0.1267** |
| F1 | 0.4778 | 0.5072 | +0.0294 |

Confusion matrix (test, 30,000 qator): @0.50 → TN=28,818 FP=85 FN=726 TP=371;
@0.193 → TN=28,499 FP=404 FN=587 TP=510. Ya'ni threshold'ni tushirish 139 ta
qo'shimcha fraud tranzaksiyani tutadi (TP 371→510, FN 726→587), buning evaziga
319 ta qo'shimcha legitimate tranzaksiya noto'g'ri belgilanadi (FP 85→404). Bank
uchun FN narxi odatda FP narxidan yuqori bo'lgani sababli, bu trade-off
foydali — threshold FAQAT validation setda tanlandi, test set faqat yakuniy
tekshiruv uchun ishlatildi (leakage yo'q). ![Precision-Recall curve](images/precision_recall_curve.png)

### To'liq datasetda (590,540 qator) qayta o'qitilgan LightGBM

Eng yaxshi model — LightGBM — to'liq datasetda ham qayta o'qitildi
(`USE_FULL_DATA=True`, train 413k / val 88k / test 88k):

| Versiya | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| LightGBM (200k namuna) | 0.8991 | 0.5308 | 0.8136 | 0.3382 | 0.4778 |
| **LightGBM (590k, to'liq dataset)** | **0.9047** | **0.5419** | 0.7916 | 0.3500 | 0.4854 |

To'liq datasetda barcha metrikalar yaxshilandi (ROC-AUC +0.0056, PR-AUC
+0.0111) — ko'proq misol modelga kam uchraydigan fraud naqshlarini yaxshiroq
o'rganish imkonini berdi.

### Inference latency (production argumenti)

30,000 qatorlik test setda `predict_proba` vaqti o'lchandi:

| Model | Total (ms) | Per 1k qator (ms) |
|---|---|---|
| Logistic Regression | 2.2 | 0.073 |
| **XGBoost (eng tez boosting)** | 51.6 | 1.721 |
| CatBoost | 65.5 | 2.185 |
| LightGBM | 106.3 | 3.543 |

Kutilganidan farqli natija: LightGBM eng kam daraxtga ega (317ta, XGBoost'ning
720tasi va CatBoost'ning 1709tasidan kam) bo'lsa-da, aslida **eng sekin**
inference qildi — latency bu holatda daraxt soniga emas, kutubxonaning ichki
predict-implementatsiyasiga bog'liq ekan. Amalda farq (~50-100ms / 30k qator)
real-time scoring uchun ahamiyatsiz, shuning uchun LightGBM ROC-AUC/PR-AUC
ustunligi tufayli baribir eng maqbul tanlov bo'lib qoladi.

## Feature Importance

Har bir boosting model uchun Top-20 feature importance:
- ![XGBoost](images/feature_importance_xgb.png)
- ![LightGBM](images/feature_importance_lgbm.png)
- ![CatBoost](images/feature_importance_catboost.png)

48 ta union feature orasida faqat **`C1`** — barcha uchala modelning Top-20'siga
kiradi (past overlap: modellar turli split-mexanizmi tufayli har xil ustunlarga
urg'u beradi), yana 10 ta feature ikkita modelning Top-20'sida uchraydi
(batafsil: `03_models.ipynb`, 18-19 bo'lim).

## Business Decision

1000 tranzaksiyadan 100 tasi "fraud" deb belgilansa va shulardan 30 tasi haqiqiy
fraud bo'lsa: **Precision = 30%**, 70 ta False Positive (mijoz noqulayligi,
operatsion xarajat). Bank uchun odatda **False Negative (o'tkazib yuborilgan
fraud) FP'dan qimmatga tushadi** — to'g'ridan-to'g'ri moliyaviy zarar va
komplayns xavfi. Shu sababli threshold tanlashda ko'pincha Recall'ga ustunlik
beriladi, hatto Precision pasayishi hisobiga bo'lsa ham.

**O'z modelimizdan olingan aniq javob (yuqoridagi Threshold optimizatsiyasi
bo'limi):** HA, threshold o'zgartirish kerak — default 0.50 F1-optimal emas.
Threshold'ni 0.193'ga tushirish test setda Recall'ni +12.7 foiz punktga
oshiradi (0.3382→0.4649, ya'ni 139 ta qo'shimcha fraud tutiladi), Precision
esa 25.6 foiz punktga tushadi (0.8136→0.5580, 319 ta qo'shimcha FP). FN narxi
FP narxidan yuqori bo'lgani sababli bu trade-off amalda foydali; yakuniy
threshold FP/FN narxlarining aniq nisbatiga qarab yanada moslashtirilishi
mumkin. To'liq tahlil: `03_models.ipynb`, Threshold optimizatsiyasi va
23-bo'lim.

## Repository Structure

```
fraud-detection-ml/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_models.ipynb
│   └── 04_tuning.ipynb
├── src/
│   └── preprocessing.py
└── images/
    ├── target_distribution.png
    ├── correlation.png
    ├── feature_importance_xgb.png
    ├── feature_importance_lgbm.png
    ├── feature_importance_catboost.png
    └── precision_recall_curve.png
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Kaggle credentials (`~/.kaggle/kaggle.json` yoki `KAGGLE_API_TOKEN` env var) sozlangach,
`data/` papkasiga `train_transaction.csv` va `train_identity.csv` fayllarini joylashtirib,
notebooklarni ketma-ket (`01` → `02` → `03` → `04`) ishga tushiring.
