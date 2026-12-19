# FoodWiseAI — Retail Demand Forecasting & Produce Freshness Intelligence

End-to-end applied AI project (**NTI AI for Business**) combining store-level grocery demand forecasting on the **M5 Forecasting (Walmart)** dataset with automated 16-class fruit quality inspection on the **Fresh & Rotten Fruits** dataset inside a unified **Streamlit** web application.

---

## Repository Structure

Each module lives in an isolated folder so every team member pushes their own work independently without merge conflicts:

```text
FoodWiseAI/
├── .streamlit/
│   └── config.toml                # Calm editorial theme configuration
├── eda/
│   ├── m5/                        # Layer 1A: M5_EDA.ipynb + lightweight summary CSVs
│   └── fruits/                    # Layer 1B: Fruits_EDA.ipynb + fruits_class_counts.csv
├── ml/
│   ├── notebooks/                 # Layer 2: M5_ML.ipynb
│   ├── outputs/                   # ml_model_comparison.csv (+ optional feature_importance.csv)
│   └── model/                     # best_ml_model.joblib
├── dl/
│   ├── notebooks/                 # Layer 3: Fruits_DL.ipynb (ANN vs. CNN)
│   ├── outputs/                   # dl_model_comparison.csv + class_names.json
│   └── model/                     # best_cnn_fruits.keras
├── powerbi/                       # Optional BI dashboard folder
├── app/
│   └── streamlit_app.py           # Layer 4: Integrated Streamlit web application
├── .gitignore
├── requirements.txt
└── README.md
```

---

## خطوات رفع الملفات لكل عضو في التيم (Team Contribution Guide)

عشان كل عضو في التيم يظهر اسمه وحسابه الشخصي رسمياً في الـ **Contributors** والـ **Commit History** بدون ما يحصل أي تعارض بين الملفات، اتبع الخطوات البسيطة دي:

### 1. قبول دعوة الإضافة (Collaborator Invite)
- افتح إيميلك أو ادخل على `https://github.com/VhmedSherif/FoodWiseAI/invitations` واضغط **Accept invitation**.

### 2. اعرف الفولدر المخصص ليك وأسماء الملفات المطلوبة

| الجزء (Role) | الفولدر المخصص ليك فقط | الملفات المطلوب رفعها بالاسم |
| :--- | :--- | :--- |
| **EDA — M5 Walmart** | `eda/m5/` | `M5_EDA.ipynb` + ملخصات CSV الصغيرة فقط (مثل `M5_data_dictionary.csv`) |
| **EDA — Fruits** | `eda/fruits/` | `Fruits_EDA.ipynb` + `fruits_class_counts.csv` |
| **Machine Learning (M5)** | `ml/` | `ml/notebooks/M5_ML.ipynb`<br>`ml/outputs/ml_model_comparison.csv`<br>`ml/model/best_ml_model.joblib` |
| **Deep Learning (Fruits)** | `dl/` | `dl/notebooks/Fruits_DL.ipynb`<br>`dl/outputs/dl_model_comparison.csv`<br>`dl/outputs/class_names.json`<br>`dl/model/best_cnn_fruits.keras` |
| **App & Deployment (Layer 4)** | `app/` + `.streamlit/` | `app/streamlit_app.py` + `.streamlit/config.toml` |

---

### 3. إزاي ترفع ملفاتك في فولدرك فقط؟ (اختار طريقة واحدة)

#### الطريقة الأولى (الأسهل — من متصفح GitHub مباشرةً في 30 ثانية)
1. افتح ريبو `VhmedSherif/FoodWiseAI` وأنت مسجل دخول بحسابك على GitHub.
2. ادخل **جوه الفولدر المخصص ليك بس** (مثلاً `eda/m5` أو `ml/notebooks`).
3. اضغط فوق على زرار **`Add file`** ثم **`Upload files`**.
4. اسحب ملفاتك المطلوبة بس، واكتب وصف قصير تحت في خانة **Commit changes** (مثلاً: `Add M5 EDA notebook and summary CSVs`).
5. اختار **`Commit directly to the main branch`** واضغط **`Commit changes`**.

#### الطريقة الثانية (باستخدام Git من جهازك)
```bash
git clone https://github.com/VhmedSherif/FoodWiseAI.git
cd FoodWiseAI
git pull origin main

# حط ملفاتك جوه الفولدر المخصص ليك فقط، وبعدين ضيف فولدرك بس:
git add <اسم-فولدرك>/
git commit -m "Add <اسم-جزئك> deliverables"
git push origin main
```

---

### 4. قواعد مهمة جداً قبل الرفع
- **ارفع في فولدرك فقط:** متمسحش أو تعدل أي ملف برا الفولدر المخصص ليك (ومتمسحش ملفات `app/`).
- **ممنوع رفع الداتا الخام أو الصور:** متعملش Upload لملفات وولمارت الخام (`sales_train_*.csv`، `sell_prices.csv`، `calendar.csv`)، ولا ملف `M5_prepared.csv` أو `M5_prepared.parquet`، ولا فولدرات صور الفواكه الخام، ولا أي ملفات `.zip` (ملف `.gitignore` مضبوط لمنعها).
- **لو حجم الموديل أكبر من `95 MB`:** GitHub بيرفض أي ملف فردي أكبر من `100 MB`. لو ملف `best_cnn_fruits.keras` أو `best_ml_model.joblib` طلع أكبر من `95 MB`، ارفعه على Google Drive بصلاحية **Anyone with the link** وحط اللينك بتاعه جوه `README.md` اللي في فولدر `model/` عشان تطبيق Streamlit يحمّله تلقائياً وقت التشغيل.

---

## Running the Streamlit App Locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

For **Streamlit Community Cloud** deployment, point the repository to `VhmedSherif/FoodWiseAI`, branch `main`, and set the main file path to `app/streamlit_app.py`.
