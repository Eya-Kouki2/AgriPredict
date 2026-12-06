# 🌱 Agricultural Yield Prediction & Crop Recommendation

## 📌 Project Overview

This project aims to develop a Machine Learning solution that predicts agricultural crop yield and recommends suitable crops based on soil properties, climatic conditions, parcel characteristics, and farming practices.

The system analyzes agricultural data to support farmers in making more informed decisions.

🌐 **Live Demo:** [Try AgriPredict](https://agripredict-hk9y4zmdmlfjwhtvyj5nxb.streamlit.app/)

---

## 🎯 Objectives

- **Crop Recommendation:** Identify the most suitable crop among 12 classes using multi-class classification based on soil and climatic conditions.
- **Yield Prediction:** Estimate expected agricultural production in tonnes per hectare using regression models.
- **Data Analysis:** Explore relationships between agricultural, environmental, and soil-related factors.
- **Model Evaluation:** Compare different Machine Learning algorithms and evaluate their performance.
- **Decision Support:** Provide data-driven insights to support agricultural decision-making.
- **Interactive Deployment:** Develop an accessible interface for agricultural predictions and data exploration.

---

## ✨ Features

- Agricultural dataset preprocessing and cleaning.
- Exploratory Data Analysis (EDA).
- Feature selection and engineering.
- Missing-value handling and data standardization.
- Crop recommendation using classification algorithms.
- Agricultural yield prediction using regression algorithms.
- Model evaluation and performance comparison.
- Interactive data visualizations.
- Streamlit web application for real-time predictions.

---

## 🛠️ Technologies Used

- **Python 3.14** – Programming language.
- **Pandas & NumPy** – Data manipulation and preprocessing.
- **Scikit-learn & XGBoost** – Machine Learning algorithms and model evaluation.
- **Matplotlib, Seaborn & Plotly** – Data visualization.
- **Streamlit** – Interactive web application and deployment.
- **Joblib** – Model serialization and storage.

---

## 📂 Project Structure

```text
AgriPredict/
│
├── data/
│   └── dataset_rendement_agricole.csv
│
├── assets/
│   └── logo.png
│
├── .streamlit/
│   └── config.toml
│
├── models/
│   ├── best_clf_model_compressed.joblib
│   ├── best_reg_model.joblib
│   ├── donnees_eda.csv
│   ├── encoder.joblib
│   ├── label_encoder.joblib
│   ├── metadata.joblib
│   ├── scaler_clf.joblib
│   └── scaler_reg.joblib
│
├── Agricu.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

1. Clone the repository:

```bash
git clone https://github.com/Eya-Kouki2/AgriPredict.git
```

2. Navigate to the project directory:

```bash
cd AgriPredict
```

3. Create and activate a virtual environment:

```bash
python -m venv venv
```

On Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

### Run the Streamlit Application

```bash
streamlit run app.py
```

### Run the Machine Learning Pipeline

To execute the complete data preprocessing, exploratory analysis, model training, and evaluation pipeline:

```bash
python Agricu.py
```

> **Note:** Pre-trained models are already included in the `models/` directory, so retraining is optional.

---

## 📊 Results

Model performance and evaluation metrics are assessed using an 80/20 Train/Test split.

Detailed results include:
- Classification performance (Accuracy, Precision, Recall, F1-score).
- Regression performance (R², MAE, RMSE).
- Train vs. Test performance comparison.
- 5-fold cross-validation.
- Overfitting analysis.

---

## 👩‍💻 Contributor

- **Eya Kouki** — [GitHub Profile](https://github.com/Eya-Kouki2)

---

## 📄 License

This project is developed for educational purposes.
