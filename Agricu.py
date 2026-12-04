
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import unicodedata

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    accuracy_score,
    f1_score,
    confusion_matrix,classification_report ,recall_score,precision_score,

)



# 1. Load dataset
dataset = pd.read_csv("data/dataset_rendement_agricole.csv")

# 2. Explore dataset
print("Dimensions:", dataset.shape)
print("\nFirst rows:", dataset.head())
print("\nDataset information:", dataset.info())
print("\nStatistical description:", dataset.describe(include='all'))
print("\nColumns:", dataset.columns)

# 3. Check missing values
print("\nNumber of null values:", dataset.isnull().sum())

# 4. Check duplicates
print("\nNumber of duplicates:", dataset.duplicated().sum())

# 5. Remove duplicates
dataset = dataset.drop_duplicates()

# 1. Remove unnecessary columns
dataset = dataset.drop(['source', 'commentaire'], axis=1)

# 2. Replace invalid values with NaN
missing_values = ["", "NA", "N/A", "null", "NULL", "?", "inconnu", "nan", "--", "-999"]
dataset = dataset.replace(missing_values, np.nan)

print("\nNumber of missing values:")
print(dataset.isnull().sum())

print("\nTotal missing values:", dataset.isnull().sum().sum())

# 5. Explore Boolean variables

print("Irrigation values:")
print(dataset['irrigation'].value_counts(dropna=False))

print("\nPrecedent legumineuse values:")
print(dataset['precedent_legumineuse'].value_counts(dropna=False))

print("\nUnique values:")
print("Irrigation:", dataset['irrigation'].unique())
print("Precedent legumineuse:", dataset['precedent_legumineuse'].unique())

# 5. Convert Boolean variables

oui_non = {
    "1": 1, "oui": 1, "yes": 1, "true": 1,
    "o": 1, "vrai": 1,

    "0": 0, "non": 0, "no": 0, "false": 0,
    "n": 0, "faux": 0
}

for col in ['irrigation', 'precedent_legumineuse']:

    dataset[col] = (
        dataset[col].astype('string').str.strip().str.lower().map(oui_non)
    )

print("\nIrrigation:")
print(dataset['irrigation'].value_counts(dropna=False))

print("\nPrecedent legumineuse:")
print(dataset['precedent_legumineuse'].value_counts(dropna=False))

# 6. Explore numerical columns

colonnes_numeriques = [
    'altitude_m', 'temp_moyenne_c', 'temp_min_c', 'temp_max_c',
    'pluviometrie_mm', 'humidite_pct', 'ensoleillement_h_jour',
    'ph_sol', 'matiere_organique_pct', 'azote_N_kg_ha',
    'phosphore_P_kg_ha', 'potassium_K_kg_ha', 'humidite_sol_pct',
    'irrigation_mm', 'engrais_kg_ha', 'indice_ravageurs',
    'evenements_extremes', 'rendement_t_ha'
]

for col in colonnes_numeriques:
    texte = dataset[col].astype('string').str.strip()
    texte = texte.str.replace(',', '.', regex=False)

    # Treat -999 as missing
    texte = texte.replace('-999', pd.NA)

    # Extract numerical values and remove units
    texte = texte.str.extract(r'(-?\d+\.?\d*)')[0]

    # Convert to numerical type
    dataset[col] = pd.to_numeric(texte, errors='coerce')

print("\nNumerical columns after conversion:")
print(dataset[colonnes_numeriques].dtypes)

print("\nFirst rows:")
print(dataset[colonnes_numeriques].head())

print("\nMissing values:")
print(dataset[colonnes_numeriques].isnull().sum())

print("===== ANNEE =====")
print(dataset['annee'].value_counts(dropna=False).head(30))

print("\nUnique years:")
print(dataset['annee'].dropna().unique()[:50])

print("\n===== MOIS SEMIS =====")
print(dataset['mois_semis'].value_counts(dropna=False).head(30))

print("\nUnique months:")
print(dataset['mois_semis'].dropna().unique())

dataset['annee'] = dataset['annee'].astype('string').str.strip()
dataset['annee'] = dataset['annee'].str.replace(r'\.0$', '', regex=True)
dataset['annee'] = dataset['annee'].str.split('/').str[0]

dataset['annee'] = dataset['annee'].replace({
    '10': '2010',
    '11': '2011',
    '12': '2012',
    '13': '2013',
    '14': '2014',
    '15': '2015',
    '16': '2016',
    '17': '2017',
    '18': '2018',
    '19': '2019',
    '20': '2020',
    '21': '2021',
    '22': '2022',
    '23': '2023',
    '24': '2024'
})

dataset['annee'] = pd.to_numeric(dataset['annee'], errors='coerce')

# coerce ya3ni eli maynjmsh ybdlou l num yrodou null
print(dataset['annee'].value_counts(dropna=False).sort_index())
print(dataset['annee'].unique())
print(dataset['annee'].dtype)

dataset['annee'] = dataset['annee'].astype('Int64')

dataset['mois_semis'] = dataset['mois_semis'].astype('string').str.strip().str.lower()

print(dataset['mois_semis'].value_counts(dropna=False).head(30))

mois_mapping = {
    'janvier': '1',
    'février': '2',
    'mars': '3',
    'avril': '4',
    'mai': '5',
    'juin': '6',
    'juillet': '7',
    'août': '8',
    'septembre': '9',
    'octobre': '10',
    'novembre': '11',
    'décembre': '12'
}

dataset['mois_semis'] = dataset['mois_semis'].replace(mois_mapping)

print(dataset['mois_semis'].value_counts(dropna=False).head(30))

dataset['mois_semis'] = dataset['mois_semis'].str.replace('m', '', regex=False)
dataset['mois_semis'] = pd.to_numeric(dataset['mois_semis'], errors='coerce')

print(dataset['mois_semis'].value_counts(dropna=False).sort_index())

print("\nUnique values:")
print(dataset['mois_semis'].unique())

print("\nData type:")
print(dataset['mois_semis'].dtype)

print("---------------------------------------------------")

# Exploration des variables catégorielles

print(dataset['zone_climatique'].value_counts(dropna=False))

dataset['zone_climatique'] = dataset['zone_climatique'].str.strip().str.lower()

print(dataset['zone_climatique'].value_counts(dropna=False))

zone_mapping = {
    'semi aride': 'semi-aride',
    'semiaride': 'semi-aride',
    'semia-rid': 'semi-aride',
    'semi-arid': 'semi-aride',

    'sub humide': 'subhumide',
    'sub-humide': 'subhumide',
    'subhumid': 'subhumide',

    'arid': 'aride',

    'cotier': 'littoral',
    'côtier': 'littoral',
    'litoral': 'littoral',

    'montagne': 'montagneux',
    'montagnard': 'montagneux',
    'montaneux': 'montagneux'
}

dataset['zone_climatique'] = dataset['zone_climatique'].replace(zone_mapping)

print(dataset['zone_climatique'].value_counts(dropna=False))

print("Unique values:")
print(dataset['zone_climatique'].unique())

print("\nNumber of categories:")
print(dataset['zone_climatique'].nunique())

print("\nMissing values:")
print(dataset['zone_climatique'].isnull().sum())

dataset['zone_climatique'] = dataset['zone_climatique'].replace({
    'aride.': 'aride',
    'humid': 'humide',
    '': np.nan
})

print(dataset['zone_climatique'].value_counts(dropna=False))

print("\nUnique values:")
print(dataset['zone_climatique'].unique())

print("\nNumber of categories:")
print(dataset['zone_climatique'].nunique())

print("-------Exploration des catégories---------------------------------")

print(dataset['type_sol'].value_counts(dropna=False))

print("\nUnique values:")
print(dataset['type_sol'].unique())

dataset['type_sol'] = dataset['type_sol'].astype('string').str.strip().str.lower()

sol_mapping = {

    # Limoneux
    'limoneu': 'limoneux',
    'limoneux.': 'limoneux',
    'limon': 'limoneux',

    # Argilo-limoneux
    'argilo limoneux': 'argilo-limoneux',
    'argilo-limon': 'argilo-limoneux',
    'argilolimoneux': 'argilo-limoneux',

    # Argileux
    'argileu': 'argileux',
    'argile': 'argileux',
    'argilleux': 'argileux',

    # Calcaire
    'calcair': 'calcaire',
    'calcaires': 'calcaire',

    # Sableux
    'sabeleux': 'sableux',
    'sableu': 'sableux',
    'sable': 'sableux',

    # Sablo-limoneux
    'sablo limoneux': 'sablo-limoneux',
    'sablo-limon': 'sablo-limoneux',
    'sablolimoneux': 'sablo-limoneux'
}

dataset['type_sol'] = dataset['type_sol'].replace(sol_mapping)
dataset['type_sol'] = dataset['type_sol'].replace('', np.nan)

print("===== TYPE SOL =====")

print(dataset['type_sol'].value_counts(dropna=False))

print("\nUnique values:")
print(dataset['type_sol'].unique())

print("\nNumber of categories:")
print(dataset['type_sol'].nunique())

print("\nMissing values:")
print(dataset['type_sol'].isnull().sum())

print("===== usage_pesticides =====")

print(dataset['usage_pesticides'].value_counts(dropna=False))

print("\nUnique values:")
print(dataset['usage_pesticides'].unique())

# Nettoyage de usage_pesticides

dataset['usage_pesticides'] = (
    dataset['usage_pesticides']
    .astype('string')
    .str.strip()
    .str.lower()
)

# Uniformiser les catégories
dataset['usage_pesticides'] = dataset['usage_pesticides'].replace({
    'eleve': 'élevé'
})

# Remplacer les chaînes vides par NaN
dataset['usage_pesticides'] = dataset['usage_pesticides'].replace('', np.nan)

# Vérification
print(dataset['usage_pesticides'].value_counts(dropna=False))
print("\nValeurs uniques:")
print(dataset['usage_pesticides'].unique())

print("===== CULTURE =====")

dataset['culture'] = (
    dataset['culture']
    .astype('string')
    .str.strip()
    .str.lower()
)

dataset['culture'] = dataset['culture'].replace({
    'ble': 'blé',
    'blé dur': 'blé',
    'mais': 'maïs',
    'betterave sucriere': 'betterave sucrière',
    'betterave': 'betterave sucrière',
    'tournesole': 'tournesol',
    'tournsol': 'tournesol',
    'oignons': 'oignon',
    'ognon': 'oignon',
    'tomatte': 'tomate',
    'tomates': 'tomate',
    'olive': 'olivier',
    'oliviers': 'olivier',
    'org': 'orge',
    'pdt': 'pomme de terre',
    'patate': 'pomme de terre',
    'poischiche': 'pois chiche',
    'pois-chiche': 'pois chiche',
    'pomme-de-terre': 'pomme de terre',
    'cotton': 'coton'
})

dataset['culture'] = dataset['culture'].replace(r'^\s*$', np.nan, regex=True)

dataset['culture_recommandee'] = (
    dataset['culture_recommandee']
    .astype('string')
    .str.strip()
    .str.lower()
)

dataset['culture_recommandee'] = dataset['culture_recommandee'].replace(r'^\s*$', np.nan, regex=True)

mapping_culture = {
    'ble': 'blé',
    'mais': 'maïs',
    'betterave sucriere': 'betterave sucrière',
    'betterave': 'betterave sucrière',
    'pois-chiche': 'pois chiche',
    'tomatte': 'tomate',
    'tomates': 'tomate',
    'ognon': 'oignon',
    'oignons': 'oignon',
    'tournsol': 'tournesol',
    'tournesole': 'tournesol',
    'org': 'orge',
    'oliviers': 'olivier',
    'olive': 'olivier',
    'cotton': 'coton',
    'poischiche': 'pois chiche',
    'pomme-de-terre': 'pomme de terre',
    'patate': 'pomme de terre',
    'pdt': 'pomme de terre',
    'blé dur': 'blé'
}

dataset['culture_recommandee'] = (
    dataset['culture_recommandee'].replace(mapping_culture)
)

print("CULTURE:")
print(dataset['culture'].value_counts(dropna=False))

print("\nCULTURE RECOMMANDEE:")
print(dataset['culture_recommandee'].value_counts(dropna=False))


colonnes_textuelles = dataset.select_dtypes(
    include=['object', 'string']
).columns

for col in colonnes_textuelles:
    print(f"\n===== {col} =====")
    print(dataset[col].value_counts(dropna=False).to_string())

print("-----------------------------Typee -------------------------:")
print(dataset.dtypes)

for col in ['zone_climatique', 'type_sol',
            'usage_pesticides', 'culture',
            'culture_recommandee']:

    print(f"\n===== {col} =====")
    print(dataset[col].value_counts(dropna=False))

colonnes_numeriques = dataset.select_dtypes(include=['number']).columns

print(dataset[colonnes_numeriques].describe().T)

import matplotlib.pyplot as plt
import seaborn as sns

colonnes_numeriques = dataset.select_dtypes(
    include=['number']
).columns

"""for col in colonnes_numeriques:
    plt.figure(figsize=(8, 4))
    sns.boxplot(x=dataset[col])
    plt.title(f'Boxplot de {col}')
    plt.show()"""

# Nous avons utilisé describe() pour calculer les statistiques descriptives
# (min, max, moyenne, quartiles) et les boxplots pour visualiser les valeurs aberrantes.
# Cela permet d’identifier les anomalies potentielles et de mieux comprendre
# la distribution des données avant le traitement.

dataset_eda = dataset.copy()

print('------------Phase 3 – Data Preprocessing---------------')

# 1. Separate training and prediction datasets

dataset_prediction = dataset[dataset['rendement_t_ha'].isnull()].copy()
dataset = dataset.dropna(subset=['rendement_t_ha']).copy()

# 2. Fill missing numerical values

colonnes_numeriques = dataset.select_dtypes(include='number').columns.drop(
    ['id_parcelle', 'rendement_t_ha'],
    errors='ignore'
)

for col in colonnes_numeriques:
    mediane = dataset[col].median()

    dataset[col] = dataset[col].fillna(mediane)
    dataset_prediction[col] = dataset_prediction[col].fillna(mediane)

# 3. Fill missing categorical values

colonnes_categorielles = dataset.select_dtypes(
    include=['object', 'string']
).columns.drop(
    ['culture_recommandee'],
    errors='ignore'
)

for col in colonnes_categorielles:
    mode = dataset[col].mode()[0]

    dataset[col] = dataset[col].fillna(mode)
    dataset_prediction[col] = dataset_prediction[col].fillna(mode)

# 4. Check missing values

print("Missing values in training:", dataset.isnull().sum().sum())

print("Missing values in prediction:",
      dataset_prediction.drop(columns=['rendement_t_ha']).isnull().sum().sum())


# ==========================================================
# PHASE 4 – ENCODING CATEGORICAL VARIABLES
# ==========================================================

print('------------Phase 4 – Encoding Categorical Variables---------------')

from sklearn.preprocessing import OneHotEncoder

# 1. Select categorical FEATURES only
# Exclude culture_recommandee because it is the classification target

colonnes_categorielles = dataset.select_dtypes(
    include=['object', 'string']
).columns.drop(
    ['culture_recommandee'],
    errors='ignore'
)

# 2. Replace remaining missing values with the most frequent value

for col in colonnes_categorielles:
    mode = dataset[col].mode(dropna=True)

    if not mode.empty:
        dataset[col] = dataset[col].fillna(mode[0])

# 3. Apply One-Hot Encoding

encoder = OneHotEncoder(
    sparse_output=False,
    handle_unknown='ignore'
)

encoded_data = encoder.fit_transform(
    dataset[colonnes_categorielles]
)

# 4. Convert encoded data into DataFrame

encoded_dataset = pd.DataFrame(
    encoded_data,
    columns=encoder.get_feature_names_out(colonnes_categorielles),
    index=dataset.index
)

# 5. Replace categorical FEATURES with encoded columns

dataset = dataset.drop(columns=colonnes_categorielles)

dataset = pd.concat(
    [dataset, encoded_dataset],
    axis=1
)

# 6. Check the result

print("Dataset after encoding:", dataset.shape)
print(dataset.head())

print("\nAvailable columns:")
print(dataset.columns.tolist())

print("\nClassification target preserved:")
print(dataset['culture_recommandee'].value_counts(dropna=False))


X = dataset.drop(columns=['rendement_t_ha', 'id_parcelle'])
y = dataset['rendement_t_ha']

print("Features shape:", X.shape)
print("Target shape:", y.shape)

print("--------------------Exploratory Data Analysis (EDA) / Data Visualization--------------------")

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)


def save_plot(filename):
    """Save the current figure without blocking execution."""
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, filename), dpi=120)
    plt.close()

# 1. Calculate correlation matrix

correlation_matrix = dataset.drop(
    columns=['id_parcelle'],
    errors='ignore'
).corr(numeric_only=True)

# 2. Display correlation heatmap

plt.figure(figsize=(16, 12))

sns.heatmap(
    correlation_matrix,
    annot=False,
    cmap='coolwarm',
    center=0,
    linewidths=0.3
)

plt.title('Correlation Heatmap - Agricultural Yield Prediction')
save_plot('correlation_heatmap.png')

print("-------------------- Histograms --------------------")

# Histogram 1: Rainfall

plt.figure(figsize=(8, 5))

sns.histplot(
    data=dataset,
    x='pluviometrie_mm',
    bins=20,
    kde=True,
    color='seagreen'
)

plt.title('Distribution of Rainfall')
plt.xlabel('Pluviometry (mm)')
plt.ylabel('Frequency')
save_plot('hist_rainfall.png')

# Histogram 2: Average Temperature

plt.figure(figsize=(8, 5))

sns.histplot(
    data=dataset,
    x='temp_moyenne_c',
    bins=20,
    kde=True,
    color='orange'
)

plt.title('Distribution of Average Temperature')
plt.xlabel('Average Temperature (°C)')
plt.ylabel('Frequency')
save_plot('hist_temperature.png')

# Rainfall: Montre la répartition des quantités de pluie enregistrées.
# Average Temperature: Montre la répartition des températures moyennes enregistrées.
# Agricultural Yield: Montre la répartition des rendements agricoles pour comprendre leur variation.

print("-------------------- EDA: TWO TARGETS --------------------")

# ==========================================
# 1. REGRESSION TARGET: AGRICULTURAL YIELD
# ==========================================

plt.figure(figsize=(8, 5))

sns.histplot(
    data=dataset_eda.dropna(subset=['rendement_t_ha']),
    x='rendement_t_ha',
    bins=20,
    kde=True,
    color='seagreen'
)

plt.title('Distribution of Agricultural Yield')
plt.xlabel('Yield (t/ha)')
plt.ylabel('Frequency')
save_plot('hist_yield.png')

# ==========================================
# 2. CLASSIFICATION TARGET: RECOMMENDED CROP
# ==========================================

plt.figure(figsize=(10, 5))

sns.countplot(
    data=dataset_eda.dropna(subset=['culture_recommandee']),
    x='culture_recommandee',
    order=dataset_eda['culture_recommandee'].dropna().value_counts().index,
    color='orange'
)

plt.title('Distribution of Recommended Crops')
plt.xlabel('Recommended Crop')
plt.ylabel('Number of Observations')
plt.xticks(rotation=30)
save_plot('count_recommended_crops.png')

print("EDA completed successfully!")

print("------------ Phase 5 – Training / Testing Split ------------")

from sklearn.model_selection import train_test_split

print('*****Target: rendement_t_ha*****')

dataset_reg = dataset.dropna(subset=['rendement_t_ha']).copy()

X_reg = dataset_reg.drop(
    columns=['rendement_t_ha', 'id_parcelle', 'culture_recommandee'],
    errors='ignore'
)

y_reg = dataset_reg['rendement_t_ha']

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg,
    y_reg,
    test_size=0.2,
    random_state=42
)

print("\nREGRESSION:")
print("X_train:", X_train_reg.shape)
print("X_test:", X_test_reg.shape)
print("y_train:", y_train_reg.shape)
print("y_test:", y_test_reg.shape)

print('*****Target: culture_recommandee*****')

dataset_clf = dataset.dropna(subset=['culture_recommandee']).copy()

X_clf = dataset_clf.drop(
    columns=['culture_recommandee', 'rendement_t_ha', 'id_parcelle'],
    errors='ignore'
)

#y_clf = dataset_clf['culture_recommandee']
# ----------Encode classification target for XGBoost-----

label_encoder = LabelEncoder()

y_clf = label_encoder.fit_transform(
    dataset_clf['culture_recommandee']
)

print("\nCrop label mapping:")

for number, crop in enumerate(label_encoder.classes_):
    print(number, "=", crop)
    
    
# Split classification data

X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
    X_clf,
    y_clf,
    test_size=0.2,
    random_state=42,
    stratify=y_clf
)

print("\nCLASSIFICATION:")
print("X_train:", X_train_clf.shape)
print("X_test:", X_test_clf.shape)
print("y_train:", y_train_clf.shape)
print("y_test:", y_test_clf.shape)

print("\nTraining and Testing split completed!")



import time
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    StackingRegressor,
    StackingClassifier
)
from xgboost import XGBRegressor, XGBClassifier


# ==========================================================
# FEATURE SCALING (for Linear, KNN, Logistic Regression)
# ==========================================================
scaler_reg = StandardScaler()
X_train_reg_scaled = scaler_reg.fit_transform(X_train_reg)
X_test_reg_scaled = scaler_reg.transform(X_test_reg)

scaler_clf = StandardScaler()
X_train_clf_scaled = scaler_clf.fit_transform(X_train_clf)
X_test_clf_scaled = scaler_clf.transform(X_test_clf)


# ==========================================================
# REGRESSION MODELS (aligned with test/Agricultural Yield Prediction.py)
# ==========================================================

print("\n========== REGRESSION MODELS ==========")

# 1. Linear Regression (scaled)
t0 = time.time()
linear_model = LinearRegression()
linear_model.fit(X_train_reg_scaled, y_train_reg)
time_lr = time.time() - t0

# 2. Decision Tree (regularized to limit overfitting on noisy yield data)
t0 = time.time()
tree_reg_model = DecisionTreeRegressor(
    max_depth=8,
    min_samples_leaf=5,
    random_state=42
)
tree_reg_model.fit(X_train_reg, y_train_reg)
time_dt_reg = time.time() - t0

# 3. Random Forest
t0 = time.time()
forest_reg_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)
forest_reg_model.fit(X_train_reg, y_train_reg)
time_rf_reg = time.time() - t0

# 4. XGBoost
t0 = time.time()
xgb_reg_model = XGBRegressor(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=4,
    random_state=42,
    objective='reg:squarederror',
    n_jobs=-1
)
xgb_reg_model.fit(X_train_reg, y_train_reg)
time_xgb_reg = time.time() - t0

# 5. Stacking (cv=5 as in test/, outer n_jobs=1 to avoid Windows process-spawn overhead)
base_reg_models = [
    ('lr', LinearRegression()),
    ('dt', DecisionTreeRegressor(max_depth=8, min_samples_leaf=5, random_state=42)),
    ('rf', RandomForestRegressor(n_estimators=50, max_depth=10, min_samples_leaf=5, random_state=42, n_jobs=-1)),
    ('xgb', XGBRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=4,
        random_state=42,
        objective='reg:squarederror',
        n_jobs=-1
    ))
]

t0 = time.time()
stacking_reg_model = StackingRegressor(
    estimators=base_reg_models,
    final_estimator=LinearRegression(),
    cv=5,
    n_jobs=1
)
stacking_reg_model.fit(X_train_reg, y_train_reg)
time_stack_reg = time.time() - t0

print("All regression models trained successfully!")


# ============================================================
# OVERFITTING CHECK & EVALUATION — REGRESSION
# ============================================================

print("\n========== REGRESSION OVERFITTING CHECK ==========")

regression_models = {
    "Linear Regression": linear_model,
    "Decision Tree": tree_reg_model,
    "Random Forest": forest_reg_model,
    "XGBoost": xgb_reg_model,
    "Stacking": stacking_reg_model
}

reg_times = {
    "Linear Regression": time_lr,
    "Decision Tree": time_dt_reg,
    "Random Forest": time_rf_reg,
    "XGBoost": time_xgb_reg,
    "Stacking": time_stack_reg
}

reg_scaled_models = {"Linear Regression"}

reg_overfitting_results = []
regression_results = []

for name, model in regression_models.items():
    X_tr = X_train_reg_scaled if name in reg_scaled_models else X_train_reg
    X_te = X_test_reg_scaled if name in reg_scaled_models else X_test_reg

    y_train_pred = model.predict(X_tr)
    y_test_pred = model.predict(X_te)

    train_r2 = r2_score(y_train_reg, y_train_pred)
    train_mae = mean_absolute_error(y_train_reg, y_train_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train_reg, y_train_pred))

    test_r2 = r2_score(y_test_reg, y_test_pred)
    test_mae = mean_absolute_error(y_test_reg, y_test_pred)
    test_mse = mean_squared_error(y_test_reg, y_test_pred)
    test_rmse = np.sqrt(test_mse)

    reg_overfitting_results.append({
        "Model": name,
        "Train R2": train_r2,
        "Test R2": test_r2,
        "Train MAE": train_mae,
        "Test MAE": test_mae,
        "Train RMSE": train_rmse,
        "Test RMSE": test_rmse,
        "R2 Gap": train_r2 - test_r2,
        "Time (s)": reg_times[name]
    })

    regression_results.append({
        "Model": name,
        "MAE": test_mae,
        "MSE": test_mse,
        "RMSE": test_rmse,
        "R2 Score": test_r2,
        "Time (s)": reg_times[name]
    })

reg_overfitting_df = pd.DataFrame(reg_overfitting_results)
regression_results = pd.DataFrame(regression_results).sort_values(by="R2 Score", ascending=False).reset_index(drop=True)

print(reg_overfitting_df.to_string(index=False))
print("\nRegression Results:")
print(regression_results.to_string(index=False))

best_reg_name = regression_results.loc[0, "Model"]
best_reg_model = regression_models[best_reg_name]
y_pred_best_reg = best_reg_model.predict(X_test_reg_scaled if best_reg_name in reg_scaled_models else X_test_reg)

# Actual vs Predicted Visualization (as in test/Agricultural Yield Prediction.py)
plt.figure(figsize=(8, 6))
plt.scatter(y_test_reg, y_pred_best_reg, alpha=0.5)
plt.xlabel("Actual Yield (ton/ha)")
plt.ylabel("Predicted Yield (ton/ha)")
plt.title(f"Actual vs Predicted Crop Yield - {best_reg_name}")
plt.plot([y_test_reg.min(), y_test_reg.max()], [y_test_reg.min(), y_test_reg.max()], color='red', linestyle='--')
save_plot("actual_vs_predicted.png")

# R2 Score Comparison Barplot
plt.figure(figsize=(10, 5))
sns.barplot(data=regression_results, x="Model", y="R2 Score")
plt.title("R2 Score Comparison Between Regression Models")
plt.xlabel("Models")
plt.ylabel("R2 Score")
plt.xticks(rotation=30)
save_plot("regression_r2_comparison.png")


# ==========================================================
# CLASSIFICATION MODELS (aligned with test/crop_recommendation.py + Stacking)
# ==========================================================

print("\n========== CLASSIFICATION MODELS ==========")

# 1. Decision Tree
t0 = time.time()
tree_clf_model = DecisionTreeClassifier(max_depth=14, min_samples_leaf=2, random_state=42)
tree_clf_model.fit(X_train_clf, y_train_clf)
time_dt_clf = time.time() - t0

# 2. Random Forest
t0 = time.time()
forest_clf_model = RandomForestClassifier(
    n_estimators=100,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
forest_clf_model.fit(X_train_clf, y_train_clf)
time_rf_clf = time.time() - t0

# 3. KNN (scaled)
t0 = time.time()
knn_clf_model = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
knn_clf_model.fit(X_train_clf_scaled, y_train_clf)
time_knn_clf = time.time() - t0

# 4. Logistic Regression (scaled)
t0 = time.time()
lr_clf_model = LogisticRegression(max_iter=2000, random_state=42)
lr_clf_model.fit(X_train_clf_scaled, y_train_clf)
time_lr_clf = time.time() - t0

# 5. XGBoost (n_estimators=100, lr=0.1, max_depth=6 as in test/)
t0 = time.time()
xgb_clf_model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    random_state=42,
    eval_metric='mlogloss',
    n_jobs=-1
)
xgb_clf_model.fit(X_train_clf, y_train_clf)
time_xgb_clf = time.time() - t0

# 6. Stacking
base_clf_models = [
    ('tree', DecisionTreeClassifier(max_depth=14, min_samples_leaf=2, random_state=42)),
    ('forest', RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=42, n_jobs=-1)),
    ('xgb', XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        eval_metric='mlogloss',
        n_jobs=-1
    ))
]

t0 = time.time()
stacking_clf_model = StackingClassifier(
    estimators=base_clf_models,
    final_estimator=LogisticRegression(max_iter=1000),
    cv=3,
    n_jobs=1
)
stacking_clf_model.fit(X_train_clf, y_train_clf)
time_stack_clf = time.time() - t0

print("All classification models trained successfully!")


# ============================================================
# OVERFITTING CHECK & EVALUATION — CLASSIFICATION
# ============================================================

print("\n========== CLASSIFICATION OVERFITTING CHECK ==========")

classification_models = {
    "Decision Tree": tree_clf_model,
    "Random Forest": forest_clf_model,
    "KNN": knn_clf_model,
    "Logistic Regression": lr_clf_model,
    "XGBoost": xgb_clf_model,
    "Stacking": stacking_clf_model
}

clf_times = {
    "Decision Tree": time_dt_clf,
    "Random Forest": time_rf_clf,
    "KNN": time_knn_clf,
    "Logistic Regression": time_lr_clf,
    "XGBoost": time_xgb_clf,
    "Stacking": time_stack_clf
}

clf_scaled_models = {"KNN", "Logistic Regression"}

clf_overfitting_results = []
classification_results = []

for name, model in classification_models.items():
    X_tr = X_train_clf_scaled if name in clf_scaled_models else X_train_clf
    X_te = X_test_clf_scaled if name in clf_scaled_models else X_test_clf

    y_train_pred = model.predict(X_tr)
    y_test_pred = model.predict(X_te)

    train_accuracy = accuracy_score(y_train_clf, y_train_pred)
    train_f1 = f1_score(y_train_clf, y_train_pred, average="weighted", zero_division=0)

    test_accuracy = accuracy_score(y_test_clf, y_test_pred)
    test_precision = precision_score(y_test_clf, y_test_pred, average="weighted", zero_division=0)
    test_recall = recall_score(y_test_clf, y_test_pred, average="weighted", zero_division=0)
    test_f1 = f1_score(y_test_clf, y_test_pred, average="weighted", zero_division=0)

    clf_overfitting_results.append({
        "Model": name,
        "Train Accuracy": train_accuracy,
        "Test Accuracy": test_accuracy,
        "Train F1": train_f1,
        "Test F1": test_f1,
        "Accuracy Gap": train_accuracy - test_accuracy,
        "Time (s)": clf_times[name]
    })

    classification_results.append({
        "Model": name,
        "Accuracy": test_accuracy,
        "Precision": test_precision,
        "Recall": test_recall,
        "F1 Score": test_f1,
        "Time (s)": clf_times[name]
    })

    print(f"\n========== {name} ==========")
    print(classification_report(
        y_test_clf,
        y_test_pred,
        target_names=label_encoder.classes_,
        zero_division=0
    ))

    cm = confusion_matrix(y_test_clf, y_test_pred)
    plt.figure(figsize=(12, 9))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Greens',
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_
    )
    plt.title(f'Confusion Matrix - {name}')
    plt.xlabel('Predicted Crop')
    plt.ylabel('Actual Crop')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    save_plot(f'confusion_matrix_{name.lower().replace(" ", "_")}.png')

clf_overfitting_df = pd.DataFrame(clf_overfitting_results)
classification_results = pd.DataFrame(classification_results).sort_values(by="F1 Score", ascending=False).reset_index(drop=True)

print("\nClassification Overfitting Check:")
print(clf_overfitting_df.to_string(index=False))
print("\nClassification Results:")
print(classification_results.to_string(index=False))

# Accuracy comparison bar chart (as in test/crop_recommendation.py)
plt.figure(figsize=(10, 5))
sns.barplot(data=classification_results, x="Model", y="Accuracy")
plt.title("Classification Models Accuracy Comparison")
plt.xlabel("Model")
plt.ylabel("Accuracy")
plt.xticks(rotation=30)
plt.ylim(0, 1)
save_plot("classification_accuracy_comparison.png")

best_clf_name = classification_results.loc[0, "Model"]
best_clf_model = classification_models[best_clf_name]
y_pred_best_clf = best_clf_model.predict(X_test_clf_scaled if best_clf_name in clf_scaled_models else X_test_clf)

# 5-fold Cross-Validation check on Random Forest (fast & robust check as in test/crop_recommendation.py)
cv_scores = cross_val_score(
    forest_clf_model,
    X_clf,
    y_clf,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)
print("\n5-Fold Cross Validation (Random Forest):")
print("Cross Validation Scores:", cv_scores)
print("Mean Accuracy:", cv_scores.mean())
print("Standard Deviation:", cv_scores.std())

y_pred_crops = label_encoder.inverse_transform(y_pred_best_clf.astype(int))
print("\nActual crops:")
print(label_encoder.inverse_transform(y_test_clf))
print("\nPredicted crops:")
print(y_pred_crops)


print("\n========== REGRESSION TARGET ANALYSIS ==========")
print(dataset_eda["rendement_t_ha"].describe())
print("\nNumber of missing values:")
print(dataset_eda["rendement_t_ha"].isna().sum())

plt.figure(figsize=(10, 5))
sns.histplot(dataset_eda["rendement_t_ha"].dropna(), kde=True)
plt.title("Distribution of Agricultural Yield")
plt.xlabel("Yield (t/ha)")
save_plot("yield_distribution.png")

plt.figure(figsize=(10, 4))
sns.boxplot(x=dataset_eda["rendement_t_ha"])
plt.title("Agricultural Yield - Outlier Detection")
save_plot("yield_outlier_boxplot.png")


# ==========================================================
# SAVE BEST MODELS & METADATA FOR app.py (as in test/)
# ==========================================================
os.makedirs("models", exist_ok=True)

joblib.dump(best_reg_model, "models/best_reg_model.joblib")
joblib.dump(best_clf_model, "models/best_clf_model_compressed.joblib", compress=3)
joblib.dump(scaler_reg, "models/scaler_reg.joblib")
joblib.dump(scaler_clf, "models/scaler_clf.joblib")
joblib.dump(encoder, "models/encoder.joblib")
joblib.dump(label_encoder, "models/label_encoder.joblib")

donnees_eda_clean = dataset_eda.dropna(subset=["rendement_t_ha", "culture_recommandee"]).copy()
donnees_eda_clean["culture"] = donnees_eda_clean["culture"].fillna(donnees_eda_clean["culture"].mode()[0])
donnees_eda_clean.to_csv("models/donnees_eda.csv", index=False, encoding="utf-8-sig")

metadata = {
    "feature_columns": list(X_train_reg.columns),
    "cat_cols": list(colonnes_categorielles),
    "best_reg_name": best_reg_name,
    "best_clf_name": best_clf_name,
    "best_reg_scaled": best_reg_name in reg_scaled_models,
    "best_clf_scaled": best_clf_name in clf_scaled_models,
    "regression_results": regression_results,
    "reg_overfitting_df": reg_overfitting_df,
    "classification_results": classification_results,
    "clf_overfitting_df": clf_overfitting_df,
    "cv_scores": cv_scores,
    "y_test_reg": y_test_reg.values,
    "y_pred_best_reg": y_pred_best_reg,
    "y_test_clf": y_test_clf,
    "y_pred_best_clf": y_pred_best_clf,
    "num_ranges": {c: (float(X_train_reg[c].min()), float(X_train_reg[c].max())) for c in X_train_reg.columns if c in dataset_eda.columns},
    "num_medians": {c: float(X_train_reg[c].median()) for c in X_train_reg.columns if c in dataset_eda.columns},
    "default_culture": str(donnees_eda_clean["culture"].mode()[0]),
    "rendement_ref": donnees_eda_clean.groupby("culture")["rendement_t_ha"].quantile(0.9).to_dict(),
}
joblib.dump(metadata, "models/metadata.joblib")
print("\nModels and metadata saved successfully in models/!")
