# ml-backend/routes_cleaning.py
from fastapi import APIRouter, HTTPException
import pandas as pd
import numpy as np
import os
from datetime import datetime

router = APIRouter()

# Dossiers
NETTOYED_DIR = "datasets_nettoyes"
WITH_OUTLIERS_DIR = "datasets_with_outliers"
WITHOUT_OUTLIERS_DIR = "datasets_without_outliers"
os.makedirs(NETTOYED_DIR, exist_ok=True)
os.makedirs(WITH_OUTLIERS_DIR, exist_ok=True)
os.makedirs(WITHOUT_OUTLIERS_DIR, exist_ok=True)

# Configuration
CURRENT_YEAR = 2026
LUXURY_BRANDS = {'BMW', 'Mercedes', 'Audi', 'Porsche', 'Lexus', 'Jaguar', 'Land Rover'}

def add_features(df, add_log_price=True):
    """Ajoute les features dérivées"""
    d = df.copy()
    d["car_age"] = CURRENT_YEAR - d["year_produced"]
    d["km_per_year"] = d["odometer_value"] / (d["car_age"] + 1)
    d['luxury_brand_flag'] = d['manufacturer_name'].isin(LUXURY_BRANDS).astype(int)
    
    # Ajouter log_price si la colonne price_usd existe et si demandé
    if add_log_price and "price_usd" in d.columns:
        # Éviter log(0) en remplaçant les 0 par une petite valeur
        price_for_log = d["price_usd"].clip(lower=1)
        d["log_price"] = np.log(price_for_log)
    
    return d

# ============================================
# GET des datasets dans les trois dossiers
# ============================================

@router.get("/cleaning/datasets")
async def get_available_datasets():
    """Retourne la liste des datasets nettoyés disponibles"""
    datasets = []
    for filename in os.listdir(NETTOYED_DIR):
        if filename.endswith('.csv'):
            filepath = os.path.join(NETTOYED_DIR, filename)
            df = pd.read_csv(filepath)
            datasets.append({
                "id": filename.replace('.csv', ''),
                "name": filename.replace('.csv', ''),
                "filename": filename,
                "rows": int(len(df)),
                "columns": int(len(df.columns)),
                "folder": "nettoyes"
            })
    return datasets

@router.get("/cleaning/with_outliers")
async def get_with_outliers():
    """Retourne la liste des datasets avec outliers"""
    datasets = []
    for filename in os.listdir(WITH_OUTLIERS_DIR):
        if filename.endswith('.csv'):
            filepath = os.path.join(WITH_OUTLIERS_DIR, filename)
            df = pd.read_csv(filepath)
            datasets.append({
                "id": filename.replace('.csv', ''),
                "name": filename.replace('.csv', ''),
                "filename": filename,
                "rows": int(len(df)),
                "columns": int(len(df.columns)),
                "folder": "with_outliers"
            })
    return datasets

@router.get("/cleaning/without_outliers")
async def get_without_outliers():
    """Retourne la liste des datasets sans outliers"""
    datasets = []
    for filename in os.listdir(WITHOUT_OUTLIERS_DIR):
        if filename.endswith('.csv'):
            filepath = os.path.join(WITHOUT_OUTLIERS_DIR, filename)
            df = pd.read_csv(filepath)
            datasets.append({
                "id": filename.replace('.csv', ''),
                "name": filename.replace('.csv', ''),
                "filename": filename,
                "rows": int(len(df)),
                "columns": int(len(df.columns)),
                "folder": "without_outliers"
            })
    return datasets

# ============================================
# Analyse des outliers (fonctionne pour tous les dossiers)
# ============================================

@router.post("/cleaning/analyze_outliers")
async def analyze_outliers(data: dict):
    """Analyse les valeurs aberrantes - fonctionne pour tous les dossiers"""
    dataset_id = data.get("dataset_id")
    source_folder = data.get("source_folder", "nettoyes")  # nettoyes, with_outliers, without_outliers
    
    # Déterminer le dossier source
    if source_folder == "nettoyes":
        target_dir = NETTOYED_DIR
    elif source_folder == "with_outliers":
        target_dir = WITH_OUTLIERS_DIR
    else:
        target_dir = WITHOUT_OUTLIERS_DIR
    
    filename = None
    for f in os.listdir(target_dir):
        if dataset_id in f and f.endswith('.csv'):
            filename = f
            break
    
    if not filename:
        raise HTTPException(404, "Dataset non trouvé")
    
    filepath = os.path.join(target_dir, filename)
    df = pd.read_csv(filepath)
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Exclure les colonnes de features ajoutées si elles existent
    exclude_cols = ['car_age', 'km_per_year', 'luxury_brand_flag', 'log_price']
    numeric_cols = [col for col in numeric_cols if col not in exclude_cols]
    
    if not numeric_cols:
        return {
            "dataset_name": dataset_id,
            "total_rows": int(len(df)),
            "outliers_count": 0,
            "clean_rows": int(len(df)),
            "outliers_per_column": {},
            "numeric_columns": [],
            "has_outliers": False,
            "message": "Aucune colonne numérique à analyser"
        }
    
    Q1 = df[numeric_cols].quantile(0.25)
    Q3 = df[numeric_cols].quantile(0.75)
    IQR = Q3 - Q1
    
    # Convertir en dictionnaire Python pur
    outliers_per_col = {}
    for col in numeric_cols:
        col_outliers = ((df[col] < (Q1[col] - 1.5 * IQR[col])) | (df[col] > (Q3[col] + 1.5 * IQR[col]))).sum()
        if col_outliers > 0:
            outliers_per_col[col] = int(col_outliers)
    
    # Créer le masque
    outlier_mask = pd.Series(False, index=df.index)
    for col in numeric_cols:
        outlier_mask = outlier_mask | (df[col] < (Q1[col] - 1.5 * IQR[col])) | (df[col] > (Q3[col] + 1.5 * IQR[col]))
    
    outliers_count_total = int(outlier_mask.sum())
    
    return {
        "dataset_name": dataset_id,
        "source_folder": source_folder,
        "total_rows": int(len(df)),
        "outliers_count": outliers_count_total,
        "clean_rows": int(len(df) - outliers_count_total),
        "outliers_per_column": outliers_per_col,
        "numeric_columns": numeric_cols,
        "has_outliers": outliers_count_total > 0
    }

# ============================================
# Création des splits (avec log_price)
# ============================================

@router.post("/cleaning/create_splits")
async def create_splits(data: dict):
    """Crée deux versions: avec outliers et sans outliers, avec feature engineering incluant log_price"""
    dataset_id = data.get("dataset_id")
    new_base_name = data.get("new_name", dataset_id)
    apply_feature_engineering = data.get("apply_feature_engineering", True)
    
    filename = None
    for f in os.listdir(NETTOYED_DIR):
        if dataset_id in f and f.endswith('.csv'):
            filename = f
            break
    
    if not filename:
        raise HTTPException(404, "Dataset non trouvé")
    
    filepath = os.path.join(NETTOYED_DIR, filename)
    df = pd.read_csv(filepath)
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    Q1 = df[numeric_cols].quantile(0.25)
    Q3 = df[numeric_cols].quantile(0.75)
    IQR = Q3 - Q1
    
    outlier_mask = pd.Series(False, index=df.index)
    for col in numeric_cols:
        outlier_mask = outlier_mask | (df[col] < (Q1[col] - 1.5 * IQR[col])) | (df[col] > (Q3[col] + 1.5 * IQR[col]))
    
    df_with_outliers = df.copy()
    df_without_outliers = df[~outlier_mask].copy()
    
    # Liste des nouvelles features
    new_features = []
    
    if apply_feature_engineering:
        df_with_outliers = add_features(df_with_outliers, add_log_price=True)
        df_without_outliers = add_features(df_without_outliers, add_log_price=True)
        new_features = ["car_age", "km_per_year", "luxury_brand_flag", "log_price"]
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    with_outliers_filename = f"{new_base_name}_with_outliers_{timestamp}.csv"
    without_outliers_filename = f"{new_base_name}_without_outliers_{timestamp}.csv"
    
    with_outliers_path = os.path.join(WITH_OUTLIERS_DIR, with_outliers_filename)
    without_outliers_path = os.path.join(WITHOUT_OUTLIERS_DIR, without_outliers_filename)
    
    df_with_outliers.to_csv(with_outliers_path, index=False)
    df_without_outliers.to_csv(without_outliers_path, index=False)
    
    return {
        "message": "Datasets créés avec succès",
        "stats": {
            "with_outliers": {
                "rows": int(len(df_with_outliers)),
                "columns": int(len(df_with_outliers.columns))
            },
            "without_outliers": {
                "rows": int(len(df_without_outliers)),
                "columns": int(len(df_without_outliers.columns))
            },
            "outliers_removed": int(outlier_mask.sum()),
            "feature_engineering_applied": apply_feature_engineering,
            "new_features": new_features
        }
    }