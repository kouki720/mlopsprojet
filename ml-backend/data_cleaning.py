# ml-backend/data_cleaning.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
import os
from datetime import datetime

app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "http://localhost:5174"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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

# ============================================
# Feature Engineering
# ============================================

def add_features(df):
    """Ajoute les features dérivées sans causer de data leakage"""
    d = df.copy()
    d["car_age"] = CURRENT_YEAR - d["year_produced"]
    d["km_per_year"] = d["odometer_value"] / (d["car_age"] + 1)
    d['luxury_brand_flag'] = d['manufacturer_name'].isin(LUXURY_BRANDS).astype(int)
    return d

# ============================================
# API Endpoints
# ============================================

@app.get("/api/cleaning/datasets")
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
                "rows": len(df),
                "columns": len(df.columns)
            })
    return datasets

@app.post("/api/cleaning/analyze_outliers")
async def analyze_outliers(data: dict):
    """Analyse les valeurs aberrantes du dataset sélectionné"""
    dataset_id = data.get("dataset_id")
    
    # Trouver le fichier
    filename = None
    for f in os.listdir(NETTOYED_DIR):
        if dataset_id in f and f.endswith('.csv'):
            filename = f
            break
    
    if not filename:
        raise HTTPException(404, "Dataset non trouvé")
    
    filepath = os.path.join(NETTOYED_DIR, filename)
    df = pd.read_csv(filepath)
    
    # Analyser les outliers
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    Q1 = df[numeric_cols].quantile(0.25)
    Q3 = df[numeric_cols].quantile(0.75)
    IQR = Q3 - Q1
    
    outliers_per_col = ((df[numeric_cols] < (Q1 - 1.5 * IQR)) | (df[numeric_cols] > (Q3 + 1.5 * IQR)))
    outliers_count = outliers_per_col.sum().sort_values(ascending=False)
    
    # Créer le masque
    outliers_mask = outliers_per_col.any(axis=1)
    outliers_count_total = outliers_mask.sum()
    
    return {
        "dataset_name": dataset_id,
        "total_rows": len(df),
        "outliers_count": int(outliers_count_total),
        "clean_rows": int(len(df) - outliers_count_total),
        "outliers_per_column": {col: int(count) for col, count in outliers_count.items() if count > 0},
        "numeric_columns": numeric_cols,
        "has_outliers": outliers_count_total > 0
    }

@app.post("/api/cleaning/create_splits")
async def create_splits(data: dict):
    """Crée deux versions: avec outliers et sans outliers, applique feature engineering"""
    dataset_id = data.get("dataset_id")
    new_base_name = data.get("new_name", dataset_id)
    apply_feature_engineering = data.get("apply_feature_engineering", True)
    
    # Trouver le fichier source
    filename = None
    for f in os.listdir(NETTOYED_DIR):
        if dataset_id in f and f.endswith('.csv'):
            filename = f
            break
    
    if not filename:
        raise HTTPException(404, "Dataset non trouvé")
    
    filepath = os.path.join(NETTOYED_DIR, filename)
    df = pd.read_csv(filepath)
    
    # Analyser les outliers
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    Q1 = df[numeric_cols].quantile(0.25)
    Q3 = df[numeric_cols].quantile(0.75)
    IQR = Q3 - Q1
    
    outliers_per_col = ((df[numeric_cols] < (Q1 - 1.5 * IQR)) | (df[numeric_cols] > (Q3 + 1.5 * IQR)))
    outliers_mask = outliers_per_col.any(axis=1)
    
    # Créer les deux versions
    df_with_outliers = df.copy()
    df_without_outliers = df[~outliers_mask].copy()
    
    # Appliquer feature engineering si demandé
    if apply_feature_engineering:
        df_with_outliers = add_features(df_with_outliers)
        df_without_outliers = add_features(df_without_outliers)
    
    # Sauvegarder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    with_outliers_filename = f"{new_base_name}_with_outliers_{timestamp}.csv"
    without_outliers_filename = f"{new_base_name}_without_outliers_{timestamp}.csv"
    
    with_outliers_path = os.path.join(WITH_OUTLIERS_DIR, with_outliers_filename)
    without_outliers_path = os.path.join(WITHOUT_OUTLIERS_DIR, without_outliers_filename)
    
    df_with_outliers.to_csv(with_outliers_path, index=False)
    df_without_outliers.to_csv(without_outliers_path, index=False)
    
    # Statistiques
    stats = {
        "with_outliers": {
            "rows": len(df_with_outliers),
            "columns": len(df_with_outliers.columns),
            "file": with_outliers_filename
        },
        "without_outliers": {
            "rows": len(df_without_outliers),
            "columns": len(df_without_outliers.columns),
            "file": without_outliers_filename
        },
        "outliers_removed": int(outliers_mask.sum()),
        "feature_engineering_applied": apply_feature_engineering,
        "new_features": ["car_age", "km_per_year", "luxury_brand_flag"] if apply_feature_engineering else []
    }
    
    return {
        "message": "Datasets créés avec succès",
        "stats": stats,
        "with_outliers_id": with_outliers_filename.replace('.csv', ''),
        "without_outliers_id": without_outliers_filename.replace('.csv', '')
    }

@app.get("/api/cleaning/with_outliers")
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
                "rows": len(df),
                "columns": len(df.columns)
            })
    return datasets

@app.get("/api/cleaning/without_outliers")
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
                "rows": len(df),
                "columns": len(df.columns)
            })
    return datasets

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)