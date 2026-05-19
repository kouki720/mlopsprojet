# ml-backend/routes_data.py
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
import pandas as pd
import numpy as np
import os
import shutil
from datetime import datetime

router = APIRouter()

# Dossiers
BRUT_DIR = "datasets_bruts"
NETTOYED_DIR = "datasets_nettoyes"
os.makedirs(BRUT_DIR, exist_ok=True)
os.makedirs(NETTOYED_DIR, exist_ok=True)

@router.get("/datasets/bruts")
async def get_bruts():
    """Retourne la liste des datasets bruts"""
    datasets = []
    for filename in os.listdir(BRUT_DIR):
        if filename.endswith('.csv'):
            filepath = os.path.join(BRUT_DIR, filename)
            df = pd.read_csv(filepath)
            datasets.append({
                "id": filename.replace('.csv', ''),
                "name": filename.replace('.csv', ''),
                "rows": int(len(df)),
                "columns": int(len(df.columns)),
                "type": "brut"
            })
    return datasets

@router.get("/datasets/nettoyes")
async def get_nettoyes():
    """Retourne la liste des datasets nettoyés"""
    datasets = []
    for filename in os.listdir(NETTOYED_DIR):
        if filename.endswith('.csv'):
            filepath = os.path.join(NETTOYED_DIR, filename)
            df = pd.read_csv(filepath)
            datasets.append({
                "id": filename.replace('.csv', ''),
                "name": filename.replace('.csv', ''),
                "rows": int(len(df)),
                "columns": int(len(df.columns)),
                "type": "nettoye"
            })
    return datasets

@router.post("/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)):
    """Sauvegarde simple du fichier CSV dans datasets_bruts"""
    if not file.filename.endswith('.csv'):
        raise HTTPException(400, "Seuls les fichiers CSV sont acceptés")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = file.filename.replace('.csv', '')
    unique_filename = f"{base_name}_{timestamp}.csv"
    filepath = os.path.join(BRUT_DIR, unique_filename)
    
    with open(filepath, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    df = pd.read_csv(filepath)
    
    return {
        "id": unique_filename.replace('.csv', ''),
        "name": base_name,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "message": "Fichier brut sauvegardé"
    }

@router.post("/datasets/analyze/remove_features")
async def analyze_remove_features(data: dict):
    """Analyse et affiche toutes les colonnes du dataset (sans suppression)"""
    dataset_id = data.get("dataset_id")
    dataset_type = data.get("dataset_type", "brut")
    
    target_dir = BRUT_DIR if dataset_type == "brut" else NETTOYED_DIR
    filename = None
    for f in os.listdir(target_dir):
        if dataset_id in f and f.endswith('.csv'):
            filename = f
            break
    
    if not filename:
        raise HTTPException(404, "Dataset non trouvé")
    
    filepath = os.path.join(target_dir, filename)
    df = pd.read_csv(filepath)
    
    # Préparation du preview (toutes les colonnes)
    preview_data = []
    for _, row in df.head(15).iterrows():
        row_dict = {}
        for k, v in row.to_dict().items():
            if pd.isna(v):
                row_dict[k] = None
            elif isinstance(v, (np.integer, np.floating)):
                row_dict[k] = float(v)
            else:
                row_dict[k] = str(v)[:50]
        preview_data.append(row_dict)
    
    return {
        "dataset_name": dataset_id,
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "all_columns": df.columns.tolist(),
        "preview": preview_data,
        "total_columns": int(len(df.columns)),
        "total_rows": int(len(df))
    }

@router.post("/datasets/analyze/info")
async def analyze_info(data: dict):
    """Analyse: types, valeurs manquantes, doublons"""
    dataset_id = data.get("dataset_id")
    dataset_type = data.get("dataset_type", "brut")
    
    target_dir = BRUT_DIR if dataset_type == "brut" else NETTOYED_DIR
    filename = None
    for f in os.listdir(target_dir):
        if dataset_id in f and f.endswith('.csv'):
            filename = f
            break
    
    if not filename:
        raise HTTPException(404, "Dataset non trouvé")
    
    filepath = os.path.join(target_dir, filename)
    df = pd.read_csv(filepath)
    
    dtypes = {str(k): str(v) for k, v in df.dtypes.to_dict().items()}
    
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_data = [
        {"column": str(col), "count": int(missing[col]), "pct": float(round(missing_pct[col], 2))}
        for col in missing[missing > 0].index
    ]
    
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "dtypes": dtypes,
        "missing_values": missing_data,
        "duplicates": int(df.duplicated().sum()),
        "column_list": df.columns.tolist()
    }

@router.post("/datasets/analyze/stats")
async def analyze_stats(data: dict):
    """Statistiques descriptives"""
    dataset_id = data.get("dataset_id")
    dataset_type = data.get("dataset_type", "brut")
    
    target_dir = BRUT_DIR if dataset_type == "brut" else NETTOYED_DIR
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
    
    result_stats = {}
    for col in numeric_cols[:10]:
        result_stats[str(col)] = {
            "min": float(df[col].min()) if not pd.isna(df[col].min()) else 0,
            "max": float(df[col].max()) if not pd.isna(df[col].max()) else 0,
            "mean": float(df[col].mean()) if not pd.isna(df[col].mean()) else 0,
            "median": float(df[col].median()) if not pd.isna(df[col].median()) else 0,
            "std": float(df[col].std()) if not pd.isna(df[col].std()) else 0
        }
    
    return {
        "numeric_columns": numeric_cols,
        "statistics": result_stats,
        "shape": [int(df.shape[0]), int(df.shape[1])]
    }

@router.post("/datasets/analyze/target_distribution")
async def analyze_target_distribution(data: dict):
    """Distribution de la variable cible"""
    dataset_id = data.get("dataset_id")
    dataset_type = data.get("dataset_type", "brut")
    target_col = data.get("target_col", "price_usd")
    
    target_dir = BRUT_DIR if dataset_type == "brut" else NETTOYED_DIR
    filename = None
    for f in os.listdir(target_dir):
        if dataset_id in f and f.endswith('.csv'):
            filename = f
            break
    
    if not filename:
        raise HTTPException(404, "Dataset non trouvé")
    
    filepath = os.path.join(target_dir, filename)
    df = pd.read_csv(filepath)
    
    if target_col not in df.columns:
        return {
            "error": f"Colonne {target_col} non trouvée",
            "available_columns": df.columns.tolist()[:20]
        }
    
    target_data = df[target_col].dropna()
    
    if len(target_data) == 0:
        return {"error": "Aucune donnée valide"}
    
    hist, bins = np.histogram(target_data, bins=15)
    
    result = {
        "target_column": target_col,
        "count": int(len(target_data)),
        "min": float(target_data.min()),
        "max": float(target_data.max()),
        "mean": float(target_data.mean()),
        "median": float(target_data.median()),
        "std": float(target_data.std()),
        "percentiles": {
            "25%": float(target_data.quantile(0.25)),
            "50%": float(target_data.quantile(0.50)),
            "75%": float(target_data.quantile(0.75)),
            "90%": float(target_data.quantile(0.90)),
            "95%": float(target_data.quantile(0.95))
        },
        "histogram": [int(h) for h in hist],
        "bins": [float(b) for b in bins]
    }
    
    if "odometer_value" in df.columns:
        odometer_data = df["odometer_value"].dropna()
        if len(odometer_data) > 0:
            od_hist, od_bins = np.histogram(odometer_data, bins=15)
            result["odometer_histogram"] = [int(h) for h in od_hist]
            result["odometer_bins"] = [float(b) for b in od_bins]
    
    return result

@router.post("/datasets/clean")
async def clean_dataset(
    dataset_id: str = Form(...),
    dataset_type: str = Form("brut"),
    max_price: float = Form(...),
    new_name: str = Form(...),
    remove_feature_cols: bool = Form(True)
):
    """Nettoie le dataset: doublons + filtre prix + suppression des colonnes feature_X (optionnel)"""
    source_dir = BRUT_DIR if dataset_type == "brut" else NETTOYED_DIR
    source_filename = None
    for f in os.listdir(source_dir):
        if dataset_id in f and f.endswith('.csv'):
            source_filename = f
            break
    
    if not source_filename:
        raise HTTPException(404, "Dataset source non trouvé")
    
    source_path = os.path.join(source_dir, source_filename)
    df = pd.read_csv(source_path)
    
    # Variables pour suivre les modifications
    removed_feature_cols = []
    
    before = len(df)
    before_duplicates = df.duplicated().sum()
    
    # ÉTAPE 1: Supprimer les colonnes feature_X si demandé
    if remove_feature_cols:
        feature_cols = [f'feature_{i}' for i in range(10)]
        cols_to_drop = [col for col in feature_cols if col in df.columns]
        if cols_to_drop:
            removed_feature_cols = cols_to_drop
            df = df.drop(columns=cols_to_drop)
    
    # ÉTAPE 2: Supprimer doublons
    df = df.drop_duplicates()
    after_duplicates = len(df)
    
    # ÉTAPE 3: Filtrer par prix
    removed_by_price = 0
    if "price_usd" in df.columns:
        before_price = len(df)
        df = df[df["price_usd"] <= max_price]
        removed_by_price = before_price - len(df)
    
    # Sauvegarder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_filename = f"{new_name}_{timestamp}.csv"
    new_filepath = os.path.join(NETTOYED_DIR, new_filename)
    df.to_csv(new_filepath, index=False)
    
    # Construire le message de succès
    message_parts = ["Dataset nettoyé"]
    if removed_feature_cols:
        message_parts.append(f"colonnes supprimées: {', '.join(removed_feature_cols)}")
    
    return {
        "id": new_filename.replace('.csv', ''),
        "name": new_name,
        "rows_before": int(before),
        "duplicates_removed": int(before_duplicates),
        "rows_after_duplicates": int(after_duplicates),
        "removed_by_price": int(removed_by_price),
        "rows_final": int(len(df)),
        "max_price_used": float(max_price),
        "removed_feature_cols": removed_feature_cols,
        "feature_cols_removed": len(removed_feature_cols) > 0,
        "message": " | ".join(message_parts)
    }