# ml-backend/routes_visualization.py
from fastapi import APIRouter, HTTPException
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import base64
from io import BytesIO
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from category_encoders import TargetEncoder

router = APIRouter()

# Dossiers
WITH_OUTLIERS_DIR = "datasets_with_outliers"
WITHOUT_OUTLIERS_DIR = "datasets_without_outliers"
PRETRAINED_DIR = "datasets_pretraites"
os.makedirs(PRETRAINED_DIR, exist_ok=True)
os.makedirs(os.path.join(PRETRAINED_DIR, "with_outliers"), exist_ok=True)
os.makedirs(os.path.join(PRETRAINED_DIR, "without_outliers"), exist_ok=True)

def encode_dataset(dataset, target_col='price_usd', test_size=0.2):
    """
    Prépare le dataset pour l'entraînement
    Retourne X_train, X_test, y_train, y_test, ET aussi les dataframes avec la target conservée
    """
    # Séparer features et target
    if target_col in dataset.columns:
        y = dataset[target_col]
        X = dataset.drop(columns=[target_col])
    else:
        # Si la target n'existe pas (dataset déjà encodé sans target?), essayer log_price
        if 'log_price' in dataset.columns:
            y = dataset['log_price']
            X = dataset.drop(columns=['log_price'])
        else:
            raise ValueError(f"La colonne cible '{target_col}' n'existe pas dans le dataset")
    
    # Split AVANT tout preprocessing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    
    # Sauvegarder les dataframes avec la target pour l'entraînement
    # On recrée les dataframes complets avec la target
    train_df = X_train.copy()
    train_df[target_col] = y_train
    
    test_df = X_test.copy()
    test_df[target_col] = y_test
    
    # Imputation engine_capacity sur train et test
    ec_mean = X_train["engine_capacity"].mean()
    X_train["engine_capacity"] = X_train["engine_capacity"].fillna(ec_mean)
    X_test["engine_capacity"] = X_test["engine_capacity"].fillna(ec_mean)
    
    # Log-transform de la cible pour l'encodage (optionnel, gardé pour TargetEncoder)
    y_train_log = np.log1p(y_train)
    y_test_log = np.log1p(y_test)
    
    # Target Encoding
    te_cols = ['manufacturer_name', 'model_name', 'color', 'body_type']
    te = TargetEncoder(cols=te_cols, smoothing=10)
    X_train_te = te.fit_transform(X_train, y_train_log)
    X_test_te = te.transform(X_test)
    
    # One-Hot Encoding
    ohe_cols = ['transmission', 'engine_fuel', 'engine_type', 'state', 'drivetrain']
    ohe = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
    ohe.fit(X_train_te[ohe_cols])
    
    ohe_train = pd.DataFrame(
        ohe.transform(X_train_te[ohe_cols]),
        columns=ohe.get_feature_names_out(ohe_cols),
        index=X_train_te.index
    )
    ohe_test = pd.DataFrame(
        ohe.transform(X_test_te[ohe_cols]),
        columns=ohe.get_feature_names_out(ohe_cols),
        index=X_test_te.index
    )
    
    X_train_te = X_train_te.drop(columns=ohe_cols)
    X_test_te = X_test_te.drop(columns=ohe_cols)
    
    X_train_final = pd.concat([X_train_te, ohe_train], axis=1)
    X_test_final = pd.concat([X_test_te, ohe_test], axis=1)
    
    # Recréer les dataframes finaux avec la target
    train_final_df = X_train_final.copy()
    train_final_df[target_col] = y_train.values
    
    test_final_df = X_test_final.copy()
    test_final_df[target_col] = y_test.values
    
    return X_train_final, X_test_final, y_train, y_test, train_final_df, test_final_df

# ============================================
# API pour récupérer les datasets prétraités
# ============================================

@router.get("/visualization/pretrained/with_outliers")
async def get_pretrained_with_outliers():
    """Retourne la liste des datasets prétraités avec outliers"""
    datasets = []
    target_dir = os.path.join(PRETRAINED_DIR, "with_outliers")
    for filename in os.listdir(target_dir):
        if filename.endswith('.csv'):
            filepath = os.path.join(target_dir, filename)
            df = pd.read_csv(filepath)
            datasets.append({
                "id": filename.replace('.csv', ''),
                "name": filename.replace('.csv', ''),
                "filename": filename,
                "rows": int(len(df)),
                "columns": int(len(df.columns)),
                "type": "pretrained_with_outliers"
            })
    return datasets

@router.get("/visualization/pretrained/without_outliers")
async def get_pretrained_without_outliers():
    """Retourne la liste des datasets prétraités sans outliers"""
    datasets = []
    target_dir = os.path.join(PRETRAINED_DIR, "without_outliers")
    for filename in os.listdir(target_dir):
        if filename.endswith('.csv'):
            filepath = os.path.join(target_dir, filename)
            df = pd.read_csv(filepath)
            datasets.append({
                "id": filename.replace('.csv', ''),
                "name": filename.replace('.csv', ''),
                "filename": filename,
                "rows": int(len(df)),
                "columns": int(len(df.columns)),
                "type": "pretrained_without_outliers"
            })
    return datasets

# ============================================
# API pour l'encodage et sauvegarde
# ============================================

@router.post("/visualization/encode")
async def encode_and_save(data: dict):
    """Encode un dataset et le sauvegarde - GARDE la colonne target"""
    print("=" * 50)
    print("Début de encode_and_save")
    
    dataset_id = data.get("dataset_id")
    dataset_type = data.get("dataset_type", "with_outliers")
    split_ratio = data.get("split_ratio", 20)
    save_name = data.get("save_name", "pretrained")
    target_col = data.get("target_col", "price_usd")

    target_dir = WITH_OUTLIERS_DIR if dataset_type == "with_outliers" else WITHOUT_OUTLIERS_DIR
    
    filename = None
    for f in os.listdir(target_dir):
        if dataset_id in f and f.endswith('.csv'):
            filename = f
            break
    
    if not filename:
        raise HTTPException(404, "Dataset non trouvé")
    
    filepath = os.path.join(target_dir, filename)
    df = pd.read_csv(filepath)
    
    test_size = split_ratio / 100
    
    # Vérifier si la colonne target existe
    if target_col not in df.columns:
        if 'log_price' in df.columns:
            target_col = 'log_price'
        else:
            raise HTTPException(400, f"La colonne cible '{target_col}' n'existe pas dans le dataset")
    
    X_train, X_test, y_train, y_test, train_final_df, test_final_df = encode_dataset(df, target_col=target_col, test_size=test_size)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if dataset_type == "with_outliers":
        dest_dir = os.path.join(PRETRAINED_DIR, "with_outliers")
    else:
        dest_dir = os.path.join(PRETRAINED_DIR, "without_outliers")
    
    os.makedirs(dest_dir, exist_ok=True)
    
    train_filename = f"{save_name}_train_{timestamp}.csv"
    test_filename = f"{save_name}_test_{timestamp}.csv"
    
    train_final_df.to_csv(os.path.join(dest_dir, train_filename), index=False)
    test_final_df.to_csv(os.path.join(dest_dir, test_filename), index=False)
    
    print(f"Train shape avec target: {train_final_df.shape}")
    print(f"Test shape avec target: {test_final_df.shape}")
    print(f"Target column conservée: {target_col}")
    
    return {
        "message": "Dataset encodé avec succès",
        "dataset_type": dataset_type,
        "target_column": target_col,
        "train_shape": [int(train_final_df.shape[0]), int(train_final_df.shape[1])],
        "test_shape": [int(test_final_df.shape[0]), int(test_final_df.shape[1])],
        "saved_files": {
            "train": train_filename,
            "test": test_filename,
            "folder": dest_dir
        }
    }

# ============================================
# API pour les top features corrélées
# ============================================

@router.post("/visualization/generate/top_features")
async def generate_top_features(data: dict):
    """Calcule les top features corrélées - pour les datasets source (with_outliers/without_outliers)"""
    print("=" * 60)
    print(">>> ROUTE /visualization/generate/top_features APPELEE !!!")
    print(f"Data reçue: {data}")
    
    dataset_id = data.get("dataset_id")
    dataset_type = data.get("dataset_type", "with_outliers")
    target_col = data.get("target_col", "price_usd")
    
    # Déterminer le dossier source
    if dataset_type == "with_outliers":
        source_dir = WITH_OUTLIERS_DIR
    elif dataset_type == "without_outliers":
        source_dir = WITHOUT_OUTLIERS_DIR
    elif dataset_type == "pretrained_with_outliers":
        source_dir = os.path.join(PRETRAINED_DIR, "with_outliers")
    elif dataset_type == "pretrained_without_outliers":
        source_dir = os.path.join(PRETRAINED_DIR, "without_outliers")
    else:
        source_dir = WITH_OUTLIERS_DIR
    
    print(f"Source directory: {source_dir}")
    
    # Trouver le fichier qui correspond à l'ID
    filename = None
    for f in os.listdir(source_dir):
        if dataset_id in f and f.endswith('.csv'):
            filename = f
            break
    
    if not filename:
        raise HTTPException(404, f"Fichier non trouvé pour id: {dataset_id} dans {source_dir}")
    
    filepath = os.path.join(source_dir, filename)
    df = pd.read_csv(filepath)
    
    print(f"Fichier trouvé: {filename}")
    print(f"Dataset chargé: {df.shape}")
    print(f"Colonnes disponibles: {df.columns.tolist()[:10]}...")
    
    # Déterminer la colonne cible
    actual_target = target_col
    if actual_target not in df.columns:
        if 'price_usd' in df.columns:
            actual_target = 'price_usd'
        elif 'log_price' in df.columns:
            actual_target = 'log_price'
        else:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                actual_target = numeric_cols[0]
            else:
                return {
                    "dataset_name": dataset_id,
                    "target_column": target_col,
                    "total_rows": int(len(df)),
                    "total_columns": int(len(df.columns)),
                    "top_correlations": [],
                    "message": "Aucune colonne numérique trouvée"
                }
    
    print(f"Target column utilisée: {actual_target}")
    
    # Calculer les corrélations avec la target
    correlations = []
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    for col in numeric_cols:
        if col != actual_target:
            try:
                corr_val = df[col].corr(df[actual_target])
                if not pd.isna(corr_val):
                    correlations.append([str(col), float(corr_val)])
            except Exception as e:
                print(f"Erreur pour {col}: {e}")
                continue
    
    # Trier par valeur absolue (du plus fort au plus faible)
    correlations.sort(key=lambda x: abs(x[1]), reverse=True)
    
    print(f"Top 5 corrélations avec {actual_target}: {correlations[:5]}")
    
    # Construire la réponse
    response = {
        "dataset_name": dataset_id,
        "target_column": actual_target,
        "total_rows": int(len(df)),
        "total_columns": int(len(df.columns)),
        "top_correlations": correlations[:20]
    }
    
    # Ajouter les shapes si c'est un dataset prétraité
    if dataset_type.startswith("pretrained"):
        # Chercher le fichier test correspondant
        test_filename = None
        for f in os.listdir(source_dir):
            if dataset_id in f and 'test' in f and f.endswith('.csv'):
                test_filename = f
                break
        if test_filename:
            test_path = os.path.join(source_dir, test_filename)
            df_test = pd.read_csv(test_path)
            response["train_shape"] = [int(df.shape[0]), int(df.shape[1])]
            response["test_shape"] = [int(df_test.shape[0]), int(df_test.shape[1])]
    
    return response

# ============================================
# API pour les visualisations
# ============================================

@router.post("/visualization/generate/histograms")
async def generate_histograms(data: dict):
    """Génère des histogrammes"""
    dataset_id = data.get("dataset_id")
    dataset_type = data.get("dataset_type", "with_outliers")
    
    # Déterminer le dossier source et trouver le fichier
    if dataset_type.startswith("pretrained"):
        source_dir = os.path.join(PRETRAINED_DIR, dataset_type.replace("pretrained_", ""))
        filename = None
        for f in os.listdir(source_dir):
            if dataset_id in f and 'train' in f and f.endswith('.csv'):
                filename = f
                break
        if not filename:
            raise HTTPException(404, "Dataset non trouvé")
        filepath = os.path.join(source_dir, filename)
    else:
        if dataset_type == "with_outliers":
            source_dir = WITH_OUTLIERS_DIR
        else:
            source_dir = WITHOUT_OUTLIERS_DIR
        
        filename = None
        for f in os.listdir(source_dir):
            if dataset_id in f and f.endswith('.csv'):
                filename = f
                break
        if not filename:
            raise HTTPException(404, "Dataset non trouvé")
        filepath = os.path.join(source_dir, filename)
    
    df = pd.read_csv(filepath)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    numeric_cols = df.select_dtypes(include=[np.number]).columns[:4]
    
    for i, col in enumerate(numeric_cols):
        row, col_idx = i // 2, i % 2
        axes[row, col_idx].hist(df[col].dropna(), bins=50, color='#3b82f6', alpha=0.7, edgecolor='white')
        axes[row, col_idx].set_title(f'Distribution de {col}', color='white')
        axes[row, col_idx].set_xlabel(col, color='#94a3b8')
        axes[row, col_idx].set_ylabel('Fréquence', color='#94a3b8')
        axes[row, col_idx].tick_params(colors='#94a3b8')
        axes[row, col_idx].set_facecolor('#1e293b')
    
    fig.patch.set_facecolor('#0f172a')
    plt.tight_layout()
    
    buffer = BytesIO()
    plt.savefig(buffer, format='png', facecolor='#0f172a', edgecolor='none')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close()
    
    return {"image": f"data:image/png;base64,{image_base64}"}

@router.post("/visualization/generate/boxplots")
async def generate_boxplots(data: dict):
    """Génère des box plots"""
    dataset_id = data.get("dataset_id")
    dataset_type = data.get("dataset_type", "with_outliers")
    
    # Déterminer le dossier source et trouver le fichier
    if dataset_type.startswith("pretrained"):
        source_dir = os.path.join(PRETRAINED_DIR, dataset_type.replace("pretrained_", ""))
        filename = None
        for f in os.listdir(source_dir):
            if dataset_id in f and 'train' in f and f.endswith('.csv'):
                filename = f
                break
        if not filename:
            raise HTTPException(404, "Dataset non trouvé")
        filepath = os.path.join(source_dir, filename)
    else:
        if dataset_type == "with_outliers":
            source_dir = WITH_OUTLIERS_DIR
        else:
            source_dir = WITHOUT_OUTLIERS_DIR
        
        filename = None
        for f in os.listdir(source_dir):
            if dataset_id in f and f.endswith('.csv'):
                filename = f
                break
        if not filename:
            raise HTTPException(404, "Dataset non trouvé")
        filepath = os.path.join(source_dir, filename)
    
    df = pd.read_csv(filepath)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    numeric_cols = df.select_dtypes(include=[np.number]).columns[:4]
    
    for i, col in enumerate(numeric_cols):
        row, col_idx = i // 2, i % 2
        axes[row, col_idx].boxplot(df[col].dropna(), patch_artist=True,
                                    boxprops=dict(facecolor='#3b82f6', color='#3b82f6'),
                                    whiskerprops=dict(color='#94a3b8'),
                                    capprops=dict(color='#94a3b8'),
                                    medianprops=dict(color='#10b981'))
        axes[row, col_idx].set_title(f'Box plot de {col}', color='white')
        axes[row, col_idx].set_ylabel(col, color='#94a3b8')
        axes[row, col_idx].tick_params(colors='#94a3b8')
        axes[row, col_idx].set_facecolor('#1e293b')
    
    fig.patch.set_facecolor('#0f172a')
    plt.tight_layout()
    
    buffer = BytesIO()
    plt.savefig(buffer, format='png', facecolor='#0f172a', edgecolor='none')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close()
    
    return {"image": f"data:image/png;base64,{image_base64}"}

@router.post("/visualization/generate/correlation")
async def generate_correlation_matrix(data: dict):
    """Génère la matrice de corrélation"""
    dataset_id = data.get("dataset_id")
    dataset_type = data.get("dataset_type", "with_outliers")
    
    # Déterminer le dossier source et trouver le fichier
    if dataset_type.startswith("pretrained"):
        source_dir = os.path.join(PRETRAINED_DIR, dataset_type.replace("pretrained_", ""))
        train_file = None
        test_file = None
        for f in os.listdir(source_dir):
            if dataset_id in f and 'train' in f and f.endswith('.csv'):
                train_file = f
            elif dataset_id in f and 'test' in f and f.endswith('.csv'):
                test_file = f
        if not train_file:
            raise HTTPException(404, "Dataset non trouvé")
        
        df_train = pd.read_csv(os.path.join(source_dir, train_file))
        if test_file:
            df_test = pd.read_csv(os.path.join(source_dir, test_file))
            df = pd.concat([df_train, df_test], axis=0, ignore_index=True)
        else:
            df = df_train
    else:
        if dataset_type == "with_outliers":
            source_dir = WITH_OUTLIERS_DIR
        else:
            source_dir = WITHOUT_OUTLIERS_DIR
        
        filename = None
        for f in os.listdir(source_dir):
            if dataset_id in f and f.endswith('.csv'):
                filename = f
                break
        if not filename:
            raise HTTPException(404, "Dataset non trouvé")
        filepath = os.path.join(source_dir, filename)
        df = pd.read_csv(filepath)
    
    numeric_df = df.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr()
    
    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=False, cmap='RdBu_r', 
                center=0, square=True, linewidths=0.5, 
                cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title('Matrice de corrélation', color='white', fontsize=14)
    ax.tick_params(colors='#94a3b8', rotation=45)
    fig.patch.set_facecolor('#0f172a')
    ax.set_facecolor('#1e293b')
    
    plt.tight_layout()
    
    buffer = BytesIO()
    plt.savefig(buffer, format='png', facecolor='#0f172a', edgecolor='none')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close()
    
    return {"image": f"data:image/png;base64,{image_base64}"}