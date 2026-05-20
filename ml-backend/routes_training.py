# ml-backend/routes_training.py
from fastapi import APIRouter, HTTPException
import pandas as pd
import numpy as np
import os
import mlflow
import mlflow.sklearn
from datetime import datetime
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
import optuna
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import time
import psutil
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import cross_val_score

router = APIRouter()

# Dossiers
PRETRAINED_DIR = "datasets_pretraites"
IMAGES_DIR = "images"
os.makedirs(PRETRAINED_DIR, exist_ok=True)
os.makedirs(os.path.join(PRETRAINED_DIR, "with_outliers"), exist_ok=True)
os.makedirs(os.path.join(PRETRAINED_DIR, "without_outliers"), exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)

# Configuration MLflow
MLFLOW_TRACKING_URI = "mlruns"
os.makedirs(MLFLOW_TRACKING_URI, exist_ok=True)
mlflow.set_tracking_uri(f"file:{os.path.abspath(MLFLOW_TRACKING_URI)}")

# Nom de l'expérimentation
EXPERIMENT_NAME = "car_price_prediction_all_algorithms"

# Créer ou récupérer l'expérimentation
try:
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        experiment_id = mlflow.create_experiment(EXPERIMENT_NAME)
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(EXPERIMENT_NAME)
    print(f"✅ MLflow experiment '{EXPERIMENT_NAME}' ready (ID: {experiment_id})")
except Exception as e:
    print(f"⚠️ Erreur MLflow: {e}")
    experiment_id = "0"

# Modèles disponibles
AVAILABLE_MODELS = {
    "random_forest": {
        "name": "Random Forest",
        "class": RandomForestRegressor,
        "params": {
            "n_estimators": {"min": 50, "max": 300, "default": 100, "step": 10, "type": "int"},
            "max_depth": {"min": 5, "max": 30, "default": 15, "step": 1, "type": "int"},
            "min_samples_split": {"min": 2, "max": 20, "default": 2, "step": 1, "type": "int"},
            "min_samples_leaf": {"min": 1, "max": 10, "default": 1, "step": 1, "type": "int"}
        }
    },
    "xgboost": {
        "name": "XGBoost",
        "class": XGBRegressor,
        "params": {
            "n_estimators": {"min": 50, "max": 300, "default": 100, "step": 10, "type": "int"},
            "max_depth": {"min": 3, "max": 15, "default": 6, "step": 1, "type": "int"},
            "learning_rate": {"min": 0.01, "max": 0.3, "default": 0.1, "step": 0.01, "type": "float"},
            "subsample": {"min": 0.5, "max": 1.0, "default": 0.8, "step": 0.05, "type": "float"}
        }
    },
    "gradient_boosting": {
        "name": "Gradient Boosting",
        "class": GradientBoostingRegressor,
        "params": {
            "n_estimators": {"min": 50, "max": 300, "default": 100, "step": 10, "type": "int"},
            "max_depth": {"min": 3, "max": 10, "default": 5, "step": 1, "type": "int"},
            "learning_rate": {"min": 0.01, "max": 0.3, "default": 0.1, "step": 0.01, "type": "float"}
        }
    },
    "adaboost": {
        "name": "AdaBoost",
        "class": AdaBoostRegressor,
        "params": {
            "n_estimators": {"min": 50, "max": 300, "default": 100, "step": 10, "type": "int"},
            "learning_rate": {"min": 0.01, "max": 2.0, "default": 1.0, "step": 0.1, "type": "float"}
        }
    },
    "decision_tree": {
        "name": "Decision Tree",
        "class": DecisionTreeRegressor,
        "params": {
            "max_depth": {"min": 3, "max": 20, "default": 10, "step": 1, "type": "int"},
            "min_samples_split": {"min": 2, "max": 20, "default": 2, "step": 1, "type": "int"},
            "min_samples_leaf": {"min": 1, "max": 10, "default": 1, "step": 1, "type": "int"}
        }
    },
    "linear_regression": {
        "name": "Linear Regression",
        "class": LinearRegression,
        "params": {
            "fit_intercept": {"type": "bool", "default": True}
        }
    },
    "svr": {
        "name": "SVR",
        "class": SVR,
        "params": {
            "C": {"min": 0.1, "max": 10, "default": 1.0, "step": 0.5, "type": "float"},
            "epsilon": {"min": 0.01, "max": 0.5, "default": 0.1, "step": 0.01, "type": "float"}
        }
    }
}

def convert_param_value(key, value, param_config):
    """Convertit la valeur du paramètre au bon type"""
    param_type = param_config.get("type", "float")
    if param_type == "int":
        return int(float(value))
    elif param_type == "bool":
        if isinstance(value, bool):
            return value
        return str(value).lower() in ["true", "1", "yes"]
    else:
        return float(value)

def get_system_metrics():
    return {
        "cpu_percent": psutil.cpu_percent(),
        "memory_percent": psutil.virtual_memory().percent
    }

def calculate_metrics(y_true, y_pred):
    """Calcule les métriques de régression"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    if len(y_true) == 0 or len(y_pred) == 0:
        return {
            "r2": 0.0,
            "mse": 0.0,
            "rmse": 0.0,
            "mae": 0.0,
            "bias": 0.0
        }
    
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mse": float(mean_squared_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "bias": float(np.mean(y_pred - y_true))
    }

def get_dataset_short_name(dataset_id):
    """Extrait un nom court du dataset pour les noms de fichiers"""
    name = dataset_id.replace("_train", "").replace("_test", "").replace("_with_outliers", "").replace("_without_outliers", "")
    if len(name) > 30:
        name = name[:30]
    return name

@router.get("/training/datasets")
async def get_training_datasets():
    """Retourne la liste des datasets prétraités disponibles"""
    datasets = []
    
    with_dir = os.path.join(PRETRAINED_DIR, "with_outliers")
    for f in os.listdir(with_dir):
        if 'train' in f and f.endswith('.csv'):
            filepath = os.path.join(with_dir, f)
            df = pd.read_csv(filepath)
            datasets.append({
                "id": f.replace('.csv', ''),
                "name": f.replace('_train_', ' ').replace('.csv', ''),
                "type": "with_outliers",
                "rows": len(df),
                "columns": len(df.columns),
                "is_train": True,
                "file": f
            })
    
    without_dir = os.path.join(PRETRAINED_DIR, "without_outliers")
    for f in os.listdir(without_dir):
        if 'train' in f and f.endswith('.csv'):
            filepath = os.path.join(without_dir, f)
            df = pd.read_csv(filepath)
            datasets.append({
                "id": f.replace('.csv', ''),
                "name": f.replace('_train_', ' ').replace('.csv', ''),
                "type": "without_outliers",
                "rows": len(df),
                "columns": len(df.columns),
                "is_train": True,
                "file": f
            })
    
    return datasets

@router.post("/training/train")
async def train_model(data: dict):
    """Entraîne un modèle et génère des analyses"""
    print("=" * 60)
    print("🚀 DÉBUT DE L'ENTRAÎNEMENT")
    print("=" * 60)
    
    dataset_id = data.get("dataset_id")
    dataset_type = data.get("dataset_type")
    model_id = data.get("model_id")
    params = data.get("params", {})
    use_top_features = data.get("use_top_features", False)
    n_top_features = data.get("n_top_features", 15)
    target_column = data.get("target_column", "price_usd")
    run_name = data.get("run_name", f"{model_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    
    print(f"📋 Dataset ID: {dataset_id}")
    print(f"📋 Dataset Type: {dataset_type}")
    print(f"📋 Model ID: {model_id}")
    print(f"📋 Target Column: {target_column}")
    
    # Charger le dataset
    if dataset_type == "with_outliers":
        source_dir = os.path.join(PRETRAINED_DIR, "with_outliers")
    else:
        source_dir = os.path.join(PRETRAINED_DIR, "without_outliers")
    
    train_file = None
    test_file = None
    
    for f in os.listdir(source_dir):
        if dataset_id in f:
            if 'train' in f:
                train_file = f
            elif 'test' in f:
                test_file = f
    
    if not train_file:
        raise HTTPException(404, "Train dataset non trouvé")
    
    train_path = os.path.join(source_dir, train_file)
    df_train = pd.read_csv(train_path)
    
    # Charger le test set s'il existe
    df_test = None
    if test_file:
        test_path = os.path.join(source_dir, test_file)
        df_test = pd.read_csv(test_path)
    
    # Concaténer train et test pour avoir le dataset COMPLET
    if df_test is not None:
        df_full = pd.concat([df_train, df_test], axis=0, ignore_index=True)
        print(f"📊 Dataset complet (train+test): {df_full.shape}")
    else:
        df_full = df_train.copy()
        print(f"📊 Dataset complet: {df_full.shape}")
    
    # Vérifier que la colonne cible existe
    if target_column not in df_full.columns:
        raise HTTPException(400, f"La colonne cible '{target_column}' n'existe pas")
    
    # Supprimer l'autre colonne cible
    other_target = 'log_price' if target_column == 'price_usd' else 'price_usd'
    if other_target in df_full.columns:
        df_full = df_full.drop(columns=[other_target])
        print(f"✅ Colonne '{other_target}' supprimée")
    
    y_full = df_full[target_column]
    X_full = df_full.drop(columns=[target_column])
    
    print(f"📊 X_full shape: {X_full.shape}")
    print(f"📊 y_full shape: {y_full.shape}")
    
    # Option: utiliser seulement les top features
    top_features = []
    if use_top_features and n_top_features > 0:
        numeric_cols = X_full.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            corr_with_target = X_full[numeric_cols].corrwith(y_full).abs().sort_values(ascending=False)
            top_features = corr_with_target.head(n_top_features).index.tolist()
            X_full = X_full[top_features]
            print(f"⭐ Top features utilisées: {len(top_features)}")
    
    # Préparer les données d'entraînement
    if df_test is not None:
        df_train_sep = pd.read_csv(train_path)
        if other_target in df_train_sep.columns:
            df_train_sep = df_train_sep.drop(columns=[other_target])
        y_train_sep = df_train_sep[target_column]
        X_train_sep = df_train_sep.drop(columns=[target_column])
        
        df_test_sep = pd.read_csv(test_path)
        if other_target in df_test_sep.columns:
            df_test_sep = df_test_sep.drop(columns=[other_target])
        y_test_sep = df_test_sep[target_column]
        X_test_sep = df_test_sep.drop(columns=[target_column])
        
        if use_top_features and n_top_features > 0 and top_features:
            X_train_sep = X_train_sep[top_features]
            X_test_sep = X_test_sep[top_features]
    else:
        from sklearn.model_selection import train_test_split
        X_train_sep, X_test_sep, y_train_sep, y_test_sep = train_test_split(
            X_full, y_full, test_size=0.2, random_state=42
        )
    
    print(f"📊 Train shape: {X_train_sep.shape}")
    print(f"📊 Test shape: {X_test_sep.shape if X_test_sep is not None else 'None'}")
    
    # Créer le modèle
    model_class = AVAILABLE_MODELS[model_id]["class"]
    model_params_config = AVAILABLE_MODELS[model_id]["params"]
    
    model_params = {}
    for key, value in params.items():
        if key in model_params_config:
            model_params[key] = convert_param_value(key, value, model_params_config[key])
        else:
            model_params[key] = value
    
    print(f"⚙️ Modèle: {model_id}")
    print(f"⚙️ Paramètres: {model_params}")
    
    model = model_class(**model_params)
    
    # Entraînement avec MLflow
    with mlflow.start_run(run_name=run_name, experiment_id=experiment_id):
        # Log des paramètres
        for key, value in model_params.items():
            mlflow.log_param(key, value)
        
        mlflow.log_param("model_id", model_id)
        mlflow.log_param("dataset_type", dataset_type)
        mlflow.log_param("target_column", target_column)
        mlflow.log_param("use_top_features", use_top_features)
        if use_top_features:
            mlflow.log_param("n_top_features", n_top_features)
            if top_features:
                mlflow.log_param("top_features", ",".join(top_features[:20]))
        
        # Métriques système avant
        sys_before = get_system_metrics()
        mlflow.log_metrics({f"system_before_{k}": v for k, v in sys_before.items()})
        
        # Entraînement
        print("🏋️ Entraînement du modèle...")
        start_time = time.time()
        model.fit(X_train_sep, y_train_sep)
        training_time = time.time() - start_time
        mlflow.log_metric("training_time", training_time)
        print(f"✅ Entraînement terminé en {training_time:.2f}s")
        
        # Métriques système après
        sys_after = get_system_metrics()
        mlflow.log_metrics({f"system_after_{k}": v for k, v in sys_after.items()})
        
        # ============================================
        # MÉTRIQUES UNIQUEMENT SUR LE TEST SET
        # ============================================
        if X_test_sep is not None:
            y_test_pred = model.predict(X_test_sep)
            test_metrics = calculate_metrics(y_test_sep, y_test_pred)
            
            # Log UNIQUEMENT les métriques du test set
            mlflow.log_metrics({
                "r2": test_metrics['r2'],
                "mse": test_metrics['mse'],
                "rmse": test_metrics['rmse'],
                "mae": test_metrics['mae'],
                "bias": test_metrics['bias']
            })
            print(f"\n📊 MÉTRIQUES SUR LE TEST SET:")
            print(f"   R²: {test_metrics['r2']:.4f}")
            print(f"   MSE: {test_metrics['mse']:.2f}")
            print(f"   RMSE: {test_metrics['rmse']:.2f}")
            print(f"   MAE: {test_metrics['mae']:.2f}")
            print(f"   Bias: {test_metrics['bias']:.4f}")
        else:
            # Pas de test set, utiliser la validation croisée
            cv_scores = cross_val_score(model, X_train_sep, y_train_sep, cv=5, scoring='r2')
            mlflow.log_metric("cv_r2_mean", cv_scores.mean())
            mlflow.log_metric("cv_r2_std", cv_scores.std())
            print(f"\n📊 VALIDATION CROISÉE (5 folds):")
            print(f"   R² moyen: {cv_scores.mean():.4f}")
            print(f"   R² std: {cv_scores.std():.4f}")
            test_metrics = None
        
        # ============================================
        # ANALYSES SUR LE DATASET COMPLET
        # ============================================
        print("\n📊 Génération des analyses sur le dataset COMPLET...")
        
        y_full_pred = model.predict(X_full)
        dataset_short_name = get_dataset_short_name(dataset_id)
        
        # Distribution des résidus
        print("   → Distribution des résidus...")
        try:
            fig1, ax1 = plt.subplots(figsize=(10, 6))
            residuals_full = y_full - y_full_pred
            ax1.hist(residuals_full, bins=50, color='#3b82f6', alpha=0.7, edgecolor='white')
            ax1.axvline(x=0, color='red', linestyle='--', linewidth=2)
            ax1.set_xlabel('Résidus')
            ax1.set_ylabel('Fréquence')
            ax1.set_title(f'Distribution des résidus - {dataset_short_name}')
            ax1.set_facecolor('#1e293b')
            fig1.patch.set_facecolor('#0f172a')
            plt.tight_layout()
            
            filename = os.path.join(IMAGES_DIR, f"residuals_distribution_{dataset_short_name}_{model_id}.png")
            plt.savefig(filename)
            mlflow.log_artifact(filename)
            plt.close()
            print(f"   ✅ {filename} sauvegardé")
        except Exception as e:
            print(f"   ❌ Erreur: {e}")
        
        # Prédictions vs Résidus
        print("   → Prédictions vs Résidus...")
        try:
            fig2, ax2 = plt.subplots(figsize=(10, 6))
            residuals_full = y_full - y_full_pred
            ax2.scatter(y_full_pred, residuals_full, alpha=0.5, color='#3b82f6')
            ax2.axhline(y=0, color='red', linestyle='--', linewidth=2)
            ax2.set_xlabel('Prédictions')
            ax2.set_ylabel('Résidus')
            ax2.set_title(f'Prédictions vs Résidus - {dataset_short_name}')
            ax2.set_facecolor('#1e293b')
            fig2.patch.set_facecolor('#0f172a')
            plt.tight_layout()
            
            filename = os.path.join(IMAGES_DIR, f"predictions_vs_residuals_{dataset_short_name}_{model_id}.png")
            plt.savefig(filename)
            mlflow.log_artifact(filename)
            plt.close()
            print(f"   ✅ {filename} sauvegardé")
        except Exception as e:
            print(f"   ❌ Erreur: {e}")
        
        # Prédictions vs Valeurs réelles
        print("   → Prédictions vs Valeurs réelles...")
        try:
            fig3, ax3 = plt.subplots(figsize=(10, 6))
            ax3.scatter(y_full, y_full_pred, alpha=0.5, color='#3b82f6')
            ax3.plot([y_full.min(), y_full.max()], [y_full.min(), y_full.max()], 'r--', linewidth=2, label='Prédiction parfaite')
            ax3.set_xlabel('Valeurs réelles')
            ax3.set_ylabel('Prédictions')
            ax3.set_title(f'Prédictions vs Valeurs réelles - {dataset_short_name}')
            ax3.legend()
            ax3.set_facecolor('#1e293b')
            fig3.patch.set_facecolor('#0f172a')
            plt.tight_layout()
            
            filename = os.path.join(IMAGES_DIR, f"predictions_vs_actual_{dataset_short_name}_{model_id}.png")
            plt.savefig(filename)
            mlflow.log_artifact(filename)
            plt.close()
            print(f"   ✅ {filename} sauvegardé")
        except Exception as e:
            print(f"   ❌ Erreur: {e}")
        
        # Matrice de confusion approximée
        print("   → Matrice de confusion approximée...")
        try:
            n_bins = 5
            y_full_binned = pd.qcut(y_full, q=n_bins, labels=False, duplicates='drop')
            y_full_pred_binned = pd.qcut(y_full_pred, q=n_bins, labels=False, duplicates='drop')
            
            if len(y_full_binned) != len(y_full_pred_binned):
                min_len = min(len(y_full_binned), len(y_full_pred_binned))
                y_full_binned = y_full_binned[:min_len]
                y_full_pred_binned = y_full_pred_binned[:min_len]
            
            cm = confusion_matrix(y_full_binned, y_full_pred_binned)
            
            fig4, ax4 = plt.subplots(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax4)
            ax4.set_xlabel('Prédictions (catégories de prix)')
            ax4.set_ylabel('Vérités terrain (catégories de prix)')
            ax4.set_title(f'Matrice de confusion - {dataset_short_name}')
            ax4.set_facecolor('#1e293b')
            fig4.patch.set_facecolor('#0f172a')
            plt.tight_layout()
            
            filename = os.path.join(IMAGES_DIR, f"confusion_matrix_{dataset_short_name}_{model_id}.png")
            plt.savefig(filename)
            mlflow.log_artifact(filename)
            plt.close()
            print(f"   ✅ {filename} sauvegardé")
        except Exception as e:
            print(f"   ❌ Erreur: {e}")
        
        # Rapport complet
        print("📄 Génération du rapport complet...")
        try:
            report_filename = os.path.join(IMAGES_DIR, f"training_report_{dataset_short_name}_{model_id}.txt")
            with open(report_filename, 'w') as f:
                f.write("=" * 70 + "\n")
                f.write("RAPPORT D'ENTRAÎNEMENT\n")
                f.write("=" * 70 + "\n\n")
                
                f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Modèle: {model_id}\n")
                f.write(f"Target: {target_column}\n")
                f.write(f"Dataset: {dataset_short_name}\n\n")
                
                f.write("⚙️ HYPERPARAMÈTRES\n")
                f.write("-" * 40 + "\n")
                for key, value in model_params.items():
                    f.write(f"  {key}: {value}\n")
                f.write("\n")
                
                if test_metrics:
                    f.write("📈 MÉTRIQUES (TEST SET)\n")
                    f.write("-" * 40 + "\n")
                    f.write(f"  R²: {test_metrics['r2']:.4f}\n")
                    f.write(f"  MSE: {test_metrics['mse']:.2f}\n")
                    f.write(f"  RMSE: {test_metrics['rmse']:.2f}\n")
                    f.write(f"  MAE: {test_metrics['mae']:.2f}\n")
                    f.write(f"  Bias: {test_metrics['bias']:.4f}\n\n")
                
                f.write(f"⏱️ Temps d'entraînement: {training_time:.2f}s\n")
                f.write(f"💻 CPU: {sys_after['cpu_percent']}%\n")
                f.write(f"💾 RAM: {sys_after['memory_percent']}%\n")
            
            mlflow.log_artifact(report_filename)
            print(f"   ✅ {report_filename} sauvegardé")
        except Exception as e:
            print(f"   ❌ Erreur: {e}")
        
        # Sauvegarde du modèle
        print("💾 Sauvegarde du modèle MLflow...")
        mlflow.sklearn.log_model(model, model_id)
        print(f"✅ Modèle sauvegardé sous le nom '{model_id}'")
    
    print("=" * 60)
    print("✅ ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS")
    print("=" * 60)
    
    return {
        "run_name": run_name,
        "model_id": model_id,
        "target_column": target_column,
        "test_metrics": test_metrics,
        "training_time": training_time,
        "X_train_shape": X_train_sep.shape,
        "X_test_shape": X_test_sep.shape if X_test_sep is not None else None,
        "X_full_shape": X_full.shape
    }

@router.post("/training/tune")
async def tune_model(data: dict):
    """Auto-tuning avec Optuna, GridSearch ou RandomSearch"""
    dataset_id = data.get("dataset_id")
    dataset_type = data.get("dataset_type")
    model_id = data.get("model_id")
    method = data.get("method", "optuna")
    n_trials = data.get("n_trials", 50)
    use_top_features = data.get("use_top_features", False)
    n_top_features = data.get("n_top_features", 15)
    target_column = data.get("target_column", "price_usd")
    
    print("=" * 60)
    print(f"🔧 AUTO-TUNE: {method.upper()} pour {model_id}")
    print("=" * 60)
    
    # Charger le dataset
    if dataset_type == "with_outliers":
        source_dir = os.path.join(PRETRAINED_DIR, "with_outliers")
    else:
        source_dir = os.path.join(PRETRAINED_DIR, "without_outliers")
    
    train_file = None
    for f in os.listdir(source_dir):
        if dataset_id in f and 'train' in f and f.endswith('.csv'):
            train_file = f
            break
    
    if not train_file:
        raise HTTPException(404, "Train dataset non trouvé")
    
    train_path = os.path.join(source_dir, train_file)
    df_train = pd.read_csv(train_path)
    
    if target_column not in df_train.columns:
        raise HTTPException(400, f"La colonne cible '{target_column}' n'existe pas")
    
    other_target = 'log_price' if target_column == 'price_usd' else 'price_usd'
    if other_target in df_train.columns:
        df_train = df_train.drop(columns=[other_target])
    
    y_train = df_train[target_column]
    X_train = df_train.drop(columns=[target_column])
    
    top_features = []
    if use_top_features and n_top_features > 0:
        numeric_cols = X_train.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            corr_with_target = X_train[numeric_cols].corrwith(y_train).abs().sort_values(ascending=False)
            top_features = corr_with_target.head(n_top_features).index.tolist()
            X_train = X_train[top_features]
    
    model_params_config = AVAILABLE_MODELS[model_id]["params"]
    
    if method == "optuna":
        def objective(trial):
            params = {}
            for key, config in model_params_config.items():
                if "min" in config:
                    if config.get("type") == "int":
                        params[key] = trial.suggest_int(key, config["min"], config["max"], step=int(config.get("step", 1)))
                    else:
                        params[key] = trial.suggest_float(key, config["min"], config["max"], step=config.get("step", 0.01))
                elif config.get("type") == "bool":
                    params[key] = trial.suggest_categorical(key, [True, False])
                else:
                    params[key] = config["default"]
            
            model_class = AVAILABLE_MODELS[model_id]["class"]
            model = model_class(**params)
            
            from sklearn.model_selection import cross_val_score
            scores = cross_val_score(model, X_train, y_train, cv=3, scoring='r2')
            return scores.mean()
        
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=min(n_trials, 30))
        best_params = study.best_params
        best_score = study.best_value
        
        print(f"✅ Meilleur score: {best_score:.4f}")
        print(f"✅ Meilleurs paramètres: {best_params}")
        
        return {
            "method": "optuna",
            "best_params": best_params,
            "best_score": best_score,
            "n_trials": n_trials,
            "target_column": target_column
        }
    
    elif method == "gridsearch":
        param_grid = {}
        for key, config in model_params_config.items():
            if "min" in config:
                n_steps = min(5, int((config["max"] - config["min"]) / config.get("step", 1)) + 1)
                if config.get("type") == "int":
                    param_grid[key] = np.linspace(config["min"], config["max"], n_steps).astype(int).tolist()
                else:
                    param_grid[key] = np.linspace(config["min"], config["max"], n_steps).tolist()
            elif config.get("type") == "bool":
                param_grid[key] = [True, False]
            else:
                param_grid[key] = [config["default"]]
        
        model_class = AVAILABLE_MODELS[model_id]["class"]
        model = model_class()
        
        gs = GridSearchCV(model, param_grid, cv=3, scoring='r2', n_jobs=-1)
        gs.fit(X_train, y_train)
        
        print(f"✅ Meilleur score: {gs.best_score_:.4f}")
        print(f"✅ Meilleurs paramètres: {gs.best_params_}")
        
        return {
            "method": "gridsearch",
            "best_params": gs.best_params_,
            "best_score": gs.best_score_,
            "target_column": target_column
        }
    
    else:
        param_dist = {}
        for key, config in model_params_config.items():
            if "min" in config:
                if config.get("type") == "int":
                    param_dist[key] = list(range(int(config["min"]), int(config["max"]) + 1, int(config.get("step", 1))))
                else:
                    param_dist[key] = np.linspace(config["min"], config["max"], 20).tolist()
            elif config.get("type") == "bool":
                param_dist[key] = [True, False]
            else:
                param_dist[key] = [config["default"]]
        
        model_class = AVAILABLE_MODELS[model_id]["class"]
        model = model_class()
        
        rs = RandomizedSearchCV(model, param_dist, n_iter=min(n_trials, 30), cv=3, scoring='r2', n_jobs=-1, random_state=42)
        rs.fit(X_train, y_train)
        
        print(f"✅ Meilleur score: {rs.best_score_:.4f}")
        print(f"✅ Meilleurs paramètres: {rs.best_params_}")
        
        return {
            "method": "randomsearch",
            "best_params": rs.best_params_,
            "best_score": rs.best_score_,
            "n_iter": n_trials,
            "target_column": target_column
        }

@router.post("/training/save_params")
async def save_model_params(data: dict):
    """Sauvegarde les paramètres d'un modèle"""
    model_id = data.get("model_id")
    params = data.get("params", {})
    name = data.get("name", f"{model_id}_config")
    
    config_file = os.path.join("model_configs", f"{name}.json")
    os.makedirs("model_configs", exist_ok=True)
    
    with open(config_file, "w") as f:
        json.dump({
            "model_id": model_id,
            "params": params,
            "created_at": datetime.now().isoformat()
        }, f, indent=2)
    
    return {"message": "Configuration sauvegardée", "file": config_file}

@router.get("/training/best_results")
async def get_best_results():
    """Récupère les meilleurs R² pour chaque modèle depuis MLflow"""
    from mlflow.tracking import MlflowClient
    
    best_results = {
        "random_forest": {"r2": None, "run_name": None, "timestamp": None},
        "xgboost": {"r2": None, "run_name": None, "timestamp": None},
        "gradient_boosting": {"r2": None, "run_name": None, "timestamp": None},
        "adaboost": {"r2": None, "run_name": None, "timestamp": None},
        "decision_tree": {"r2": None, "run_name": None, "timestamp": None},
        "linear_regression": {"r2": None, "run_name": None, "timestamp": None},
        "svr": {"r2": None, "run_name": None, "timestamp": None}
    }
    
    try:
        client = MlflowClient()
        experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
        
        if experiment:
            runs = client.search_runs(experiment_ids=[experiment.experiment_id])
            
            for run in runs:
                model_id = run.data.params.get("model_id")
                if model_id and model_id in best_results:
                    r2 = run.data.metrics.get("r2")
                    if r2 is not None:
                        current_best = best_results[model_id]["r2"]
                        if current_best is None or r2 > current_best:
                            best_results[model_id] = {
                                "r2": r2,
                                "run_name": run.info.run_name,
                                "timestamp": run.info.start_time
                            }
    except Exception as e:
        print(f"Erreur récupération meilleurs résultats: {e}")
    
    return {"best_results": best_results}