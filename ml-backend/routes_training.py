# ml-backend/routes_training.py (version corrigée - full data)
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

router = APIRouter()

# Dossiers
PRETRAINED_DIR = "datasets_pretraites"
os.makedirs(PRETRAINED_DIR, exist_ok=True)
os.makedirs(os.path.join(PRETRAINED_DIR, "with_outliers"), exist_ok=True)
os.makedirs(os.path.join(PRETRAINED_DIR, "without_outliers"), exist_ok=True)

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
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mse": float(mean_squared_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "bias": float(np.mean(y_pred - y_true))
    }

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
    """Entraîne un modèle et génère des analyses sur le dataset COMPLET"""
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
    
    # Préparer les données d'entraînement (pour le modèle)
    # On garde la séparation train/test pour l'évaluation du modèle
    if df_test is not None:
        # Recharger les données séparées pour l'entraînement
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
        # Split 80/20 si pas de test set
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
        print("📝 Logging des paramètres dans MLflow...")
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
        
        sys_before = get_system_metrics()
        mlflow.log_metrics({f"system_before_{k}": v for k, v in sys_before.items()})
        
        print("🏋️ Entraînement du modèle...")
        start_time = time.time()
        model.fit(X_train_sep, y_train_sep)
        training_time = time.time() - start_time
        mlflow.log_metric("training_time", training_time)
        print(f"✅ Entraînement terminé en {training_time:.2f}s")
        
        sys_after = get_system_metrics()
        mlflow.log_metrics({f"system_after_{k}": v for k, v in sys_after.items()})
        
        # Prédictions sur le TRAIN set
        y_train_pred = model.predict(X_train_sep)
        train_metrics = calculate_metrics(y_train_sep, y_train_pred)
        mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
        print(f"📊 Train R²: {train_metrics['r2']:.4f}")
        
        # Prédictions sur le TEST set
        if X_test_sep is not None:
            y_test_pred = model.predict(X_test_sep)
            test_metrics = calculate_metrics(y_test_sep, y_test_pred)
            mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
            print(f"📊 Test R²: {test_metrics['r2']:.4f}")
        else:
            test_metrics = None
            y_test_pred = None
        
        # ============================================
        # ANALYSES SUR LE DATASET COMPLET (FULL DATA)
        # ============================================
        print("\n📊 Génération des analyses sur le dataset COMPLET...")
        
        # Prédictions sur TOUTES les données (full)
        y_full_pred = model.predict(X_full)
        
        # ============================================
        # IMAGE 1: DISTRIBUTION DES RÉSIDUS (FULL DATA)
        # ============================================
        print("   → Distribution des résidus...")
        try:
            fig1, ax1 = plt.subplots(figsize=(10, 6))
            residuals_full = y_full - y_full_pred
            ax1.hist(residuals_full, bins=50, color='#3b82f6', alpha=0.7, edgecolor='white')
            ax1.axvline(x=0, color='red', linestyle='--', linewidth=2)
            ax1.set_xlabel('Résidus')
            ax1.set_ylabel('Fréquence')
            ax1.set_title(f'Distribution des résidus - Dataset complet ({len(y_full)} échantillons)')
            ax1.set_facecolor('#1e293b')
            fig1.patch.set_facecolor('#0f172a')
            plt.tight_layout()
            plt.savefig('residuals_distribution.png')
            mlflow.log_artifact('residuals_distribution.png')
            plt.close()
            print("   ✅ residuals_distribution.png sauvegardé")
        except Exception as e:
            print(f"   ❌ Erreur: {e}")
        
        # ============================================
        # IMAGE 2: PRÉDICTIONS VS RÉSIDUS (FULL DATA)
        # ============================================
        print("   → Prédictions vs Résidus...")
        try:
            fig2, ax2 = plt.subplots(figsize=(10, 6))
            residuals_full = y_full - y_full_pred
            ax2.scatter(y_full_pred, residuals_full, alpha=0.5, color='#3b82f6')
            ax2.axhline(y=0, color='red', linestyle='--', linewidth=2)
            ax2.set_xlabel('Prédictions')
            ax2.set_ylabel('Résidus')
            ax2.set_title(f'Prédictions vs Résidus - Dataset complet ({len(y_full)} échantillons)')
            ax2.set_facecolor('#1e293b')
            fig2.patch.set_facecolor('#0f172a')
            plt.tight_layout()
            plt.savefig('predictions_vs_residuals.png')
            mlflow.log_artifact('predictions_vs_residuals.png')
            plt.close()
            print("   ✅ predictions_vs_residuals.png sauvegardé")
        except Exception as e:
            print(f"   ❌ Erreur: {e}")
        
        # ============================================
        # IMAGE 3: PRÉDICTIONS VS VALEURS RÉELLES (FULL DATA)
        # ============================================
        print("   → Prédictions vs Valeurs réelles...")
        try:
            fig3, ax3 = plt.subplots(figsize=(10, 6))
            ax3.scatter(y_full, y_full_pred, alpha=0.5, color='#3b82f6')
            ax3.plot([y_full.min(), y_full.max()], [y_full.min(), y_full.max()], 'r--', linewidth=2, label='Prédiction parfaite')
            ax3.set_xlabel('Valeurs réelles')
            ax3.set_ylabel('Prédictions')
            ax3.set_title(f'Prédictions vs Valeurs réelles - Dataset complet ({len(y_full)} échantillons)')
            ax3.legend()
            ax3.set_facecolor('#1e293b')
            fig3.patch.set_facecolor('#0f172a')
            plt.tight_layout()
            plt.savefig('predictions_vs_actual.png')
            mlflow.log_artifact('predictions_vs_actual.png')
            plt.close()
            print("   ✅ predictions_vs_actual.png sauvegardé")
        except Exception as e:
            print(f"   ❌ Erreur: {e}")
        
        # ============================================
        # IMAGE 4: MATRICE DE CONFUSION (FULL DATA - par quartiles)
        # ============================================
        print("   → Matrice de confusion approximée...")
        try:
            # Créer des catégories pour la matrice de confusion (quartiles)
            n_bins = 5
            y_full_binned = pd.qcut(y_full, q=n_bins, labels=False, duplicates='drop')
            y_full_pred_binned = pd.qcut(y_full_pred, q=n_bins, labels=False, duplicates='drop')
            
            # Ajuster les longueurs si nécessaire
            if len(y_full_binned) != len(y_full_pred_binned):
                min_len = min(len(y_full_binned), len(y_full_pred_binned))
                y_full_binned = y_full_binned[:min_len]
                y_full_pred_binned = y_full_pred_binned[:min_len]
            
            cm = confusion_matrix(y_full_binned, y_full_pred_binned)
            
            fig4, ax4 = plt.subplots(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax4)
            ax4.set_xlabel('Prédictions (catégories de prix)')
            ax4.set_ylabel('Vérités terrain (catégories de prix)')
            ax4.set_title(f'Matrice de confusion (par quartiles) - Dataset complet ({len(y_full)} échantillons)')
            ax4.set_facecolor('#1e293b')
            fig4.patch.set_facecolor('#0f172a')
            plt.tight_layout()
            plt.savefig('confusion_matrix.png')
            mlflow.log_artifact('confusion_matrix.png')
            plt.close()
            print("   ✅ confusion_matrix.png sauvegardé")
        except Exception as e:
            print(f"   ❌ Erreur: {e}")
        
        # ============================================
        # RAPPORT COMPLET (FULL DATA)
        # ============================================
        print("📄 Génération du rapport complet...")
        try:
            with open('training_report.txt', 'w') as f:
                f.write("=" * 70 + "\n")
                f.write("RAPPORT D'ENTRAÎNEMENT - ANALYSE SUR DATASET COMPLET\n")
                f.write("=" * 70 + "\n\n")
                
                f.write("📅 DATE ET HEURE\n")
                f.write("-" * 50 + "\n")
                f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                
                f.write("📊 INFORMATIONS SUR LE MODÈLE\n")
                f.write("-" * 50 + "\n")
                f.write(f"Modèle: {model_id}\n")
                f.write(f"Target column: {target_column}\n")
                f.write(f"Dataset type: {dataset_type}\n")
                f.write(f"Run name: {run_name}\n\n")
                
                f.write("📊 INFORMATIONS SUR LE DATASET COMPLET\n")
                f.write("-" * 50 + "\n")
                f.write(f"Nombre total d'échantillons: {len(y_full)}\n")
                f.write(f"Nombre de features: {X_full.shape[1]}\n\n")
                
                f.write("⚙️ HYPERPARAMÈTRES UTILISÉS\n")
                f.write("-" * 50 + "\n")
                for key, value in model_params.items():
                    f.write(f"  {key}: {value}\n")
                f.write("\n")
                
                if use_top_features and top_features:
                    f.write("⭐ TOP FEATURES UTILISÉES\n")
                    f.write("-" * 50 + "\n")
                    for i, feat in enumerate(top_features[:20]):
                        f.write(f"  {i+1}. {feat}\n")
                    f.write("\n")
                
                f.write("📈 MÉTRIQUES D'ENTRAÎNEMENT\n")
                f.write("-" * 50 + "\n")
                f.write(f"  R² (train): {train_metrics['r2']:.4f}\n")
                f.write(f"  MSE (train): {train_metrics['mse']:.4f}\n")
                f.write(f"  RMSE (train): {train_metrics['rmse']:.4f}\n")
                f.write(f"  MAE (train): {train_metrics['mae']:.4f}\n")
                f.write(f"  Bias (train): {train_metrics['bias']:.4f}\n")
                f.write(f"  Temps d'entraînement: {training_time:.2f}s\n\n")
                
                if test_metrics:
                    f.write("📈 MÉTRIQUES DE TEST\n")
                    f.write("-" * 50 + "\n")
                    f.write(f"  R² (test): {test_metrics['r2']:.4f}\n")
                    f.write(f"  MSE (test): {test_metrics['mse']:.4f}\n")
                    f.write(f"  RMSE (test): {test_metrics['rmse']:.4f}\n")
                    f.write(f"  MAE (test): {test_metrics['mae']:.4f}\n")
                    f.write(f"  Bias (test): {test_metrics['bias']:.4f}\n\n")
                
                # Métriques sur le dataset complet
                metrics_full = calculate_metrics(y_full, y_full_pred)
                f.write("📈 MÉTRIQUES SUR LE DATASET COMPLET\n")
                f.write("-" * 50 + "\n")
                f.write(f"  R² (complet): {metrics_full['r2']:.4f}\n")
                f.write(f"  MSE (complet): {metrics_full['mse']:.4f}\n")
                f.write(f"  RMSE (complet): {metrics_full['rmse']:.4f}\n")
                f.write(f"  MAE (complet): {metrics_full['mae']:.4f}\n")
                f.write(f"  Bias (complet): {metrics_full['bias']:.4f}\n\n")
                
                f.write("💻 MÉTRIQUES SYSTÈME\n")
                f.write("-" * 50 + "\n")
                f.write(f"  CPU avant: {sys_before['cpu_percent']}%\n")
                f.write(f"  CPU après: {sys_after['cpu_percent']}%\n")
                f.write(f"  Mémoire avant: {sys_before['memory_percent']}%\n")
                f.write(f"  Mémoire après: {sys_after['memory_percent']}%\n\n")
                
                f.write("📁 ARTEFACTS GÉNÉRÉS (analyse sur dataset complet)\n")
                f.write("-" * 50 + "\n")
                f.write("  • residuals_distribution.png\n")
                f.write("  • predictions_vs_residuals.png\n")
                f.write("  • predictions_vs_actual.png\n")
                f.write("  • confusion_matrix.png\n")
                f.write("  • training_report.txt\n")
                
                f.write("\n" + "=" * 70 + "\n")
                f.write("FIN DU RAPPORT\n")
                f.write("=" * 70 + "\n")
            
            mlflow.log_artifact('training_report.txt')
            print("   ✅ training_report.txt sauvegardé")
        except Exception as e:
            print(f"   ❌ Erreur: {e}")
        
        # Sauvegarde du modèle
        print("💾 Sauvegarde du modèle MLflow...")
        mlflow.sklearn.log_model(model, model_id)
        print("✅ Modèle sauvegardé")
        
        # Vérification des artefacts
        print("\n📁 Vérification des artefacts générés:")
        artefacts = [
            'residuals_distribution.png',
            'predictions_vs_residuals.png', 
            'predictions_vs_actual.png',
            'confusion_matrix.png',
            'training_report.txt'
        ]
        
        for f in artefacts:
            if os.path.exists(f):
                size = os.path.getsize(f)
                print(f"   ✅ {f} ({size} bytes)")
            else:
                print(f"   ❌ {f} non trouvé")
    
    print("=" * 60)
    print("✅ ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS")
    print("=" * 60)
    
    return {
        "run_name": run_name,
        "model_id": model_id,
        "target_column": target_column,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "full_metrics": calculate_metrics(y_full, y_full_pred),
        "training_time": training_time,
        "X_train_shape": X_train_sep.shape,
        "X_test_shape": X_test_sep.shape if X_test_sep is not None else None,
        "X_full_shape": X_full.shape,
        "system_metrics": {"before": sys_before, "after": sys_after}
    }

@router.post("/training/tune")
async def tune_model(data: dict):
    """Auto-tuning - UTILISE UNIQUEMENT LA COLONNE CIBLE CHOISIE"""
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
                    train_r2 = run.data.metrics.get("train_r2")
                    if train_r2 is not None:
                        current_best = best_results[model_id]["r2"]
                        if current_best is None or train_r2 > current_best:
                            best_results[model_id] = {
                                "r2": train_r2,
                                "run_name": run.info.run_name,
                                "timestamp": run.info.start_time
                            }
    except Exception as e:
        print(f"Erreur récupération meilleurs résultats: {e}")
    
    return {"best_results": best_results}