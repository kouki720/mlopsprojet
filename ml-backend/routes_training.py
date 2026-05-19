# ml-backend/routes_training.py (version corrigée)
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
    
    # Datasets avec outliers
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
    
    # Datasets sans outliers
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
    """Entraîne un modèle - UTILISE UNIQUEMENT LA COLONNE CIBLE CHOISIE"""
    dataset_id = data.get("dataset_id")
    dataset_type = data.get("dataset_type")
    model_id = data.get("model_id")
    params = data.get("params", {})
    use_top_features = data.get("use_top_features", False)
    n_top_features = data.get("n_top_features", 15)
    target_column = data.get("target_column", "price_usd")  # 'price_usd' ou 'log_price'
    run_name = data.get("run_name", f"{model_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    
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
    
    # Vérifier que la colonne cible existe
    if target_column not in df_train.columns:
        raise HTTPException(400, f"La colonne cible '{target_column}' n'existe pas. Colonnes disponibles: {df_train.columns.tolist()[:15]}")
    
    # CRITIQUE: Supprimer l'autre colonne cible si elle existe
    other_target = 'log_price' if target_column == 'price_usd' else 'price_usd'
    if other_target in df_train.columns:
        df_train = df_train.drop(columns=[other_target])
        print(f"✅ Colonne '{other_target}' supprimée (cible choisie: {target_column})")
    
    y_train = df_train[target_column]
    X_train = df_train.drop(columns=[target_column])
    
    # Option: utiliser seulement les top features
    top_features = []
    if use_top_features and n_top_features > 0:
        numeric_cols = X_train.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            corr_with_target = X_train[numeric_cols].corrwith(y_train).abs().sort_values(ascending=False)
            top_features = corr_with_target.head(n_top_features).index.tolist()
            X_train = X_train[top_features]
    
    # Charger test set (même traitement)
    X_test = None
    y_test = None
    if test_file:
        test_path = os.path.join(source_dir, test_file)
        df_test = pd.read_csv(test_path)
        if other_target in df_test.columns:
            df_test = df_test.drop(columns=[other_target])
        if target_column in df_test.columns:
            y_test = df_test[target_column]
            X_test = df_test.drop(columns=[target_column])
            if use_top_features and n_top_features > 0 and top_features:
                X_test = X_test[top_features]
    
    # Créer le modèle
    model_class = AVAILABLE_MODELS[model_id]["class"]
    model_params_config = AVAILABLE_MODELS[model_id]["params"]
    
    # Convertir les paramètres
    model_params = {}
    for key, value in params.items():
        if key in model_params_config:
            model_params[key] = convert_param_value(key, value, model_params_config[key])
        else:
            model_params[key] = value
    
    model = model_class(**model_params)
    
    # Entraînement avec MLflow
    with mlflow.start_run(run_name=run_name, experiment_id=experiment_id):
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
        
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        mlflow.log_metric("training_time", training_time)
        
        sys_after = get_system_metrics()
        mlflow.log_metrics({f"system_after_{k}": v for k, v in sys_after.items()})
        
        y_train_pred = model.predict(X_train)
        train_metrics = calculate_metrics(y_train, y_train_pred)
        mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
        
        if y_test is not None:
            y_test_pred = model.predict(X_test)
            test_metrics = calculate_metrics(y_test, y_test_pred)
            mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        else:
            test_metrics = None
        
        mlflow.sklearn.log_model(model, model_id)
    
    return {
        "run_name": run_name,
        "model_id": model_id,
        "target_column": target_column,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "training_time": training_time,
        "X_train_shape": X_train.shape,
        "X_test_shape": X_test.shape if X_test is not None else None,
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
    
    # Vérifier que la colonne cible existe
    if target_column not in df_train.columns:
        raise HTTPException(400, f"La colonne cible '{target_column}' n'existe pas. Colonnes disponibles: {df_train.columns.tolist()[:15]}")
    
    # Supprimer l'autre colonne cible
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

# Ajouter cet endpoint dans routes_training.py

@router.get("/training/best_results")
async def get_best_results():
    """Récupère les meilleurs R² pour chaque modèle depuis MLflow"""
    import mlflow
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
            # Récupérer toutes les runs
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