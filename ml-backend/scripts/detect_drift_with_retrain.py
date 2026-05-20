# ml-backend/scripts/detect_drift_with_retrain.py
"""
Détection de Data Drift avec déclenchement automatique du ré-entraînement
"""

import pandas as pd
import numpy as np
import mlflow
from mlflow.tracking import MlflowClient
import os
import sys
import subprocess
import requests
from datetime import datetime
from scipy import stats

# Configuration
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MLFLOW_TRACKING_URI = "file:./mlruns"
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
EXPERIMENT_NAME = "car_price_prediction_all_algorithms"
DATASETS_PRETRAITES_DIR = "datasets_pretraites"
BACKEND_API_URL = "http://localhost:8000"

# Seuils
SEUIL_DRIFT = 0.30   # 30% de features driftées → ré-entraînement
SEUIL_WARN = 0.15    # 15% → alerte seulement
SEUIL_R2_PRODUCTION = 0.85  # Seuil pour promotion en Production

def load_training_data():
    """Charge les données d'entraînement (référence)"""
    with_dir = os.path.join(DATASETS_PRETRAITES_DIR, "with_outliers")
    train_file = None
    
    for f in os.listdir(with_dir):
        if 'train' in f and f.endswith('.csv'):
            train_file = f
            break
    
    if not train_file:
        raise FileNotFoundError("Aucun fichier train trouvé")
    
    train_path = os.path.join(with_dir, train_file)
    df = pd.read_csv(train_path)
    
    if 'price_usd' in df.columns:
        target_col = 'price_usd'
    elif 'log_price' in df.columns:
        target_col = 'log_price'
    else:
        target_col = df.columns[-1]
    
    y = df[target_col]
    X = df.drop(columns=[target_col])
    
    print(f"📊 Données de référence: {X.shape}")
    return X, y, train_file

def simulate_drift(X_ref):
    """Simule un drift en modifiant les données de référence"""
    X_prod = X_ref.copy()
    numeric_cols = X_prod.select_dtypes(include=[np.number]).columns.tolist()
    
    for i, col in enumerate(numeric_cols[:3]):
        X_prod[col] = X_prod[col] * (1.2 + i * 0.1) + np.random.normal(0, 0.3, len(X_prod))
        print(f"   Drift appliqué sur: {col}")
    
    return X_prod

def ks_test_by_feature(X_ref, X_prod):
    """Effectue le test KS par feature"""
    results = []
    numeric_cols = X_ref.select_dtypes(include=[np.number]).columns
    total_features = len(numeric_cols)
    drifted_count = 0
    
    for col in numeric_cols:
        ref_clean = X_ref[col].dropna()
        prod_clean = X_prod[col].dropna()
        
        if len(ref_clean) > 0 and len(prod_clean) > 0:
            stat, pvalue = stats.ks_2samp(ref_clean, prod_clean)
            drifted = pvalue < 0.05
            if drifted:
                drifted_count += 1
            
            results.append({
                'feature': col,
                'ks_statistic': round(stat, 4),
                'p_value': round(pvalue, 4),
                'drifted': drifted
            })
    
    drift_share = drifted_count / total_features if total_features > 0 else 0
    
    return pd.DataFrame(results), drift_share, drifted_count, total_features

def check_production_model_performance():
    """Vérifie les performances du modèle en Production"""
    try:
        response = requests.get(f"{BACKEND_API_URL}/api/mlflow_production/production_model")
        if response.status_code == 200:
            data = response.json()
            if data.get('version'):
                r2 = data.get('r2', 0)
                print(f"   Modèle Production: v{data['version']} (R²={r2:.4f})")
                return r2, data['version']
    except Exception as e:
        print(f"   ⚠️ Impossible de récupérer le modèle Production: {e}")
    
    return 0, None

def trigger_retraining(drift_share, current_r2=None):
    """Déclenche le ré-entraînement si nécessaire"""
    print("\n" + "=" * 60)
    print("🤔 ANALYSE ET DÉCISION")
    print("=" * 60)
    
    print(f"\n📊 Drift détecté: {drift_share:.2%}")
    print(f"   Seuil critique: {SEUIL_DRIFT:.0%}")
    print(f"   Seuil alerte: {SEUIL_WARN:.0%}")
    
    retrain_needed = False
    alert_level = "OK"
    
    if drift_share > SEUIL_DRIFT:
        alert_level = "CRITIQUE"
        retrain_needed = True
        print(f"\n⚠️ CRITIQUE: Drift {drift_share:.2%} > seuil {SEUIL_DRIFT:.0%}")
        print("   → DÉCLENCHEMENT DU RÉ-ENTRAÎNEMENT")
        
    elif drift_share > SEUIL_WARN:
        alert_level = "WARNING"
        print(f"\n⚠️ AVERTISSEMENT: Drift {drift_share:.2%} > seuil {SEUIL_WARN:.0%}")
        print("   → Surveillance renforcée recommandée")
        print("   → Ré-entraînement NON déclenché (seuil non atteint)")
        
    else:
        alert_level = "OK"
        print(f"\n✅ OK: Drift {drift_share:.2%} - modèle stable")
        print("   → Ré-entraînement non nécessaire")
    
    return retrain_needed, alert_level

def execute_retraining():
    """Exécute le ré-entraînement"""
    print("\n" + "=" * 60)
    print("🚀 LANCEMENT DU RÉ-ENTRAÎNEMENT")
    print("=" * 60)
    
    # Option 1: Appeler l'API d'entraînement
    print("\n📡 Appel de l'API d'entraînement...")
    try:
        # Ici, il faudrait adapter avec les bons paramètres
        # Exemple d'appel
        response = requests.post(
            f"{BACKEND_API_URL}/api/training/train",
            json={
                "dataset_id": "votre_dataset_id",  # À adapter
                "dataset_type": "with_outliers",
                "model_id": "xgboost",
                "params": {
                    "n_estimators": 100,
                    "max_depth": 6,
                    "learning_rate": 0.1
                },
                "target_column": "price_usd",
                "run_name": f"auto_retrain_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            }
        )
        
        if response.status_code == 200:
            print("   ✅ Entraînement déclenché avec succès!")
            return True
        else:
            print(f"   ❌ Erreur: {response.text}")
            
    except Exception as e:
        print(f"   ❌ Erreur lors de l'appel API: {e}")
    
    # Option 2: Exécuter un script Python
    print("\n🐍 Exécution du script d'entraînement...")
    try:
        result = subprocess.run(
            [sys.executable, "scripts/train_model.py"],
            capture_output=True,
            text=True,
            timeout=300
        )
        
        if result.returncode == 0:
            print("   ✅ Script d'entraînement exécuté avec succès!")
            return True
        else:
            print(f"   ❌ Erreur: {result.stderr}")
            
    except subprocess.TimeoutExpired:
        print("   ❌ Timeout: L'entraînement a pris trop de temps")
    except Exception as e:
        print(f"   ❌ Erreur: {e}")
    
    return False

def register_and_promote_best_model():
    """Enregistre et promeut le meilleur modèle"""
    print("\n" + "=" * 60)
    print("📦 ENREGISTREMENT DU MEILLEUR MODÈLE")
    print("=" * 60)
    
    try:
        # Enregistrer le meilleur modèle
        response = requests.post(f"{BACKEND_API_URL}/api/mlflow_production/register_best_model")
        if response.status_code == 200:
            data = response.json()
            if data.get('success'):
                print(f"   ✅ {data.get('message')}")
                
                # Vérifier si promotion en Production nécessaire
                version = data.get('version')
                r2 = data.get('r2', 0)
                
                if r2 >= SEUIL_R2_PRODUCTION:
                    promote_response = requests.post(
                        f"{BACKEND_API_URL}/api/mlflow_production/promote_to_production",
                        json={"version": version}
                    )
                    if promote_response.status_code == 200:
                        print(f"   ✅ Modèle v{version} promu en Production")
                    else:
                        print(f"   ⚠️ Promotion échouée: {promote_response.text}")
                else:
                    print(f"   ⚠️ Modèle v{version} gardé en Staging (R²={r2:.4f} < {SEUIL_R2_PRODUCTION})")
            else:
                print(f"   ⚠️ {data.get('message')}")
        else:
            print(f"   ❌ Erreur: {response.text}")
            
    except Exception as e:
        print(f"   ❌ Erreur: {e}")

def send_alert(alert_level, drift_share, message):
    """Envoie une alerte (console, log, email, Slack, etc.)"""
    print("\n" + "=" * 60)
    print("📢 ALERTE")
    print("=" * 60)
    
    if alert_level == "CRITIQUE":
        print(f"🔴 ALERTE CRITIQUE: {message}")
    elif alert_level == "WARNING":
        print(f"🟡 ALERTE: {message}")
    else:
        print(f"🟢 INFO: {message}")
    
    # Log dans MLflow
    try:
        with mlflow.start_run(run_name=f"drift_alert_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            mlflow.log_param("alert_level", alert_level)
            mlflow.log_param("drift_share", drift_share)
            mlflow.log_param("alert_message", message)
            mlflow.log_metric("drift_share", drift_share)
    except Exception as e:
        print(f"   ⚠️ Erreur logging alerte: {e}")

def log_drift_results(drift_share, drifted_count, total_features, retrain_triggered, alert_level):
    """Logge les résultats dans MLflow"""
    try:
        with mlflow.start_run(run_name=f"drift_monitoring_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            mlflow.log_metrics({
                "drift_share": drift_share,
                "drifted_columns": drifted_count,
                "total_columns": total_features,
                "retrain_triggered": float(retrain_triggered)
            })
            mlflow.log_param("alert_level", alert_level)
            mlflow.log_param("seuil_drift", SEUIL_DRIFT)
            mlflow.log_param("seuil_warn", SEUIL_WARN)
            
        print("\n📊 Résultats loggés dans MLflow")
    except Exception as e:
        print(f"⚠️ Erreur logging MLflow: {e}")

def main():
    print("=" * 70)
    print("🔍 PIPELINE MLOPS - DÉTECTION DE DRIFT & RÉ-ENTRAÎNEMENT")
    print("=" * 70)
    
    # 1. Charger les données de référence
    print("\n📂 1. Chargement des données de référence...")
    X_ref, y_ref, train_file = load_training_data()
    
    # 2. Simuler un drift (en production, on utiliserait les vraies données)
    print("\n🎲 2. Simulation des données de production...")
    X_prod = simulate_drift(X_ref)
    print(f"   Données de production: {X_prod.shape}")
    
    # 3. Vérifier les performances du modèle actuel
    print("\n📈 3. Vérification du modèle en Production...")
    current_r2, current_version = check_production_model_performance()
    
    # 4. Détection de drift
    print("\n🔬 4. Détection de drift (test KS)...")
    ks_results, drift_share, drifted_count, total_features = ks_test_by_feature(X_ref, X_prod)
    print(f"\n   Résultat: {drifted_count}/{total_features} features driftées ({drift_share:.2%})")
    
    # 5. Analyse et décision
    retrain_needed, alert_level = trigger_retraining(drift_share, current_r2)
    
    # 6. Envoi d'alerte
    alert_message = f"Drift: {drift_share:.2%} ({drifted_count}/{total_features} features)"
    send_alert(alert_level, drift_share, alert_message)
    
    # 7. Déclenchement du ré-entraînement si nécessaire
    if retrain_needed:
        retrain_success = execute_retraining()
        
        if retrain_success:
            # 8. Enregistrer et promouvoir le nouveau modèle
            register_and_promote_best_model()
    else:
        print("\n✅ Aucun ré-entraînement nécessaire")
    
    # 9. Logging final
    log_drift_results(drift_share, drifted_count, total_features, retrain_needed, alert_level)
    
    # 10. Résumé final
    print("\n" + "=" * 70)
    print("📋 RÉSUMÉ FINAL")
    print("=" * 70)
    print(f"   📊 Drift détecté: {drift_share:.2%}")
    print(f"   ⚠️ Features driftées: {drifted_count}/{total_features}")
    print(f"   🚨 Alerte: {alert_level}")
    print(f"   🔄 Ré-entraînement: {'DÉCLENCHÉ' if retrain_needed else 'NON'}")
    print(f"   🎯 Seuil critique: {SEUIL_DRIFT:.0%}")
    print(f"   📢 Seuil alerte: {SEUIL_WARN:.0%}")
    
    print("\n✅ Pipeline terminé!")

if __name__ == "__main__":
    main()