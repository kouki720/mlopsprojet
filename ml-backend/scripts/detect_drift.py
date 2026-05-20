# ml-backend/scripts/detect_drift.py (version corrigée)
"""
Script de détection de Data Drift avec Evidently
"""

import pandas as pd
import numpy as np
import mlflow
from mlflow.tracking import MlflowClient
import os
import sys
from datetime import datetime
from scipy import stats

# Imports Evidently
from evidently import ColumnMapping
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, DataQualityPreset
from evidently.metrics import DatasetDriftMetric

# Configuration
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MLFLOW_TRACKING_URI = "file:./mlruns"
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
EXPERIMENT_NAME = "car_price_prediction_all_algorithms"

# Créer l'expérimentation si elle n'existe pas
try:
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        experiment_id = mlflow.create_experiment(EXPERIMENT_NAME)
        print(f"✅ Expérimentation '{EXPERIMENT_NAME}' créée (ID: {experiment_id})")
    else:
        experiment_id = experiment.experiment_id
        print(f"✅ Expérimentation '{EXPERIMENT_NAME}' existante (ID: {experiment_id})")
    mlflow.set_experiment(EXPERIMENT_NAME)
except Exception as e:
    print(f"⚠️ Erreur MLflow: {e}")
    experiment_id = None

DATASETS_PRETRAITES_DIR = "datasets_pretraites"

# Seuils
SEUIL_DRIFT = 0.30
SEUIL_WARN = 0.15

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
    return X, y

def simulate_drift(X_ref):
    """Simule un drift en modifiant les données de référence"""
    X_prod = X_ref.copy()
    numeric_cols = X_prod.select_dtypes(include=[np.number]).columns.tolist()
    
    for i, col in enumerate(numeric_cols[:3]):
        X_prod[col] = X_prod[col] * (1.2 + i * 0.1) + np.random.normal(0, 0.3, len(X_prod))
        print(f"   Drift appliqué sur: {col}")
    
    return X_prod

def generate_evidently_report(X_ref, X_prod):
    """Génère le rapport Evidently"""
    column_mapping = ColumnMapping()
    report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
    report.run(reference_data=X_ref, current_data=X_prod, column_mapping=column_mapping)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_filename = f"drift_report_{timestamp}.html"
    report.save_html(report_filename)
    
    result = report.as_dict()
    
    drift_share = 0.0
    dataset_drift = False
    n_drifted = 0
    n_total = 0
    
    for metric_result in result.get('metrics', []):
        if metric_result.get('metric') == 'DataDriftPreset':
            for sub_metric in metric_result.get('result', {}).get('metrics', []):
                if sub_metric.get('metric') == 'DatasetDriftMetric':
                    drift_share = sub_metric.get('result', {}).get('drift_share', 0)
                    dataset_drift = sub_metric.get('result', {}).get('dataset_drift', False)
                    n_drifted = sub_metric.get('result', {}).get('number_of_drifted_columns', 0)
                    n_total = sub_metric.get('result', {}).get('number_of_columns', 0)
                    break
    
    print(f"   Drift share: {drift_share:.2%}")
    print(f"   Colonnes driftées: {n_drifted}/{n_total}")
    
    return {
        'report_filename': report_filename,
        'drift_share': drift_share,
        'dataset_drift': dataset_drift,
        'n_drifted': n_drifted,
        'n_total': n_total
    }

def ks_test_by_feature(X_ref, X_prod):
    """Effectue le test KS par feature"""
    results = []
    numeric_cols = X_ref.select_dtypes(include=[np.number]).columns
    total_features = len(numeric_cols)
    drifted_count = 0
    
    print("\n   " + "=" * 70)
    print("   Résultats du test KS par feature")
    print("   " + "=" * 70)
    
    for col in numeric_cols:
        ref_clean = X_ref[col].dropna()
        prod_clean = X_prod[col].dropna()
        
        if len(ref_clean) > 0 and len(prod_clean) > 0:
            stat, pvalue = stats.ks_2samp(ref_clean, prod_clean)
            drifted = pvalue < 0.05
            if drifted:
                drifted_count += 1
                status = "⚠️ DRIFT"
            else:
                status = "✅ OK"
            
            print(f"   {col:<30} KS={stat:.4f}, p={pvalue:.4f} -> {status}")
            
            results.append({
                'feature': col,
                'ks_statistic': round(stat, 4),
                'p_value': round(pvalue, 4),
                'drifted': drifted
            })
    
    drift_share = drifted_count / total_features if total_features > 0 else 0
    print(f"\n   📊 Résumé: {drifted_count}/{total_features} features driftées ({drift_share:.2%})")
    
    return pd.DataFrame(results), drift_share, drifted_count, total_features

def trigger_retraining(drift_share):
    """Décide si un ré-entraînement est nécessaire"""
    if drift_share > SEUIL_DRIFT:
        print(f"\n⚠️ CRITIQUE: Drift {drift_share:.2%} > seuil {SEUIL_DRIFT:.0%}")
        print("   → Déclenchement du ré-entraînement...")
        return True
    elif drift_share > SEUIL_WARN:
        print(f"\n⚠️ AVERTISSEMENT: Drift {drift_share:.2%} > seuil {SEUIL_WARN:.0%}")
        print("   → Surveillance renforcée recommandée")
        return False
    else:
        print(f"\n✅ OK: Drift {drift_share:.2%} - modèle stable")
        return False

def log_to_mlflow(drift_metrics, ks_results, retrain_triggered, experiment_id):
    """Logge les résultats dans MLflow"""
    if experiment_id is None:
        print("⚠️ MLflow non disponible, logging ignoré")
        return
    
    try:
        with mlflow.start_run(run_name=f"drift_detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}", experiment_id=experiment_id):
            mlflow.log_metrics({
                "drift_share": drift_metrics['drift_share'],
                "dataset_drifted": float(drift_metrics['dataset_drift']),
                "drifted_columns": drift_metrics['n_drifted'],
                "total_columns": drift_metrics['n_total'],
                "retrain_triggered": float(retrain_triggered)
            })
            
            mlflow.log_artifact(drift_metrics['report_filename'])
            
            ks_csv = "ks_test_results.csv"
            ks_results.to_csv(ks_csv, index=False)
            mlflow.log_artifact(ks_csv)
            
            drifted_features = ks_results[ks_results['drifted'] == True]['feature'].tolist()
            if drifted_features:
                mlflow.log_param("drifted_features", ",".join(drifted_features[:10]))
            
            print(f"\n📊 Métriques loggées dans MLflow")
            print(f"   Drift share: {drift_metrics['drift_share']:.2%}")
            print(f"   Colonnes driftées: {drift_metrics['n_drifted']}/{drift_metrics['n_total']}")
    except Exception as e:
        print(f"⚠️ Erreur MLflow: {e}")

def main():
    print("=" * 60)
    print("🔍 DÉTECTION DE DATA DRIFT")
    print("=" * 60)
    
    # 1. Charger les données de référence
    print("\n📂 1. Chargement des données de référence...")
    X_ref, y_ref = load_training_data()
    
    # 2. Simuler un drift
    print("\n🎲 2. Simulation du drift...")
    X_prod = simulate_drift(X_ref)
    print(f"   Données de production simulées: {X_prod.shape}")
    
    # 3. Générer le rapport Evidently
    print("\n📊 3. Génération du rapport Evidently...")
    drift_metrics = generate_evidently_report(X_ref, X_prod)
    print(f"   Rapport généré: {drift_metrics['report_filename']}")
    
    # 4. Test KS par feature
    print("\n📈 4. Test KS par feature...")
    ks_results, drift_share_ks, drifted_count, total_features = ks_test_by_feature(X_ref, X_prod)
    
    # 5. Décision de ré-entraînement
    print("\n🤔 5. Analyse et décision...")
    retrain = trigger_retraining(drift_share_ks)
    
    # 6. Logger dans MLflow
    print("\n💾 6. Logging dans MLflow...")
    log_to_mlflow(drift_metrics, ks_results, retrain, experiment_id)
    
    # 7. Résumé final
    print("\n" + "=" * 60)
    print("📋 RÉSUMÉ DE LA DÉTECTION DE DRIFT")
    print("=" * 60)
    print(f"   Drift share (KS-test): {drift_share_ks:.2%}")
    print(f"   Colonnes driftées: {drifted_count}/{total_features}")
    print(f"   Ré-entraînement déclenché: {'OUI' if retrain else 'NON'}")
    print(f"   Rapport HTML: {drift_metrics['report_filename']}")
    
    print("\n✅ Détection de drift terminée!")

if __name__ == "__main__":
    main()