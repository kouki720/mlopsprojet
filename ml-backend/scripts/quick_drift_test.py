# ml-backend/scripts/quick_drift_test.py
"""Version simplifiée pour tester rapidement le drift avec Evidently 0.4.0"""

import pandas as pd
import numpy as np
from evidently import ColumnMapping
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
import os
from datetime import datetime

print("=" * 60)
print("🔍 TEST RAPIDE DE DATA DRIFT")
print("=" * 60)

DATASETS_PRETRAITES_DIR = "datasets_pretraites"
with_dir = os.path.join(DATASETS_PRETRAITES_DIR, "with_outliers")

train_file = None
for f in os.listdir(with_dir):
    if 'train' in f and f.endswith('.csv'):
        train_file = f
        break

if not train_file:
    print("❌ Aucun fichier train trouvé")
    exit(1)

print(f"\n📂 Fichier trouvé: {train_file}")

df = pd.read_csv(os.path.join(with_dir, train_file))

if 'price_usd' in df.columns:
    target = 'price_usd'
elif 'log_price' in df.columns:
    target = 'log_price'
else:
    target = df.columns[-1]

X_ref = df.drop(columns=[target])
print(f"📊 Données de référence: {X_ref.shape}")

print("\n🎲 Simulation du drift...")
X_prod = X_ref.copy()
numeric_cols = X_prod.select_dtypes(include=[np.number]).columns

for i, col in enumerate(numeric_cols[:3]):
    X_prod[col] = X_prod[col] * (1.2 + i * 0.1) + np.random.normal(0, 0.3, len(X_prod))
    print(f"   Drift appliqué sur: {col}")

print("\n📊 Génération du rapport Evidently...")
column_mapping = ColumnMapping()
report = Report(metrics=[DataDriftPreset()])
report.run(reference_data=X_ref, current_data=X_prod, column_mapping=column_mapping)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
report_filename = f"drift_report_quick_{timestamp}.html"
report.save_html(report_filename)

print(f"\n✅ Rapport généré: {report_filename}")
print(f"   Ouvre ce fichier dans ton navigateur")

# Afficher un résumé
result = report.as_dict()
for metric in result.get('metrics', []):
    if metric.get('metric') == 'DataDriftPreset':
        for sub in metric.get('result', {}).get('metrics', []):
            if sub.get('metric') == 'DatasetDriftMetric':
                drift_share = sub.get('result', {}).get('drift_share', 0)
                print(f"\n📊 Drift share: {drift_share:.2%}")