# ml-backend/Makefile
.PHONY: help register promote serve test status pipeline

API_URL = http://localhost:8000

help:
	@echo "================================"
	@echo "MLOps Pipeline - Commandes"
	@echo "================================"
	@echo ""
	@echo "  make register  - Enregistrer le meilleur modèle"
	@echo "  make promote   - Promouvoir en Production"
	@echo "  make serve     - Lancer serveur API"
	@echo "  make test      - Tester l'API"
	@echo "  make status    - Voir état des modèles"
	@echo "  make pipeline  - Tout faire (register + promote)"
	@echo ""

register:
	@echo "📦 Enregistrement du meilleur modèle..."
	curl -s -X POST $(API_URL)/api/mlflow_production/register_best_model
	@echo ""
	@echo "✅ Modèle enregistré en Staging"

promote:
	@echo "⭐ Promotion du meilleur modèle Staging vers Production..."
	@python -c "import requests; resp = requests.get('$(API_URL)/api/mlflow_production/staging_models'); models = resp.json().get('models', []); best = models[0] if models else None; version = best['version'] if best else None; r2 = best['r2'] if best else 0; print(f'   Meilleur: v{version} (R²={r2:.4f})') if best else print('   ⚠️ Aucun modèle en Staging'); result = requests.post('$(API_URL)/api/mlflow_production/promote_to_production', json={'version': version}) if best and r2 >= 0.85 else None; print(f'   ✅ Modèle v{version} promu en Production') if result and result.status_code == 200 else None"


test:
	@echo "🧪 Test de l'API..."
	@python test_api.py

status:
	@echo "📊 État des modèles:"
	@python -c "import requests; prod = requests.get('$(API_URL)/api/mlflow_production/production_model').json(); print(f'   🚀 Production: v{prod[\"version\"]} (R²={prod[\"r2\"]:.4f})') if prod.get('version') else print('   🚀 Production: aucun'); staging = requests.get('$(API_URL)/api/mlflow_production/staging_models').json(); print(f'   🧪 Staging: {len(staging.get(\"models\", []))} modèle(s)')"

# Détection de drift
drift:
	@echo " Détection de data drift..."
	python scripts/detect_drift.py

drift-quick:
	@echo " Test rapide de drift..."
	python scripts/quick_drift_test.py

drift-report:
	@echo "📊 Ouverture du rapport..."
	start drift_report_*.html

ks-report:
	@echo "📊 Ouverture du dernier rapport KS-test..."
	start ks_test_report.html
drift-auto:
	@echo "🔄 Pipeline MLOps: Détection de drift + Ré-entraînement automatique"
	python scripts/detect_drift_with_retrain.py

# Pipeline complet MLOps
mlops-pipeline: drift-auto
	@echo "🎯 Pipeline MLOps complet exécuté!"