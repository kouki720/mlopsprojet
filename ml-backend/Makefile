# ml-backend/Makefile - UN SEUL FICHIER
.PHONY: help start-backend register promote serve test pipeline status

# Configuration
API_URL = http://localhost:8000
PORT_MLFLOW = 5000
PORT_SERVE = 1234

help:
	@echo "================================"
	@echo "MLOps Pipeline - Commandes"
	@echo "================================"
	@echo ""
	@echo "🚀 make start-backend  - Démarrer le backend FastAPI"
	@echo "🌐 make mlflow         - Lancer MLflow UI"
	@echo "📝 make register       - Enregistrer le meilleur modèle"
	@echo "⭐ make promote        - Promouvoir en Production"
	@echo "🚀 make serve          - Lancer serveur API"
	@echo "🧪 make test           - Tester l'API"
	@echo "📊 make status         - Voir état des modèles"
	@echo "🔁 make pipeline       - Tout faire (register + promote)"
	@echo ""

start-backend:
	@echo "🚀 Démarrage du backend FastAPI..."
	@echo "   Ouvre un NOUVEAU terminal et exécute:"
	@echo "   cd ml-backend"
	@echo "   venv\Scripts\activate"
	@echo "   uvicorn main:app --reload --port 8000"
	@echo ""

mlflow:
	@echo "🌐 Lancement de MLflow UI..."
	start cmd /c "mlflow ui --port $(PORT_MLFLOW)"
	@echo "✅ MLflow UI: http://localhost:$(PORT_MLFLOW)"

register:
	@echo "📦 Enregistrement du meilleur modèle..."
	curl -s -X POST $(API_URL)/api/mlflow_production/register_best_model
	@echo ""
	@echo "✅ Modèle enregistré en Staging"

promote:
	@echo "⭐ Promotion du meilleur modèle Staging vers Production..."
	python -c "
import requests

resp = requests.get('$(API_URL)/api/mlflow_production/staging_models')
models = resp.json().get('models', [])

if not models:
    print('⚠️ Aucun modèle en Staging')
    exit(0)

best = models[0]
version = best['version']
r2 = best['r2']

print(f'   Meilleur: v{version} (R²={r2:.4f})')

if r2 >= 0.85:
    resp2 = requests.post(
        '$(API_URL)/api/mlflow_production/promote_to_production',
        json={'version': version}
    )
    if resp2.status_code == 200:
        print(f'   ✅ Modèle v{version} promu en Production')
    else:
        print(f'   ❌ Erreur: {resp2.text}')
else:
    print(f'   ⚠️ R² trop faible: {r2:.4f} < 0.85')
"

serve:
	@echo "🌐 Lancement du serveur API MLflow..."
	start cmd /c "mlflow models serve -m 'models:/car_price_model/Production' --port $(PORT_SERVE) --no-conda"
	@echo "✅ Serveur API: http://localhost:$(PORT_SERVE)"

test:
	@echo "🧪 Test de l'API..."
	python test_api.py

status:
	@echo "📊 État des modèles:"
	python -c "
import requests
prod = requests.get('$(API_URL)/api/mlflow_production/production_model').json()
if prod.get('version'):
    print(f'   🚀 Production: v{prod[\"version\"]} (R²={prod[\"r2\"]:.4f})')
else:
    print('   🚀 Production: aucun')
staging = requests.get('$(API_URL)/api/mlflow_production/staging_models').json()
print(f'   🧪 Staging: {len(staging.get(\"models\", []))} modèle(s)')
"

pipeline: register promote
	@echo "🔁 Pipeline terminé!"