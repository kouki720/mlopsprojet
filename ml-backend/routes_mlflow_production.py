# ml-backend/routes_mlflow_production.py
from fastapi import APIRouter, HTTPException
from mlflow.tracking import MlflowClient
import mlflow
import pandas as pd

router = APIRouter()

# Configuration
MLFLOW_TRACKING_URI = "file:./mlruns"
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
EXPERIMENT_NAME = "car_price_prediction_all_algorithms"
MODEL_NAME = "car_price_model"
SEUIL_PRODUCTION = 0.85

@router.get("/mlflow_production/staging_models")
async def get_staging_models():
    """Récupère tous les modèles en Staging"""
    try:
        client = MlflowClient()
        
        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        
        staging_models = []
        for v in versions:
            if v.current_stage == "Staging":
                run = client.get_run(v.run_id)
                r2 = run.data.metrics.get("train_r2", 0)
                
                staging_models.append({
                    "version": v.version,
                    "run_id": v.run_id,
                    "run_name": run.info.run_name,
                    "stage": v.current_stage,
                    "r2": r2,
                    "created_at": v.creation_timestamp
                })
        
        staging_models.sort(key=lambda x: x["r2"], reverse=True)
        
        return {
            "models": staging_models,
            "count": len(staging_models)
        }
    except Exception as e:
        return {"error": str(e), "models": []}

@router.get("/mlflow_production/production_model")
async def get_production_model():
    """Récupère le modèle actuellement en Production"""
    try:
        client = MlflowClient()
        
        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        
        for v in versions:
            if v.current_stage == "Production":
                run = client.get_run(v.run_id)
                r2 = run.data.metrics.get("train_r2", 0)
                
                return {
                    "version": v.version,
                    "run_id": v.run_id,
                    "run_name": run.info.run_name,
                    "stage": v.current_stage,
                    "r2": r2,
                    "created_at": v.creation_timestamp
                }
        
        return {"message": "Aucun modèle en Production", "version": None}
    except Exception as e:
        return {"error": str(e), "version": None}

@router.post("/mlflow_production/promote_to_production")
async def promote_to_production(data: dict):
    """Promouvoir un modèle spécifique de Staging vers Production"""
    version = data.get("version")
    
    if not version:
        return {"error": "Version non spécifiée"}
    
    try:
        client = MlflowClient()
        
        # Récupérer toutes les versions
        all_versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        
        # Trouver la version cible
        target_version = None
        for v in all_versions:
            if str(v.version) == str(version):
                target_version = v
                break
        
        if not target_version:
            return {"error": f"Version {version} non trouvée"}
        
        if target_version.current_stage != "Staging":
            return {"error": f"La version {version} n'est pas en Staging (actuellement: {target_version.current_stage})"}
        
        # Récupérer le R²
        run = client.get_run(target_version.run_id)
        r2 = run.data.metrics.get("train_r2", 0)
        
        if r2 < SEUIL_PRODUCTION:
            return {
                "error": f"R² trop faible: {r2:.4f} < {SEUIL_PRODUCTION}",
                "r2": r2,
                "seuil": SEUIL_PRODUCTION
            }
        
        # Promouvoir en Production
        client.transition_model_version_stage(
            name=MODEL_NAME,
            version=int(version),
            stage="Production",
            archive_existing_versions=True
        )
        
        return {
            "success": True,
            "message": f"✅ Modèle v{version} promu en Production (R²={r2:.4f})",
            "version": version,
            "r2": r2
        }
        
    except Exception as e:
        return {"error": str(e)}

@router.post("/mlflow_production/remove_from_production")
async def remove_from_production(data: dict):
    """Retire un modèle de Production (met en None)"""
    version = data.get("version")
    
    if not version:
        return {"error": "Version non spécifiée"}
    
    try:
        client = MlflowClient()
        
        # Vérifier que la version existe
        all_versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        target_version = None
        for v in all_versions:
            if str(v.version) == str(version):
                target_version = v
                break
        
        if not target_version:
            return {"error": f"Version {version} non trouvée"}
        
        if target_version.current_stage != "Production":
            return {"error": f"La version {version} n'est pas en Production (actuellement: {target_version.current_stage})"}
        
        # Changer le stage de Production à None
        client.transition_model_version_stage(
            name=MODEL_NAME,
            version=int(version),
            stage="None",
            archive_existing_versions=False
        )
        
        return {
            "success": True,
            "message": f"✅ Modèle v{version} retiré de Production"
        }
        
    except Exception as e:
        return {"error": str(e)}

@router.post("/mlflow_production/remove_from_staging")
async def remove_from_staging(data: dict):
    """Retire un modèle de Staging (met en None)"""
    version = data.get("version")
    
    if not version:
        return {"error": "Version non spécifiée"}
    
    try:
        client = MlflowClient()
        
        # Vérifier que la version existe
        all_versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        target_version = None
        for v in all_versions:
            if str(v.version) == str(version):
                target_version = v
                break
        
        if not target_version:
            return {"error": f"Version {version} non trouvée"}
        
        if target_version.current_stage != "Staging":
            return {"error": f"La version {version} n'est pas en Staging (actuellement: {target_version.current_stage})"}
        
        # Changer le stage de Staging à None
        client.transition_model_version_stage(
            name=MODEL_NAME,
            version=int(version),
            stage="None",
            archive_existing_versions=False
        )
        
        return {
            "success": True,
            "message": f"✅ Modèle v{version} retiré de Staging"
        }
        
    except Exception as e:
        return {"error": str(e)}

@router.post("/mlflow_production/register_best_model")
async def register_best_model():
    """Trouve le meilleur modèle dans les runs et l'enregistre en Staging"""
    try:
        client = MlflowClient()
        
        experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
        if not experiment:
            return {"error": "Expérimentation non trouvée"}
        
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["metrics.train_r2 DESC"],
            max_results=20
        )
        
        if not runs:
            return {"error": "Aucun run trouvé"}
        
        best_run = None
        best_r2 = -1
        best_model_uri = None
        
        for run in runs:
            r2 = run.data.metrics.get("train_r2", 0)
            model_id = run.data.params.get("model_id", "model")
            
            for model_path in [model_id, "model"]:
                try:
                    model_uri = f"runs:/{run.info.run_id}/{model_path}"
                    mlflow.sklearn.load_model(model_uri)
                    if r2 > best_r2:
                        best_r2 = r2
                        best_run = run
                        best_model_uri = model_uri
                        best_model_id = model_path
                    break
                except:
                    continue
        
        if not best_run:
            return {"error": "Aucun run avec un modèle valide trouvé"}
        
        # Vérifier si déjà enregistré
        existing_versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        for v in existing_versions:
            if v.run_id == best_run.info.run_id:
                return {
                    "message": f"Ce modèle est déjà enregistré (v{v.version})",
                    "already_registered": True,
                    "version": v.version,
                    "stage": v.current_stage,
                    "r2": best_r2
                }
        
        # Enregistrer le modèle
        registered = mlflow.register_model(best_model_uri, MODEL_NAME)
        
        client.update_registered_model(
            name=MODEL_NAME,
            description=f"Modèle {best_model_id} - R²={best_r2:.4f}"
        )
        
        client.set_model_version_tag(
            name=MODEL_NAME,
            version=registered.version,
            key="model_id",
            value=best_model_id
        )
        client.set_model_version_tag(
            name=MODEL_NAME,
            version=registered.version,
            key="train_r2",
            value=str(best_r2)
        )
        
        # Mettre en Staging
        client.transition_model_version_stage(
            name=MODEL_NAME,
            version=registered.version,
            stage="Staging",
            archive_existing_versions=False
        )
        
        return {
            "success": True,
            "message": f"✅ Modèle v{registered.version} enregistré en Staging (R²={best_r2:.4f})",
            "version": registered.version,
            "r2": best_r2,
            "model_id": best_model_id,
            "stage": "Staging"
        }
        
    except Exception as e:
        return {"error": str(e)}