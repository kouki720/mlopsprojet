# ml-backend/routes_mlflow.py
from fastapi import APIRouter, HTTPException
import subprocess
import psutil
import os
import signal

router = APIRouter()

# Variable pour stocker le processus MLflow
mlflow_process = None
MLFLOW_PORT = 5000

@router.get("/mlflow/status")
async def get_mlflow_status():
    """Vérifie si MLflow est en cours d'exécution"""
    global mlflow_process
    
    # Vérifier si le processus est toujours actif
    if mlflow_process is not None:
        try:
            # Vérifier si le processus est encore en vie
            if mlflow_process.poll() is None:
                return {"status": "running", "port": MLFLOW_PORT, "url": f"http://localhost:{MLFLOW_PORT}"}
            else:
                mlflow_process = None
        except:
            mlflow_process = None
    
    # Vérifier si un autre processus MLflow tourne sur le port
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            cmdline = ' '.join(proc.info['cmdline'] or [])
            if 'mlflow' in cmdline.lower() and 'ui' in cmdline.lower():
                return {"status": "running", "port": MLFLOW_PORT, "url": f"http://localhost:{MLFLOW_PORT}"}
        except:
            pass
    
    return {"status": "stopped"}

@router.post("/mlflow/start")
async def start_mlflow():
    """Démarre le serveur MLflow UI"""
    global mlflow_process
    
    # Vérifier si déjà en cours
    status = await get_mlflow_status()
    if status["status"] == "running":
        return {"status": "already_running", "url": f"http://localhost:{MLFLOW_PORT}", "message": "MLflow est déjà en cours d'exécution"}
    
    try:
        # Démarrer MLflow UI
        mlflow_process = subprocess.Popen(
            ["mlflow", "ui", "--port", str(MLFLOW_PORT)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        )
        
        return {
            "status": "started",
            "url": f"http://localhost:{MLFLOW_PORT}",
            "message": "MLflow démarré avec succès"
        }
    except Exception as e:
        raise HTTPException(500, f"Erreur lors du démarrage de MLflow: {str(e)}")

@router.post("/mlflow/stop")
async def stop_mlflow():
    """Arrête le serveur MLflow UI"""
    global mlflow_process
    
    if mlflow_process is not None:
        try:
            # Terminer le processus
            if os.name == 'nt':  # Windows
                mlflow_process.terminate()
            else:  # Linux/Mac
                os.kill(mlflow_process.pid, signal.SIGTERM)
            
            mlflow_process = None
            return {"status": "stopped", "message": "MLflow arrêté avec succès"}
        except Exception as e:
            raise HTTPException(500, f"Erreur lors de l'arrêt de MLflow: {str(e)}")
    
    # Essayer de tuer les processus MLflow existants
    killed = False
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            cmdline = ' '.join(proc.info['cmdline'] or [])
            if 'mlflow' in cmdline.lower() and 'ui' in cmdline.lower():
                proc.terminate()
                killed = True
        except:
            pass
    
    if killed:
        return {"status": "stopped", "message": "MLflow arrêté avec succès"}
    
    return {"status": "not_running", "message": "MLflow n'était pas en cours d'exécution"}