# ml-backend/main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routes_data import router as data_router
from routes_cleaning import router as cleaning_router
from routes_visualization import router as viz_router
from routes_training import router as training_router
from routes_mlflow import router as mlflow_router
from routes_mlflow_production import router as mlflow_production_router

app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "http://localhost:5174"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Inclure les routes
app.include_router(data_router, prefix="/api")
app.include_router(cleaning_router, prefix="/api")
app.include_router(viz_router, prefix="/api")
app.include_router(training_router, prefix="/api")
app.include_router(mlflow_router, prefix="/api")
app.include_router(mlflow_router, prefix="/api")
app.include_router(mlflow_production_router, prefix="/api")
@app.get("/")
async def root():
    return {"message": "API ML Studio", "version": "1.0"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)