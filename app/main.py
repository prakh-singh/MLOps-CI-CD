# app/main.py
from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel
import mlflow
import mlflow.pyfunc
import time
import logging
import os
from typing import List, Dict, Any

# Logging
logger = logging.getLogger("iris-api")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
logger.addHandler(handler)

# Config from env
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:8100")
MODEL_NAME = os.environ.get("MLFLOW_MODEL_NAME", "IRIS-classifier-dtt")
# Try Production first, then latest
PREFERRED_STAGE = os.environ.get("MLFLOW_PREFERRED_STAGE", "Production")

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

app = FastAPI(title="Iris API (MLflow-backed)")

class Features(BaseModel):
    # accepts flexible mapping too; prefer fixed fields if you want validation
    sepal_length: float = None
    sepal_width: float = None
    petal_length: float = None
    petal_width: float = None

# Hold the model here
MODEL = {"loaded": False, "model": None, "uri": None, "loaded_at": None}

def try_load_model():
    """Try load model from MLflow: preferred stage then latest.
       Returns True if loaded else False."""
    try:
        # Try stage 'Production'
        if PREFERRED_STAGE:
            uri = f"models:/{MODEL_NAME}/{PREFERRED_STAGE}"
            logger.info(f"Attempting to load model from {uri}")
            try:
                model = mlflow.pyfunc.load_model(uri)
                MODEL.update({"loaded": True, "model": model, "uri": uri, "loaded_at": time.time()})
                logger.info(f"Loaded model from {uri}")
                return True
            except Exception as e:
                logger.warning(f"Could not load from stage {PREFERRED_STAGE}: {e}")

        # Fallback: latest registered version
        uri_latest = f"models:/{MODEL_NAME}/latest"
        logger.info(f"Attempting to load model from {uri_latest}")
        model = mlflow.pyfunc.load_model(uri_latest)
        MODEL.update({"loaded": True, "model": model, "uri": uri_latest, "loaded_at": time.time()})
        logger.info(f"Loaded model from {uri_latest}")
        return True
    except Exception as e:
        logger.exception("Failed to load model from MLflow")
        MODEL.update({"loaded": False, "model": None, "uri": None, "loaded_at": None})
        return False

@app.on_event("startup")
async def startup_event():
    ok = try_load_model()
    if not ok:
        logger.warning("Model not loaded on startup. /ready_check will return not ready until model is loaded.")

@app.get("/live_check")
async def live_check():
    return {"status": "alive"}

@app.get("/ready_check")
async def ready_check():
    if MODEL["loaded"]:
        return {"status": "ready", "model_uri": MODEL["uri"]}
    raise HTTPException(status_code=503, detail="model-not-loaded")

@app.post("/reload_model")
async def reload_model():
    ok = try_load_model()
    if ok:
        return {"status": "reloaded", "model_uri": MODEL["uri"]}
    raise HTTPException(status_code=500, detail="reload_failed")

@app.get("/")
async def root():
    return {"message": "Iris API: model_loaded": MODEL["loaded"], "model_uri": MODEL["uri"]}

@app.post("/predict")
async def predict(features: Features, request: Request):
    start = time.time()
    if not MODEL["loaded"]:
        raise HTTPException(status_code=503, detail="model-not-loaded")
    # Convert object to dataframe-like input using pandas is typical for sklearn models
    try:
        # Accept both object keys and sequence; construct 1-row input
        feature_vec = [features.sepal_length, features.sepal_width, features.petal_length, features.petal_width]
        # Some models expect a 2D list
        preds = MODEL["model"].predict([feature_vec])
        latency_ms = round((time.time() - start) * 1000, 2)
        resp = {"prediction": preds[0], "latency_ms": latency_ms}
        logger.info(f"prediction event: uri={MODEL['uri']} latency_ms={latency_ms}")
        return resp
    except Exception as e:
        logger.exception("prediction failed")
        raise HTTPException(status_code=500, detail=str(e))
