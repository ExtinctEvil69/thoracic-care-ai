import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routes.lung_disease import router as lung_disease_router
from backend.routes.pneumonia import router as pneumonia_router
from backend.routes.skin_cancer import router as skin_cancer_router
from backend.routes.heart_disease import router as heart_disease_router
from backend.routes.heart_failure import router as heart_failure_router
from backend.routes.chest_xray import router as chest_xray_router
from backend.routes.chat import router as chat_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("medicare")

DISCLAIMER = (
    "This is an AI-assisted screening tool and not a substitute for "
    "professional medical diagnosis. Always consult a qualified healthcare "
    "provider for medical advice."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("MediCare AI backend starting up")
    yield
    logger.info("MediCare AI backend shutting down")


app = FastAPI(
    title="MediCare AI",
    description="Intelligent Medical Diagnosis Platform — 6 AI models for chest X-ray screening (14 conditions), lung disease, pneumonia, skin cancer, heart disease, and heart failure.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ──────────────────────────────────────────────────────────────────
app.include_router(lung_disease_router, prefix="/api/predict", tags=["Lung Disease"])
app.include_router(pneumonia_router, prefix="/api/predict", tags=["Pneumonia"])
app.include_router(skin_cancer_router, prefix="/api/predict", tags=["Skin Cancer"])
app.include_router(heart_disease_router, prefix="/api/predict", tags=["Heart Disease"])
app.include_router(heart_failure_router, prefix="/api/predict", tags=["Heart Failure"])
app.include_router(chest_xray_router, prefix="/api/predict", tags=["Chest X-ray"])
app.include_router(chat_router, prefix="/api", tags=["Chat"])


@app.get("/api/health")
async def health_check():
    return {"status": "healthy", "service": "MediCare AI", "version": "1.0.0"}


@app.get("/")
async def root():
    return {
        "message": "Welcome to MediCare AI API",
        "docs": "/docs",
        "health": "/api/health",
        "disclaimer": DISCLAIMER,
    }
