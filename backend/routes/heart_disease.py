import logging
from typing import Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.inference.runtime import MODEL_PREDICT_LOCK

logger = logging.getLogger("medicare.heart_disease")
router = APIRouter()

DISCLAIMER = (
    "This is an AI-assisted screening tool and not a substitute for "
    "professional medical diagnosis."
)


class HeartDiseaseInput(BaseModel):
    BMI: float = Field(..., ge=10, le=80, description="Body Mass Index")
    Smoking: str = Field(..., pattern="^(Yes|No)$")
    AlcoholDrinking: str = Field(..., pattern="^(Yes|No)$")
    Stroke: str = Field(..., pattern="^(Yes|No)$")
    PhysicalHealth: float = Field(..., ge=0, le=30)
    MentalHealth: float = Field(..., ge=0, le=30)
    DiffWalking: str = Field(..., pattern="^(Yes|No)$")
    Sex: str = Field(..., pattern="^(Male|Female)$")
    AgeCategory: str
    Race: str
    Diabetic: str
    PhysicalActivity: str = Field(..., pattern="^(Yes|No)$")
    GenHealth: str
    SleepTime: float = Field(..., ge=1, le=24)
    Asthma: str = Field(..., pattern="^(Yes|No)$")
    KidneyDisease: str = Field(..., pattern="^(Yes|No)$")
    SkinCancer: str = Field(..., pattern="^(Yes|No)$")


class HeartDiseaseResponse(BaseModel):
    risk_percentage: float
    risk_level: str
    top_risk_factors: list[str]
    recommendation: str
    disclaimer: str


_model = None


def _get_model():
    global _model
    if _model is None:
        from backend.inference.heart_disease import HeartDiseasePredictor
        _model = HeartDiseasePredictor()
        logger.info("Heart disease model loaded")
    return _model


@router.post("/heart-disease", response_model=HeartDiseaseResponse)
async def predict_heart_disease(data: HeartDiseaseInput):
    try:
        model = _get_model()
        with MODEL_PREDICT_LOCK:
            result = model.predict(data.model_dump())
        result["disclaimer"] = DISCLAIMER
        logger.info(f"Heart disease risk: {result['risk_level']}")
        return result
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model not trained yet. Run training first.")
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
