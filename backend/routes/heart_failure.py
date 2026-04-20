import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.inference.runtime import MODEL_PREDICT_LOCK

logger = logging.getLogger("medicare.heart_failure")
router = APIRouter()

DISCLAIMER = (
    "This is an AI-assisted screening tool and not a substitute for "
    "professional medical diagnosis."
)


class HeartFailureInput(BaseModel):
    age: float = Field(..., ge=20, le=100)
    anaemia: int = Field(..., ge=0, le=1)
    creatinine_phosphokinase: float = Field(..., ge=1)
    diabetes: int = Field(..., ge=0, le=1)
    ejection_fraction: float = Field(..., ge=10, le=80)
    high_blood_pressure: int = Field(..., ge=0, le=1)
    platelets: float = Field(..., ge=10000)
    serum_creatinine: float = Field(..., ge=0.1)
    serum_sodium: float = Field(..., ge=100, le=160)
    sex: int = Field(..., ge=0, le=1)
    smoking: int = Field(..., ge=0, le=1)
    time: float = Field(..., ge=1, description="Follow-up period in days")


class KeyFactor(BaseModel):
    feature: str
    impact: str
    direction: str
    score: float


class HeartFailureResponse(BaseModel):
    survival_probability: float
    risk_level: str
    key_factors: list[KeyFactor]
    recommendation: str
    disclaimer: str


_model = None


def _get_model():
    global _model
    if _model is None:
        from backend.inference.heart_failure import HeartFailurePredictor
        _model = HeartFailurePredictor()
        logger.info("Heart failure model loaded")
    return _model


@router.post("/heart-failure", response_model=HeartFailureResponse)
async def predict_heart_failure(data: HeartFailureInput):
    try:
        model = _get_model()
        with MODEL_PREDICT_LOCK:
            result = model.predict(data.model_dump())
        result["disclaimer"] = DISCLAIMER
        logger.info(f"Heart failure risk: {result['risk_level']}")
        return result
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model not trained yet. Run training first.")
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
