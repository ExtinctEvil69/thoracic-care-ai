import logging
from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel

from backend.inference.runtime import MODEL_PREDICT_LOCK

logger = logging.getLogger("medicare.skin_cancer")
router = APIRouter()

DISCLAIMER = (
    "This is an AI-assisted screening tool and not a substitute for "
    "professional medical diagnosis."
)


class SkinCancerResponse(BaseModel):
    predicted_class: str
    predicted_class_name: str
    confidence: float
    risk_level: str
    class_probabilities: dict[str, float]
    recommendation: str
    disclaimer: str


_model = None


def _get_model():
    global _model
    if _model is None:
        from backend.inference.skin_cancer import SkinCancerClassifier
        _model = SkinCancerClassifier()
        logger.info("Skin cancer v2 model loaded (7-class)")
    return _model


@router.post("/skin-cancer", response_model=SkinCancerResponse)
async def predict_skin_cancer(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        contents = await file.read()
        model = _get_model()
        with MODEL_PREDICT_LOCK:
            result = model.predict(contents)
        result["disclaimer"] = DISCLAIMER
        logger.info(f"Skin cancer: {result['predicted_class_name']} ({result['confidence']}%) — {result['risk_level']}")
        return result
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model not trained yet. Run training first.")
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
