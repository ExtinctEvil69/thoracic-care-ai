import logging
from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel

from backend.inference.runtime import MODEL_PREDICT_LOCK

logger = logging.getLogger("medicare.pneumonia")
router = APIRouter()

DISCLAIMER = (
    "This is an AI-assisted screening tool and not a substitute for "
    "professional medical diagnosis."
)


class PneumoniaResponse(BaseModel):
    prediction: str
    confidence: float
    probability_pneumonia: float
    recommendation: str
    disclaimer: str


_model = None


def _get_model():
    global _model
    if _model is None:
        from backend.inference.pneumonia import PneumoniaClassifier
        _model = PneumoniaClassifier()
        logger.info("Pneumonia model loaded")
    return _model


@router.post("/pneumonia", response_model=PneumoniaResponse)
async def predict_pneumonia(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        contents = await file.read()
        model = _get_model()
        with MODEL_PREDICT_LOCK:
            result = model.predict(contents)
        result["disclaimer"] = DISCLAIMER
        logger.info(f"Pneumonia prediction: {result['prediction']}")
        return result
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model not trained yet. Run training first.")
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
