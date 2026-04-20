"""
MediCare AI — Chest X-ray Multi-Label API Route
"""

from fastapi import APIRouter, UploadFile, File, HTTPException

from backend.inference.runtime import MODEL_PREDICT_LOCK

router = APIRouter()
_classifier = None


def get_classifier():
    global _classifier
    if _classifier is None:
        from backend.inference.chest_xray import ChestXrayClassifier
        _classifier = ChestXrayClassifier()
    return _classifier


@router.post("/chest-xray")
async def predict_chest_xray(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    image_bytes = await file.read()
    if len(image_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image too large (max 10MB).")

    try:
        classifier = get_classifier()
        with MODEL_PREDICT_LOCK:
            result = classifier.predict(image_bytes)
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
