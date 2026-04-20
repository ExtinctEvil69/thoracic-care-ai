from threading import Lock


# TensorFlow Metal is unstable when multiple model predictions overlap in one process.
MODEL_PREDICT_LOCK = Lock()
