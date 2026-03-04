import os

UPLOAD_FOLDER = "./uploaded_videos"
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

TEMPLATES_FOLDER = "./Templates"

BASE_DIR = os.path.abspath(UPLOAD_FOLDER)


# Triton Server - single base URL for all 4 endpoints (set to localhost:5008)
# TRITON_BASE_URL = "164.52.205.107:5007"
# TRITON_BASE_URL = "localhost:5008"
TRITON_BASE_URL = "localhost:5008"
# ArcFace model (RetinaFace detection + ArcFace embeddings on hosted Triton; max_batch_size 128)
MODEL_ARCFACE = "arcface"
ARCFACE_MAX_BATCH_SIZE = 128

# First endpoint (uploadvideo / crop_faces): arcface (full crop, all frames)
TRITON_RESNETFACE_PYTHON_URL = os.environ.get("TRITON_RESNETFACE_PYTHON_URL", TRITON_BASE_URL)
# Max batch size 128 (arcface); run this many batch requests in parallel
RESNETFACE_PYTHON_MAX_PARALLEL_BATCHES = int(os.environ.get("RESNETFACE_PYTHON_MAX_PARALLEL_BATCHES", "4"))

# Second endpoint (uploadtargetface): arcface (detection only; embeddings ignored)
TRITON_RESNETFACE_DETECTION_URL = os.environ.get("TRITON_RESNETFACE_DETECTION_URL", TRITON_BASE_URL)

# Third endpoint (uploadnewfaces): arcface - bbox, keypoints, embedding in one call
TRITON_DETECTION_EMBEDDING_2_URL = os.environ.get("TRITON_DETECTION_EMBEDDING_2_URL", TRITON_BASE_URL)

# Fourth endpoint (faceswap): perform_faceswap - reswapper + RealESRGAN in one model
TRITON_PERFORM_FACESWAP_URL = os.environ.get("TRITON_PERFORM_FACESWAP_URL", TRITON_BASE_URL)
MODEL_PERFORM_FACESWAP = "perform_faceswap"
# Batch size for face swap (e.g. 125 frames -> 125/16 = 8 batches); batches run in parallel
PERFORM_FACESWAP_BATCH_SIZE = int(os.environ.get("PERFORM_FACESWAP_BATCH_SIZE", "16"))
# Max number of batch-chunks to run in parallel (0 = use number of batches, e.g. 8 for 125 frames)
PERFORM_FACESWAP_MAX_PARALLEL_BATCHES = int(os.environ.get("PERFORM_FACESWAP_MAX_PARALLEL_BATCHES", "8"))

# Bounding box expansion factor (0.0 = no expansion, 0.2 = 20% wider on all sides)
BBOX_EXPANSION = 0.5  # Adjust this to widen the detected bounding boxes

# Timing log: JSON file where each endpoint/process writes its duration as it completes
TIMING_LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "timing_log.json")