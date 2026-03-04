"""
Configuration for Video Face Swap Service
"""

import os

DATABASE_API_URL = os.getenv("DATABASE_API_URL", "https://dev-apigateway.erosuniverse.com")

# File and Folder Configuration
UPLOAD_FOLDER = "./uploaded_videos"
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

TEMPLATES_FOLDER = "./Templates"

# Third endpoint (uploadnewfaces): arcface - same base URL as backend/config
TRITON_DETECTION_EMBEDDING_2_URL = os.getenv("TRITON_DETECTION_EMBEDDING_2_URL", os.getenv("TRITON_BASE_URL", "localhost:5008"))

# Timing log: JSON file where each endpoint/process writes its duration as it completes
TIMING_LOG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "timing_log.json")
