# =============================================================================
# IMPORTS
# =============================================================================

# FastAPI and dependencies
from fastapi import (
    FastAPI,
    APIRouter,
    UploadFile,
    HTTPException,
    Form,
    File,
    Depends,
    BackgroundTasks,
    status,
)
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

# Pydantic models
from pydantic import BaseModel

# Standard library
import asyncio
import gc
import json
import mimetypes
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional,Dict
from urllib.parse import urlparse
from uuid import UUID
from starlette.requests import Request
import asyncio
from collections import defaultdict

# Third-party
import boto3
import cv2
import numpy as np
import onnxruntime as ort
import pytz
import requests
import urllib3
from botocore.exceptions import NoCredentialsError

# Local imports
from face_swap.face_swap import (
    run_face_swap,
    get_images_from_group,
    crop_faces,
    crop_faces_quick,
    wait_for_full_crop,
    faceswap_executor,
)
from face_swap.timing_logger import log_timing
from face_swap.face_align import norm_crop
from face_swap.triton_resnetface_detection_client import infer_resnetface_detection
from face_swap.config import UPLOAD_FOLDER, TEMPLATES_FOLDER, DATABASE_API_URL
from face_swap.subscription_service import (
    get_user_subscription_status,
    should_add_watermark,
    check_user_subscription,
    validate_user_has_sufficient_credits,
    deduct_user_credits,
    CREDITS_PER_OPERATION
)

from botocore.exceptions import ClientError
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests as http_requests
from fastapi import Form
from fastapi import FastAPI, Request, HTTPException, status, Depends
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from typing import Any, List, Dict

# Subscription tier priorities (kept for reference, but not used for queue priority)
SUBSCRIPTION_TIERS = {
    "free": {"priority": 1},
    "basic": {"priority": 5},
    "premium": {"priority": 10},
    "enterprise": {"priority": 15}
}

#check NSFW
NSFW_CHECK_ENABLED = os.getenv("NSFW_CHECK_ENABLED", "true").lower() == "false"

# NSFW API URL
NSFW_API_URL = "http://nsfw.runai-project-immerso-innovation-venture-h100.inferencing.shakticloud.ai/cms/v1/check"

# Maximum allowed video duration (seconds) for upload / video URL
MAX_VIDEO_DURATION_SECONDS = 70  # 1 min 10 sec


# =============================================================================
# CONFIGURATION
# =============================================================================

# S3 Configuration
S3_ENDPOINT = "https://sosnm1.shakticloud.ai:9024"
ACCESS_KEY = "immersouser"
SECRET_KEY = "7asiEMavUpJwrWgEUEKGmjMl7NkihTLYLZvjiU/V"
BUCKET_NAME = "prodimmersobuk01"
S3_BASE_URL = f"{S3_ENDPOINT}/{BUCKET_NAME}/VFS/detected-faces"
PRE_SIGNED_URL_EXPIRATION_TIME = 86400


# Template Configuration
VIDEO_TEMPLATE_DIR = "./templates"
BASE_VIDEO_TEMPLATE_URL = "https://sosnm1.shakticloud.ai:9024/prodimmersobuk01/VFS/Templates"

# Thread pool for background tasks
executor = ThreadPoolExecutor(max_workers=32)

# Timezone configuration
IST = pytz.timezone('Asia/Kolkata')

# Disable SSL certificate verification warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# =============================================================================
# PYDANTIC MODELS
# =============================================================================


class EnhancementSettings(BaseModel):
    smoothness: int
    colorMatch: int
    sharpness: int

class FaceSwapRequest(BaseModel):
    group_ids: Optional[List[int]] = None
    enhancement_settings: Optional[EnhancementSettings] = None
    
    
class CustomHTTPException(HTTPException):
    def __init__(self, status_code: int, detail: str = None, message: str = None):
        super().__init__(status_code=status_code, detail=detail)
        self.message = message
        self.code = status_code
        self.error = detail

# DATABASE_API_URL is imported from face_swap.config

# =============================================================================
# DATABASE API HTTP CLIENT FUNCTIONS
# =============================================================================


# Redis and RabbitMQ functions removed - using database directly for job status

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_user_tier(user_id: str) -> str:
    """Determine user's subscription tier"""
    # You can implement this based on your subscription logic
    # For now, returning premium as default
    return "premium"



def make_db_api_request(method: str, endpoint: str, **kwargs) -> dict:
    """Make HTTP request to Database API Service"""
    url = f"{DATABASE_API_URL}{endpoint}"
    print(f"[DEBUG] Making request to {url}")

    try:
        response = requests.request(method, url, **kwargs)
        try:
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            # Log response body to aid debugging
            try:
                print(f"[ERROR] DB API {method} {url} failed: status={response.status_code}, body={response.text}")
            except Exception:
                pass
            raise e
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Database API request failed: {e}")
        return {"success": False, "message": str(e), "data": None}

def verify_user_api(user_id: str) -> bool:
    """Verify if user exists via API"""
    try:
        response = make_db_api_request('GET', f'/ai/v1/users/{user_id}/verify')
        return response.get('data', {}).get('user_exists', False) if response.get('success') else False
    except Exception as e:
        print(f"[ERROR] User verification failed: {e}")
        return False


def deduct_user_credits_api(user_id: str, amount: int) -> dict:
    """Deduct user credits via API"""
    try:
        data = {"user_id": user_id, "amount": amount}
        return make_db_api_request('POST', f'/ai/v1/users/credits/deduct', json=data)
    except Exception as e:
        print(f"[ERROR] Deduct user credits failed: {e}")
        return {"success": False, "message": str(e)}

def create_video_face_swap_api(generation_id: str, user_id: str, template_id: str) -> dict:
    """Create VideoFaceSwap record via API"""
    try:
        data = {
            "generation_id": generation_id,
            "user_id": user_id,
            "template_id": template_id
        }
        return make_db_api_request('POST', '/ai/v1/videofaceswap', json=data)
    except Exception as e:
        print(f"[ERROR] Create VideoFaceSwap failed: {e}")
        return {"success": False, "message": str(e)}

def get_video_face_swap_api(generation_id: str) -> dict:
    """Get VideoFaceSwap record via API"""
    try:
        response = make_db_api_request('GET', f'/ai/v1/videofaceswap/{generation_id}')
        if response.get("success") and response.get("data"):
            confidence_score = response["data"].get("confidence_score")
            print(f"[DEBUG] Retrieved videofaceswap record for {generation_id} with confidence_score: {confidence_score}")
        return response
    except Exception as e:
        print(f"[ERROR] Get VideoFaceSwap failed: {e}")
        return {"success": False, "message": str(e)}

def update_video_face_swap_api(generation_id: str, updates: dict) -> dict:
    """Update VideoFaceSwap record via API"""
    try:
        return make_db_api_request('PUT', f'/ai/v1/videofaceswap/{generation_id}', json=updates)
    except Exception as e:
        print(f"[ERROR] Update VideoFaceSwap failed: {e}")
        return {"success": False, "message": str(e)}

def update_detected_face_url_api(generation_id: str, detected_face_url: str) -> dict:
    """Update detected face URL via API"""
    try:
        return make_db_api_request('PUT', f'/ai/v1/videofaceswap/{generation_id}/detected-face-url', json=detected_face_url)
    except Exception as e:
        print(f"[ERROR] Update detected face URL failed: {e}")
        return {"success": False, "message": str(e)}

def update_target_url_api(generation_id: str, target_url: str) -> dict:
    """Update target URL via API"""
    try:
        return make_db_api_request('PUT', f'/ai/v1/videofaceswap/{generation_id}/target-url', json={"target_url": target_url})
    except Exception as e:
        print(f"[ERROR] Update target URL failed: {e}")
        return {"success": False, "message": str(e)}

def update_swap_url_api(generation_id: str, swap_url: str) -> dict:
    """Update swap URL via API"""
    try:
        return make_db_api_request('PUT', f'/ai/v1/videofaceswap/{generation_id}/swap-url', json={"swap_url": swap_url})
    except Exception as e:
        print(f"[ERROR] Update swap URL failed: {e}")
        return {"success": False, "message": str(e)}

def update_confidence_score_api(generation_id: str, confidence_score: float) -> dict:
    """Update confidence score via API"""
    try:
        return make_db_api_request('PUT', f'/ai/v1/videofaceswap/{generation_id}/confidence-score', json={"confidence_score": confidence_score})
    except Exception as e:
        print(f"[ERROR] Update confidence score failed: {e}")
        return {"success": False, "message": str(e)}

def update_input_file_url_api(generation_id: str, input_file_url: str) -> dict:
    """Update input_file_url via API"""
    try:
        return make_db_api_request('PUT', f'/ai/v1/videofaceswap/{generation_id}/input-file-url', json={"input_file_url": input_file_url})
    except Exception as e:
        print(f"[ERROR] Update input_file_url failed: {e}")
        return {"success": False, "message": str(e)}


# =============================================================================
# VIDEO TEMPLATES API INTEGRATION FUNCTIONS
# =============================================================================

def list_video_templates_api() -> dict:
    """List all video templates via API"""
    try:
        return make_db_api_request('GET', '/ai/v1/video-templates')
    except Exception as e:
        print(f"[ERROR] Failed to list video templates: {str(e)}")
        return {"success": False, "message": str(e), "data": None}

def get_template_info_api(template_id: str) -> dict:
    """Get template info by template_id via API"""
    try:
        return make_db_api_request('GET', f'/ai/v1/templates/{template_id}/info')
    except Exception as e:
        print(f"[ERROR] Failed to get template info for {template_id}: {str(e)}")
        return {"success": False, "message": str(e), "data": None}

# Convenience functions for video templates
def list_video_templates() -> List[Dict[str, Any]]:
    """Convenience function to list video templates"""
    response = list_video_templates_api()
    if response.get("success"):
        return response.get("data", {}).get("templates", [])
    return []

def get_template_infos(template_id: str) -> Optional[Dict[str, Any]]:
    """Convenience function to get template info"""
    response = get_template_info_api(template_id)
    if response.get("success"):
        return response.get("data")
    return None



def create_content_api(
    content_id: str,
    content_type: str,
    content_url: str,
    user_id: str,
    input_file_url: str,
    orientation: Optional[str] = None,
    dimensions: Optional[str] = None,
    duration: Optional[int] = None,
    confidence_score: Optional[float] = None,
) -> dict:
    """Create content record via API (payload aligned to DB service ContentCreate model)."""
    try:
        # Prepare data according to ContentCreate model
        data = {
            "content_id": str(content_id),
            "content_type": str(content_type),
            "content_url": str(content_url),
            "user_id": str(user_id),
            "input_file_url": str(input_file_url) if input_file_url else "",
            "orientation": str(orientation) if orientation else "",
            "dimensions": str(dimensions) if dimensions else "",
            "duration": int(duration) if duration is not None else 0,
            "confidence_score": float(confidence_score) if confidence_score is not None else 0.0,
        }

        print(f"[DEBUG] Creating content with data: {data}")
        response = make_db_api_request('POST', '/ai/v1/content', json=data)
        print(f"[DEBUG] Content creation response: {response}")
        return response
    except Exception as e:
        print(f"[ERROR] Create content failed: {e}")
        return {"success": False, "message": str(e)}

def get_ai_tool_id_api(tool_name: str) -> int:
    """Get AI tool ID via API"""
    try:
        response = make_db_api_request('GET', f'/ai/v1/ai-tools/{tool_name}/id')
        return response.get('data', {}).get('tool_id') if response.get('success') else None
    except Exception as e:
        print(f"[ERROR] Get AI tool ID failed: {e}")
        return None

def health_check_api() -> dict:
    """Check database API service health"""
    try:
        return make_db_api_request('GET', '/ai/v1/health')
    except Exception as e:
        print(f"[ERROR] Health check failed: {e}")
        return {"success": False, "message": str(e)}

# =============================================================================
# S3 CLIENT SETUP AND UTILITIES
# =============================================================================

def get_s3_client():
    """Create S3 client"""
    return boto3.client(
        's3',
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=ACCESS_KEY,
        aws_secret_access_key=SECRET_KEY,
        verify=False
    )

def upload_bytes_to_s3(file_bytes: bytes, s3_key: str, content_type: str = "image/jpeg") -> str:
    """Upload bytes directly to S3"""
    try:
        s3_client = get_s3_client()
        s3_client.put_object(
            Bucket=BUCKET_NAME,
            Key=s3_key,
            Body=file_bytes,
            ContentType=content_type
        )
        return f"{S3_ENDPOINT}/{BUCKET_NAME}/{s3_key}"
    except Exception as e:
        print(f"[ERROR] S3 upload failed: {e}")
        raise

def upload_file_to_s3(file_path: str, s3_key: str, content_type: str = "video/mp4") -> str:
    """Upload file to S3"""
    try:
        s3_client = get_s3_client()
        with open(file_path, 'rb') as f:
            s3_client.put_object(
                Bucket=BUCKET_NAME,
                Key=s3_key,
                Body=f,
                ContentType=content_type
            )
        return f"{S3_ENDPOINT}/{BUCKET_NAME}/{s3_key}"
    except Exception as e:
        print(f"[ERROR] S3 file upload failed: {e}")
        raise

def upload_video_to_s3_with_orientation(file_path: str, uid: str, content_type: str = "video/mp4") -> str:
    """Upload video to S3 with orientation-based path (vh for horizontal, vv for vertical)"""
    try:
        # Determine video orientation
        orientation = get_video_orientation(file_path)
        orientation_folder = "vh" if orientation == "horizontal" else "vv"

        # Create S3 key with orientation-based path
        s3_key = f"VFS/videos/{orientation_folder}/{uid}/result.mp4"

        s3_client = get_s3_client()
        with open(file_path, 'rb') as f:
            s3_client.put_object(
                Bucket=BUCKET_NAME,
                Key=s3_key,
                Body=f,
                ContentType=content_type
            )

        print(f"[INFO] Uploaded video to S3: {s3_key} (orientation: {orientation})")
        return f"{S3_ENDPOINT}/{BUCKET_NAME}/{s3_key}"
    except Exception as e:
        print(f"[ERROR] S3 video upload with orientation failed: {e}")
        raise

def generate_signed_url(file_name: str, expiration: int = 86400):
    """Generate signed URL for S3 objects"""
    try:
        s3_client = get_s3_client()
        signed_url = s3_client.generate_presigned_url(
            'get_object',
            Params={'Bucket': BUCKET_NAME, 'Key': f"VFS/Templates/{file_name}"},
            ExpiresIn=expiration
        )
        return signed_url
    except NoCredentialsError:
        raise HTTPException(status_code=403, detail="S3 credentials are incorrect.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_cors_headers():
    """Get CORS headers"""
    return {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type",
        "Access-Control-Expose-Headers": "Content-Disposition"
    }


def validate_user_id(user_id: str):
    """Check if the user_id exists in the erosuniverse_interface.erosapp_user table"""
    try:
        if not verify_user_api(user_id):
            raise HTTPException(status_code=403, detail="User ID is invalid or unauthorized.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error checking user ID: {str(e)}")


# =============================================================================
# BACKGROUND TASK FUNCTIONS
# =============================================================================

async def upload_detected_faces_to_s3_and_update_db(
    images_data: dict,
    generation_id: str,
    # Database operations handled via API service
):
    """Background task to upload detected faces to S3 and update database"""
    try:
        print(f"[DEBUG] Starting S3 upload for generation: {generation_id}")

        s3_urls_by_group = {}

        # Process each face group
        for group_key, image_files in images_data.items():
            if not image_files:
                continue

            group_s3_urls = []

            for image_file in image_files:
                try:
                    # Read image file
                    image_path = os.path.join(UPLOAD_FOLDER, generation_id, 'cropped_faces', image_file)

                    if os.path.exists(image_path):
                        with open(image_path, 'rb') as f:
                            image_bytes = f.read()

                        # Upload to S3
                        s3_key = f"VFS/detected-faces/{generation_id}/{group_key}/{image_file}"
                        s3_url = await asyncio.get_event_loop().run_in_executor(
                            executor,
                            upload_bytes_to_s3,
                            image_bytes,
                            s3_key,
                            "image/jpeg"
                        )

                        group_s3_urls.append(s3_url)
                        print(f"[DEBUG] Uploaded {image_file} to S3: {s3_url}")

                except Exception as e:
                    print(f"[ERROR] Failed to upload {image_file}: {e}")

            if group_s3_urls:
                s3_urls_by_group[group_key] = group_s3_urls

        # Update database
        print(f"[DEBUG] Updating database for generation: {generation_id}")

        try:
            response = update_detected_face_url_api(
                generation_id,
                json.dumps(s3_urls_by_group)
            )
            if response["success"]:
                print(f"[DEBUG] Updated database for generation {generation_id}")
            else:
                print(f"[ERROR] Failed to update database: {response['message']}")

        except Exception as e:
            print(f"[ERROR] Database update failed: {e}")

        print(f"[DEBUG] S3 upload and DB update completed for generation: {generation_id}")

    except Exception as e:
        print(f"[ERROR] Background S3 upload failed: {e}")

async def cleanup_local_files(generation_id: str):
    """Cleanup local files after processing"""
    try:
        user_dir = os.path.join(UPLOAD_FOLDER, generation_id)
        if os.path.exists(user_dir):
            shutil.rmtree(user_dir)
            print(f"[DEBUG] Cleaned up local directory: {user_dir}")
        gc.collect()
    except Exception as e:
        print(f"[ERROR] Cleanup failed for {generation_id}: {e}")

async def upload_to_s3(result_file_path: str, uid: str) -> str:
    """Upload the result file to S3 and return the URL"""
    try:
        s3_client = boto3.client(
            's3',
            endpoint_url=S3_ENDPOINT,
            aws_access_key_id=ACCESS_KEY,
            aws_secret_access_key=SECRET_KEY,
            verify=False
        )
        # Upload the file to S3 with orientation-based path
        s3_url = upload_video_to_s3_with_orientation(result_file_path, uid, "video/mp4")
        return s3_url
    except Exception as e:
        print(f"[ERROR] Failed to upload video to S3: {str(e)}")
        raise RuntimeError(f"S3 Upload failed: {str(e)}")

# =============================================================================
# FASTAPI APP SETUP
# =============================================================================

app = FastAPI(
    title="Production Video Face Swap API",
    description="Essential video face swap API with S3 integration",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"]
)

router = APIRouter()

# Global Lock for face swap queue
swap_lock = threading.Lock()

# =============================================================================
# API ENDPOINTS
# =============================================================================


@router.get("/ai/v1/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Test database connection via API service
        try:
            response = health_check_api()
            # Check if response indicates healthy status
            if response.get("status") != "healthy":
                raise Exception("Database API service is not healthy")
        except Exception as e:
            raise Exception(f"Database API service connection failed: {str(e)}")

        # Test S3 connection
        s3_client = get_s3_client()
        s3_client.head_bucket(Bucket=BUCKET_NAME)

        return JSONResponse(
            content={
                "status": "healthy",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "database": "connected",
                "s3": "connected",
                "thread_pool": "active"
            },
            status_code=200
        )
    except Exception as e:
        return JSONResponse(
            content={
                "status": "unhealthy",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "error": str(e)
            },
            status_code=503
        )



def generate_signed_url_for_video(s3_key: str, expiration: int = 3600):
    """Generate signed URL for video with inline content disposition"""
    try:
        s3_client = get_s3_client()
        signed_url = s3_client.generate_presigned_url(
            'get_object',
            Params={
                'Bucket': BUCKET_NAME,
                'Key': s3_key,
                'ResponseContentDisposition': 'inline',  # Ensures the file is displayed inline
                'ResponseContentType': 'video/mp4'  # Explicitly set content type for video files
            },
            ExpiresIn=expiration
        )
        return signed_url
    except NoCredentialsError:
        raise HTTPException(status_code=403, detail="S3 credentials are incorrect.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def generate_signed_url_for_video_with_orientation(uid: str, orientation: str, expiration: int = 3600):
    """Generate signed URL for video with orientation-based path"""
    try:
        orientation_folder = "vh" if orientation == "horizontal" else "vv"
        s3_key = f"VFS/videos/{orientation_folder}/{uid}/result.mp4"

        s3_client = get_s3_client()
        signed_url = s3_client.generate_presigned_url(
            'get_object',
            Params={
                'Bucket': BUCKET_NAME,
                'Key': s3_key,
                'ResponseContentDisposition': 'inline',
                'ResponseContentType': 'video/mp4'
            },
            ExpiresIn=expiration
        )
        return signed_url
    except NoCredentialsError:
        raise HTTPException(status_code=403, detail="S3 credentials are incorrect.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



# Update the S3 upload directory to the specified Thumbnails path
S3_THUMBNAILS_PATH = "VFS/Thumbnails/"

def generate_s3_signed_url_for_thumbnail(template_id: str) -> str:
    """Generate signed URL for the thumbnail stored in S3."""
    s3_key = f"VFS/Thumbnails/{template_id}.png"  # Updated to match .png extension

    try:
        # Generate a signed URL for the existing thumbnail in S3
        s3_client = get_s3_client()
        signed_url = s3_client.generate_presigned_url(
            'get_object',
            Params={'Bucket': BUCKET_NAME, 'Key': s3_key},
            ExpiresIn=PRE_SIGNED_URL_EXPIRATION_TIME  # URL expiry time in seconds
        )
        return signed_url
    except Exception as e:
        print(f"[ERROR] Failed to generate signed URL for thumbnail: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate signed URL for thumbnail")



# =============================================================================
# UPDATED TEMPLATE ENDPOINTS
# =============================================================================

@router.get("/ai/v1/video-templates")
def list_video_templates_with_thumbnails():
    """List available video templates with thumbnails and signed URLs from database"""
    try:
        print("[INFO] Fetching video templates from database...")

        # Get templates from database via API
        response = list_video_templates()

        templates_data = response
        db_templates = templates_data

        if not db_templates:
            return {
                "available_video_templates": [],
                "count": 0,
                "message": "No templates found in database"
            }

        video_templates = []
        s3_client = get_s3_client()

        for template in db_templates:
            try:
                template_id = template.get("template_id")
                video_url = template.get("file_url")
                thumbnail_url = template.get("thumbnail_url")

                if not template_id:
                    print(f"[WARNING] Skipping template without content_id: {template}")
                    continue

                # Generate signed URLs for video and thumbnail
                signed_video_url = None
                signed_thumbnail_url = None

                # Generate signed URL for video if content_url exists
                if video_url:
                    if video_url.startswith("https://media.erosuniverse.com"):
                        signed_video_url = video_url  # Don't convert to signed URL
                    else:
                        try:
                            # Extract S3 key from the URL dynamically
                            from urllib.parse import urlparse
                            parsed = urlparse(video_url)
                            path_parts = parsed.path.lstrip("/").split("/", 1)
                            if len(path_parts) >= 2:
                                bucket_name = path_parts[0]
                                s3_key = path_parts[1]
                                signed_video_url = s3_client.generate_presigned_url(
                                    'get_object',
                                    Params={'Bucket': bucket_name, 'Key': s3_key},
                                    ExpiresIn=PRE_SIGNED_URL_EXPIRATION_TIME
                                )
                        except Exception as video_error:
                            print(f"[WARNING] Failed to generate signed URL for video {template_id}: {video_error}")
                            signed_video_url = video_url  # Fallback to original URL

                # Generate signed URL for thumbnail if thumbnail_url exists
                if thumbnail_url:
                    if thumbnail_url.startswith("https://media.erosuniverse.com"):
                        signed_thumbnail_url = thumbnail_url  # Don't convert to signed URL
                    else:
                        try:
                            # Extract S3 key from the thumbnail URL dynamically
                            from urllib.parse import urlparse
                            parsed = urlparse(thumbnail_url)
                            path_parts = parsed.path.lstrip("/").split("/", 1)
                            if len(path_parts) >= 2:
                                bucket_name = path_parts[0]
                                s3_key = path_parts[1]
                                signed_thumbnail_url = s3_client.generate_presigned_url(
                                    'get_object',
                                    Params={'Bucket': bucket_name, 'Key': s3_key},
                                    ExpiresIn=PRE_SIGNED_URL_EXPIRATION_TIME
                                )
                        except Exception as thumb_error:
                            print(f"[WARNING] Failed to generate signed URL for thumbnail {template_id}: {thumb_error}")
                            signed_thumbnail_url = thumbnail_url  # Fallback to original URL

                video_templates.append({
                    "template_id": template_id,
                    "filename": template.get("title", f"{template_id}.mp4"),
                    "template_url": signed_video_url,
                    "thumbnail_url": signed_thumbnail_url,
                })

            except Exception as template_error:
                print(f"[WARNING] Error processing template: {template_error}")
                continue

        print(f"[INFO] Successfully fetched {len(video_templates)} templates from database")

        return {
            "available_video_templates": sorted(video_templates, key=lambda x: x.get("template_id", "")),
            "count": len(video_templates)
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"[ERROR] Failed to list video templates: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to list video templates: {str(e)}")


@router.get("/ai/v1/templates/{template_id}/info")
async def get_template_info(template_id: str):
    """Get template information from database including presigned URLs, credits, dimensions, and swap type"""
    try:
        print(f"[INFO] Fetching template info for {template_id} from database...")

        # Sanitize and validate template_id
        if not template_id:
            return JSONResponse(
                status_code=400,
                content={
                    "code": 400,
                    "error": "Template ID Required",
                    "message": "Template ID cannot be empty. Please provide a valid template ID."
                }
            )

        template_id = template_id.strip()

        # Validate UUID format
        try:
            uuid.UUID(template_id)
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={
                    "code": 400,
                    "error": "Invalid Template ID",
                    "message": "Invalid template_id format. Must be a valid UUID."
                }
            )

        # Get template from database via API
        response = get_template_infos(template_id)
        if not response:
            return JSONResponse(
                status_code=404,
                content={
                    "code": 404,
                    "error": "Template Not Found",
                    "message": f"The provided template_id does not exist or is invalid."
                }
            )

        template_data = response

        # Extract data from database
        content_url = template_data.get("file_url", "")
        thumbnail_url = template_data.get("thumbnail_url", "")
        dimensions_str = template_data.get("dimensions", "1920x1080")
        orientation = template_data.get("orientation", "horizontal")
        duration = template_data.get("duration", 0)
        title = template_data.get("title", "")

        # Parse dimensions
        try:
            if 'x' in dimensions_str:
                width, height = map(int, dimensions_str.split('x'))
            else:
                width, height = 1920, 1080  # Default values
        except Exception as dim_error:
            print(f"[WARNING] Failed to parse dimensions '{dimensions_str}': {dim_error}")
            width, height = 1920, 1080

        video_dimensions = {
            "width": width,
            "height": height,
            "channels": 3
        }

        # Generate signed URLs
        s3_client = get_s3_client()
        presigned_template_url = None
        presigned_thumbnail_url = None

        # Generate signed URL for video
        if content_url:
            if content_url.startswith("https://media.erosuniverse.com"):
                presigned_template_url = content_url  # Don't convert to signed URL
            else:
                try:
                    # Extract bucket and key dynamically from URL
                    from urllib.parse import urlparse
                    parsed = urlparse(content_url)
                    path_parts = parsed.path.lstrip("/").split("/", 1)
                    if len(path_parts) >= 2:
                        bucket_name = path_parts[0]
                        s3_key = path_parts[1]
                        presigned_template_url = s3_client.generate_presigned_url(
                            'get_object',
                            Params={
                                'Bucket': bucket_name,
                                'Key': s3_key,
                                'ResponseContentDisposition': 'inline',
                                'ResponseContentType': 'video/mp4'
                            },
                            ExpiresIn=PRE_SIGNED_URL_EXPIRATION_TIME
                        )
                except Exception as video_error:
                    print(f"[ERROR] Failed to generate signed URL for video: {video_error}")
                    presigned_template_url = content_url  # Fallback to original URL

        # Generate signed URL for thumbnail
        if thumbnail_url:
            if thumbnail_url.startswith("https://media.erosuniverse.com"):
                presigned_thumbnail_url = thumbnail_url  # Don't convert to signed URL
            else:
                try:
                    # Extract bucket and key dynamically from URL
                    from urllib.parse import urlparse
                    parsed = urlparse(thumbnail_url)
                    path_parts = parsed.path.lstrip("/").split("/", 1)
                    if len(path_parts) >= 2:
                        bucket_name = path_parts[0]
                        s3_key = path_parts[1]
                        presigned_thumbnail_url = s3_client.generate_presigned_url(
                            'get_object',
                            Params={'Bucket': bucket_name, 'Key': s3_key},
                            ExpiresIn=PRE_SIGNED_URL_EXPIRATION_TIME
                        )
                except Exception as thumb_error:
                    print(f"[ERROR] Failed to generate signed URL for thumbnail: {thumb_error}")
                    presigned_thumbnail_url = thumbnail_url  # Fallback to original URL

        print(f"[INFO] Successfully fetched template info for {template_id} from database")

        return JSONResponse(
            content={
                "template_id": template_id,
                "presigned_template_url": presigned_template_url,
                "presigned_thumbnail_url": presigned_thumbnail_url,
                "swap_type": "video-face-swap",
                "orientation": orientation,
                "dimensions": dimensions_str,
                "duration": duration,
                "title": title
            },
            status_code=200
        )

    except HTTPException:
        raise
    except Exception as e:
        print(f"[ERROR] Failed to retrieve template info: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={
                "code": 500,
                "error": "Internal Server Error",
                "message": "Failed to retrieve template information. Please try again later."
            }
        )


# =============================================================================
# ALTERNATIVE: Get single template endpoint (if you still need it)
# =============================================================================

@router.get("/ai/v1/video-templates/{template_id}")
def get_template_info_alternative(template_id: str):
    """Get a specific video template's details from database (alternative endpoint)"""
    try:
        print(f"[INFO] Fetching template {template_id} from database...")
        
        # Validate UUID format
        try:
            uuid.UUID(template_id)
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={
                    "code": 400,
                    "error": "Invalid Template ID",
                    "message": "Invalid template_id format. Must be a valid UUID."
                }
            )
        
        # Get template from database
        response = get_template_info(template_id)
        
        if not response:
            return JSONResponse(
                status_code=404,
                content={
                    "code": 404,
                    "error": "Template Not Found",
                    "message": f"Template with ID {template_id} not found."
                }
            )
        
        template_data = response
        
        # Extract and generate signed URLs
        content_url = template_data.get("file_url", "")
        thumbnail_url = template_data.get("thumbnail_url", "")
        
        s3_client = get_s3_client()
        
        # Generate signed URL for video
        presigned_video_url = None
        if content_url:
            try:
                video_key = content_url.replace(f"{S3_ENDPOINT}/{BUCKET_NAME}/", "")
                presigned_video_url = s3_client.generate_presigned_url(
                    'get_object',
                    Params={
                        'Bucket': BUCKET_NAME,
                        'Key': video_key,
                        'ResponseContentDisposition': 'inline',
                        'ResponseContentType': 'video/mp4'
                    },
                    ExpiresIn=PRE_SIGNED_URL_EXPIRATION_TIME
                )
            except Exception as e:
                print(f"[ERROR] Failed to generate video URL: {e}")
                presigned_video_url = content_url
        
        # Generate signed URL for thumbnail
        presigned_thumbnail_url = None
        if thumbnail_url:
            try:
                thumbnail_key = thumbnail_url.replace(f"{S3_ENDPOINT}/{BUCKET_NAME}/", "")
                presigned_thumbnail_url = s3_client.generate_presigned_url(
                    'get_object',
                    Params={'Bucket': BUCKET_NAME, 'Key': thumbnail_key},
                    ExpiresIn=PRE_SIGNED_URL_EXPIRATION_TIME
                )
            except Exception as e:
                print(f"[ERROR] Failed to generate thumbnail URL: {e}")
                presigned_thumbnail_url = thumbnail_url
        
        # Parse dimensions
        dimensions_str = template_data.get("dimensions", "1920x1080")
        try:
            if 'x' in dimensions_str:
                width, height = map(int, dimensions_str.split('x'))
            else:
                width, height = 1920, 1080
        except:
            width, height = 1920, 1080
        
        return JSONResponse(
            status_code=200,
            content={
                "template_id": template_id,
                "presigned_template_url": presigned_video_url,
                "presigned_thumbnail_url": presigned_thumbnail_url,
                "swap_type": "video-face-swap",
                "title": template_data.get("title", ""),
                "orientation": template_data.get("orientation", ""),
                "duration": template_data.get("duration", 0)
            }
        )
        
    except Exception as e:
        print(f"[ERROR] Failed to get template: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))



def generate_signed_url_for_image(s3_key: str, expiration: int = 3600):
    """Generate signed URL for images with inline content disposition"""
    try:
        s3_client = get_s3_client()
        signed_url = s3_client.generate_presigned_url(
            'get_object',
            Params={'Bucket': BUCKET_NAME, 'Key': s3_key, 'ResponseContentDisposition': 'inline', 'ResponseContentType': 'image/jpeg'},
            ExpiresIn=expiration,
            HttpMethod='GET'
        )
        return signed_url
    except NoCredentialsError:
        raise HTTPException(status_code=403, detail="S3 credentials are incorrect.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



def download_file_from_s3(s3_key: str, destination_path: str):
    s3_client = get_s3_client()
    try:
        os.makedirs(os.path.dirname(destination_path), exist_ok=True)
        s3_client.download_file(BUCKET_NAME, s3_key, destination_path)
    except ClientError:
        raise HTTPException(status_code=404, detail=f"Missing file from S3: {os.path.basename(destination_path)}")


executor = ThreadPoolExecutor(max_workers=32)

def s3_key_exists(s3_client, key: str) -> bool:
    try:
        s3_client.head_object(Bucket=BUCKET_NAME, Key=key)
        return True
    except ClientError:
        return False

def upload_local_preprocessing_to_s3(template_id: str):
    """Uploads local preprocessed files to S3 under uploaded_videos/template_id"""
    base_path = os.path.join(UPLOAD_FOLDER, template_id)
    s3_base = f"VFS/uploaded_videos/{template_id}/"

    s3_client = get_s3_client()
    files_to_upload = ['face_embeddings.npy', 'face_bboxes.npy', 'face_kps.npy', 'all_info.json']
    for fname in files_to_upload:
        fpath = os.path.join(base_path, fname)
        if os.path.exists(fpath):
            s3_client.upload_file(fpath, BUCKET_NAME, s3_base + fname)

    cropped_faces_path = os.path.join(base_path, "cropped_faces")
    for root, _, files in os.walk(cropped_faces_path):
        for file in files:
            full_path = os.path.join(root, file)
            rel_path = os.path.relpath(full_path, base_path)
            s3_key = f"{s3_base}{rel_path.replace(os.sep, '/')}"
            s3_client.upload_file(full_path, BUCKET_NAME, s3_key)


s3_client = boto3.client(
    "s3",
    aws_access_key_id=ACCESS_KEY,
    aws_secret_access_key=SECRET_KEY,
    endpoint_url=S3_ENDPOINT,
    region_name="us-east-1"
)

def extract_key_from_urls(url):
    parsed = urlparse(url)
    path = parsed.path
    parts = path.lstrip("/").split("/", 1)
    if parts[0] == BUCKET_NAME:
        return parts[1]
    return path.lstrip("/")

def guess_mime_type(key):
    mime_type, _ = mimetypes.guess_type(key)
    return mime_type or 'application/octet-stream'

def generate_presigned_url(key, expires=31536000):
    return s3_client.generate_presigned_url(
        'get_object',
        Params={
            'Bucket': BUCKET_NAME,
            'Key': key,
            'ResponseContentDisposition': 'attachment',  # ✅ force download
            'ResponseContentType': guess_mime_type(key)
        },
        ExpiresIn=expires
    )

def is_valid_s3_presigned_url(url):
    """Validate if the URL is a valid S3 presigned URL"""
    try:
        parsed = urlparse(url)
        # Check if it's an S3 URL (amazonaws.com domain)
        return 'sosnm1.shakticloud' in parsed.netloc
    except Exception:
        return False

async def download_video_from_s3_url(s3_url, destination_path):
    """Download video from S3 presigned URL"""
    try:
        response = requests.get(s3_url, stream=True)
        response.raise_for_status()

        # Check if it's a video file
        content_type = response.headers.get('content-type', '').lower()
        if not any(video_type in content_type for video_type in ['video/', 'application/octet-stream']):
            # Check file extension from URL
            parsed_url = urlparse(s3_url)
            file_ext = os.path.splitext(parsed_url.path)[1].lower()
            if file_ext not in ['.mp4', '.avi', '.mov', '.mkv']:
                raise ValueError("URL does not point to a valid video file")

        # Download the file
        with open(destination_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        return True
    except Exception as e:
        print(f"[ERROR] Failed to download video from S3 URL: {str(e)}")
        return False

def get_video_duration(video_path):
    """Get video duration in seconds using OpenCV"""
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None

        # Get frame count and FPS
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps == 0:
            return None

        # Calculate duration
        duration = frame_count / fps
        cap.release()

        return duration
    except Exception as e:
        print(f"[ERROR] Failed to get video duration: {str(e)}")
        return None

def get_video_orientation(video_path):
    """Get video orientation (horizontal/vertical) based on dimensions"""
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return "horizontal"  # Default to horizontal if can't determine

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        # Return "horizontal" for landscape videos, "vertical" for portrait videos
        return "horizontal" if width > height else "vertical"
    except Exception as e:
        print(f"[ERROR] Failed to get video orientation: {str(e)}")
        return "horizontal"  # Default to horizontal if error



@router.post("/ai/v1/uploadvideo/")
@router.post("/ai/v1/uploadvideo")  # Alternative endpoint without trailing slash
async def upload_video(
    background_tasks: BackgroundTasks,
    user_id: str = Form(None),
    video: Optional[UploadFile] = File(None),
    template_id: Optional[str] = Form(None),
    video_url: Optional[str] = Form(None),
    perform_nsfw_check: Optional[str] = Form(str(NSFW_CHECK_ENABLED)),
    # Database operations handled via API service
):
    try:
        
        value = str(perform_nsfw_check).lower().strip()
        if value == "true":
            perform_nsfw_check = True
        elif value == "false":
            perform_nsfw_check = False
        else:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": 400,
                    "error": "Invalid NSFW Check Parameter",
                    "message": "perform_nsfw_check must be true or false."
                }
            )

        print(perform_nsfw_check,'perform_nsfw_check value')
        print(video_url)
        print(f"[INFO] Processing video upload: user={user_id}, template={template_id}, s3_url={'provided' if video_url else 'none'}, NSFW check={perform_nsfw_check}")
        print(video,'video input')

        # =============================================================================
        # USER ID VALIDATION (UUID FORMAT)
        # =============================================================================

        if not user_id:
            return JSONResponse(
                status_code=400,
                content={
                    "code": 400,
                    "error": "Invalid User ID",
                    "message": "The 'user_id' field is required and cannot be empty."
                }
            )
        

        # Validate user_id format as UUID
        try:
            UUID(user_id)
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={
                    "code": 400,
                    "error": "Invalid User ID",
                    "message": "User ID must be a valid UUID format."
                }
            )

        # =============================================================================
        # SUBSCRIPTION AND CREDIT VALIDATION
        # =============================================================================

        # Check if user has sufficient credits
        has_sufficient_credits = await validate_user_has_sufficient_credits(user_id, CREDITS_PER_OPERATION)
        if not has_sufficient_credits:
            return JSONResponse(
                status_code=402,
                content={
                    "code": 402,
                    "error": "Insufficient Credits",
                    "message": f"You don't have enough credits. Required: {CREDITS_PER_OPERATION} credits."
                }
            )

        generation_id = str(uuid.uuid4())
        user_dir = os.path.join(UPLOAD_FOLDER, generation_id)
        os.makedirs(user_dir, exist_ok=True)
        destination_video_path = os.path.join(user_dir, "input.mp4")
        t_start = time.perf_counter()

        # Initialize variables
        thumbnail_url = None
        is_uploaded_video = False  # Flag to track if this is an uploaded video
        confidence_score = None  # Store NSFW confidence score
        # Upload response always uses full crop (all frames); no 1-fps quick crop

        # Either upload video manually, use template_id, or download from S3 URL
        input_file_url = None  # The canonical URL of the input video for DB storage
        if video is not None and video.filename != "":
            is_uploaded_video = True
            # Process uploaded video file
            filename = video.filename
            file_ext = filename.rsplit('.', 1)[-1].lower() if '.' in filename else ''
            if file_ext not in ['mp4', 'avi', 'mov', 'mkv']:
                return JSONResponse(
                    status_code=400,
                    content={"code": 400, "error": "Video format not supported", "message": "Only MP4, AVI, MOV, and MKV formats are supported."}
                )

            # Save uploaded video
            video_content = await video.read()
            with open(destination_video_path, "wb") as f:
                f.write(video_content)

            # Check video duration (max MAX_VIDEO_DURATION_SECONDS)
            duration = get_video_duration(destination_video_path)
            if duration is None:
                return JSONResponse(
                    status_code=400,
                    content={"code": 400, "error": "Video duration exceeds limit", "message": f"Please upload a video shorter than {MAX_VIDEO_DURATION_SECONDS} seconds."}
                )

            if duration > MAX_VIDEO_DURATION_SECONDS:
                return JSONResponse(
                    status_code=400,
                    content={"code": 400, "error": "Video too long", "message": f"Video duration is {duration:.1f} seconds. Maximum allowed duration is {MAX_VIDEO_DURATION_SECONDS} seconds."}
                )

            # ---------- NSFW Check for uploaded video ----------
            if perform_nsfw_check:
                try:
                    # Send video directly to NSFW API
                    with open(destination_video_path, 'rb') as video_f:
                        res = requests.post(
                            NSFW_API_URL,
                            files={"video": (f"{generation_id}.mp4", video_f, 'video/mp4')},
                            data={"check_animals": "true", "check_nsfw": "true", "check_video": "true"}
                        )
                        res.raise_for_status()
                        nsfw_response = res.json()
                        results = nsfw_response.get("results", [])

                        # Extract confidence score directly from response
                        if results and len(results) > 0:
                            detail = results[0].get("detail", {})
                            confidence_score = detail.get("confidence_score", 0.0)
                            print(f"[DEBUG] Extracted confidence_score {confidence_score} from NSFW API for uploaded video {generation_id}")
                        else:
                            print(f"[DEBUG] No results from NSFW API for uploaded video {generation_id}")

                        if not results or not all(r.get("result", False) for r in results):
                            return JSONResponse(
                                content={"code": 400, "error": "Content blocked", "message": "**Blocked by moderation**\nThis content has been blocked for violating our guidelines."},
                                status_code=400
                            )

                except Exception as e:
                    print(f"[NSFW ERROR] Video NSFW check failed: {e}")
                    return JSONResponse(
                        content={"code": 400, "error": "Content blocked", "message": "**Blocked by moderation**\nThis content has been blocked for violating our guidelines."},
                        status_code=400
                    )

            # For uploaded videos, we'll use the generation_id as template_id for processing
            processing_template_id = generation_id
            print(f"[INFO] Using uploaded video file: {filename}, duration: {duration:.1f}s")

            # Use full crop only (all frames) — no 1-fps quick crop. Run full crop + thumbnail in parallel, then return.
            loop = asyncio.get_event_loop()
            # Await full crop_faces (all frames) + thumbnail so response uses complete face data
            print(f"[INFO] Running full crop_faces (all frames) for generation_id: {generation_id}")
            t_crop_start = time.perf_counter()
            thumbnail_url, _ = await asyncio.gather(
                generate_and_upload_thumbnail(destination_video_path, generation_id),
                loop.run_in_executor(
                    faceswap_executor, crop_faces, destination_video_path, processing_template_id
                ),
            )
            t_after_full = time.perf_counter()
            elapsed = t_after_full - t_crop_start
            print(f"[TIMING] {generation_id} | full crop_faces + thumbnail done in {elapsed:.2f}s")
            log_timing("upload_video_full_crop", elapsed, generation_id=generation_id)

            # S3 upload of input video in background (non-blocking)
            async def _s3_upload_background():
                try:
                    _input_url = await loop.run_in_executor(
                        None,
                        lambda: upload_file_to_s3(
                            destination_video_path,
                            f"VFS/uploaded_videos/{generation_id}/input.mp4",
                            content_type="video/mp4"
                        ),
                    )
                    if _input_url:
                        update_input_file_url_api(generation_id, _input_url)
                    log_timing("upload_video_s3_background", time.perf_counter() - t_start, generation_id=generation_id)
                except Exception as s3e:
                    print(f"[WARNING] Failed to upload input to S3: {s3e}")
            asyncio.create_task(_s3_upload_background())

        elif video_url is not None and video_url.strip() != "":
            is_uploaded_video = True
            # Validate S3 presigned URL
            if not is_valid_s3_presigned_url(video_url):
                return JSONResponse(
                    status_code=400,
                    content={"code": 400, "error": "Invalid video URL", "message": "Please provide a valid video URL."}
                )

            # Download video from S3 URL
            download_success = await download_video_from_s3_url(video_url, destination_video_path)
            if not download_success:
                return JSONResponse(
                    status_code=400,
                    content={"code": 400, "error": "Video download failed", "message": "Failed to download video from the provided video URL. Please check if the URL is valid and accessible."}
                )

            # Check video duration (max MAX_VIDEO_DURATION_SECONDS)
            duration = get_video_duration(destination_video_path)
            if duration is None:
                return JSONResponse(
                    status_code=400,
                    content={"code": 400, "error": "Video processing failed", "message": "Unable to read video duration. Please ensure the video file is valid."}
                )

            if duration > MAX_VIDEO_DURATION_SECONDS:
                return JSONResponse(
                    status_code=400,
                    content={"code": 400, "error": "Video too long", "message": f"Video duration is {duration:.1f} seconds. Maximum allowed duration is {MAX_VIDEO_DURATION_SECONDS} seconds."}
                )

            # ---------- NSFW Check for downloaded video ----------
            if perform_nsfw_check:
                try:
                    # Send video directly to NSFW API
                    with open(destination_video_path, 'rb') as video_f:
                        res = requests.post(
                            NSFW_API_URL,
                            files={"video": (f"{generation_id}.mp4", video_f, 'video/mp4')},
                            data={"check_animals": "true", "check_nsfw": "true", "check_video": "true"}
                        )
                        res.raise_for_status()
                        nsfw_response = res.json()
                        results = nsfw_response.get("results", [])

                        # Extract confidence score directly from response
                        if results and len(results) > 0:
                            detail = results[0].get("detail", {})
                            confidence_score = detail.get("confidence_score", 0.0)
                            print(f"[DEBUG] Extracted confidence_score {confidence_score} from NSFW API for uploaded video {generation_id}")
                        else:
                            print(f"[DEBUG] No results from NSFW API for uploaded video {generation_id}")

                        if not results or not all(r.get("result", False) for r in results):
                            return JSONResponse(
                                content={"code": 400, "error": "Content blocked", "message": "**Blocked by moderation**\nThis content has been blocked for violating our guidelines."},
                                status_code=400
                            )

                except Exception as e:
                    print(f"[NSFW ERROR] Video NSFW check failed: {e}")
                    return JSONResponse(
                        content={"code": 400, "error": "Content blocked", "message": "**Blocked by moderation**\nThis content has been blocked for violating our guidelines."},
                        status_code=400
                    )

            # For S3 URL videos, we'll use the generation_id as template_id for processing
            processing_template_id = generation_id
            print(f"[INFO] Using video from S3 URL: {video_url}, duration: {duration:.1f}s")
            input_file_url = video_url

            # Run full crop_faces (all frames) + thumbnail in parallel — no quick 1-fps crop
            loop = asyncio.get_event_loop()
            print(f"[INFO] Running full crop_faces (all frames) for generation_id: {generation_id}")
            thumbnail_url, _ = await asyncio.gather(
                generate_and_upload_thumbnail(destination_video_path, generation_id),
                loop.run_in_executor(faceswap_executor, crop_faces, destination_video_path, processing_template_id),
            )
            t_after_s3 = time.perf_counter()
            elapsed = t_after_s3 - t_start
            print(f"[TIMING] {generation_id} | thumbnail and full crop_faces done in parallel: {elapsed:.2f}s")
            log_timing("upload_video_url_full_crop", elapsed, generation_id=generation_id)

        elif template_id is not None:
            # Get template info from database
            template_info = get_template_infos(template_id)
            if not template_info:
                return JSONResponse(
                    status_code=400,
                    content={"code": 400, "error": "Invalid template id", "message": "The provided template id is invalid, or the template does not exist"}
                )

            # Extract file URL from database response
            template_file_url = template_info.get("file_url", "")
            if not template_file_url:
                return JSONResponse(
                    status_code=400,
                    content={"code": 400, "error": "Invalid template id", "message": "The provided template id has no associated file URL"}
                )

            # Extract S3 key from file URL
            s3_client = get_s3_client()
            try:
                # Parse the S3 URL to extract bucket and key
                from urllib.parse import urlparse
                parsed_url = urlparse(template_file_url)
                path_parts = parsed_url.path.lstrip("/").split("/", 1)
                if len(path_parts) >= 2:
                    bucket_name = path_parts[0]
                    s3_key = path_parts[1]
                    s3_client.head_object(Bucket=bucket_name, Key=s3_key)
                    s3_client.download_file(bucket_name, s3_key, destination_video_path)
                else:
                    return JSONResponse(
                        status_code=400,
                        content={"code": 400, "error": "Invalid template id", "message": "The provided template file URL is malformed"}
                    )
            except ClientError:
                return JSONResponse(
                    status_code=400,
                    content={"code": 400, "error": "Invalid template id", "message": "The provided template id is invalid, or the template file does not exist"}
                )

            processing_template_id = template_id
            thumbnail_url = generate_s3_signed_url_for_thumbnail(template_id)
            print(f"[INFO] Using template video: {template_id}")
            # Use the file URL from database as input_file_url
            input_file_url = template_file_url

            # Set confidence score to 0 for template videos (pre-approved content)
            confidence_score = 0.0

            if perform_nsfw_check:
                try:
                    print(f"[NSFW] Getting confidence score for template video: {template_id}")
                    
                    # Send template video to NSFW API to get confidence score
                    with open(destination_video_path, 'rb') as video_f:
                        res = requests.post(
                            NSFW_API_URL,
                            files={"video": (f"{template_id}.mp4", video_f, 'video/mp4')},
                            data={"check_animals": "true", "check_nsfw": "true", "check_video": "true"}
                        )
                        res.raise_for_status()
                        nsfw_response = res.json()
                        results = nsfw_response.get("results", [])

                        # Extract confidence score from response
                        if results and len(results) > 0:
                            detail = results[0].get("detail", {})
                            confidence_score = detail.get("confidence_score", 0.0)
                            print(f"[NSFW] Extracted confidence_score {confidence_score} from NSFW API for template video {template_id}")
                        else:
                            print(f"[NSFW] No results from NSFW API for template video {template_id}, using default confidence_score 0.0")

                        # IMPORTANT: Don't block template videos based on NSFW results
                        # We only extract the confidence score for tracking purposes
                        print(f"[NSFW] Template video {template_id} processed - confidence_score: {confidence_score} (no blocking for templates)")

                except Exception as e:
                    print(f"[NSFW WARNING] Failed to get confidence score for template {template_id}: {e}")
                    # Don't fail the request, just use default confidence score
                    confidence_score = 0.0
            else:
                print(f"[NSFW] NSFW check disabled for template {template_id}, using default confidence_score 0.0")
            
            print(f"[DEBUG] Set confidence_score to {confidence_score} for template video {generation_id}")
            t_after_s3 = time.perf_counter()
            elapsed = t_after_s3 - t_start
            print(f"[TIMING] {generation_id} | to S3 (template download+thumbnail): {elapsed:.2f}s")
            log_timing("upload_video_template_s3_thumbnail", elapsed, generation_id=generation_id)

        else:
            return JSONResponse(
                status_code=400,
                content={"code": 400, "error": "Missing video input", "message": "No video file, template_id, or video URL provided."}
            )

        # Deduct credits
        # deduct_user_credits(user_id, amount=2)

        # If perform_nsfw_check is False, create a bypass flag file for logo skipping
        if not perform_nsfw_check:
            try:
                flag_file = os.path.join(user_dir, 'skip_watermark.flag')
                with open(flag_file, 'w') as f:
                    f.write('skip')  # Just a simple flag file
                print(f"[WATERMARK] Created bypass flag for {generation_id} (perform_nsfw_check=false)")
            except Exception as flag_error:
                print(f"[WARNING] Failed to create watermark bypass flag: {flag_error}")

        if is_uploaded_video:
            # For uploaded videos: file/video_url already ran full crop_faces above
            print(f"[INFO] Starting preprocessing for uploaded video: generation_id={generation_id}")

            try:
                print(f"[INFO] Processing cropped faces for generation_id: {generation_id}")
                # Always use full crop (cropped_faces) for response — no quick 1-fps preview
                detected_faces_urls, face_groups_detected = process_cropped_faces_sync(
                    processing_template_id, user_dir, generation_id,
                    preview_from_quick=False
                )

                # Check if no faces were detected
                if not face_groups_detected or len(face_groups_detected) == 0:
                    print(f"[WARNING] No faces detected in uploaded video: generation_id={generation_id}")
                    return JSONResponse(
                        status_code=400,
                        content={"code": 400, "error": "Face detection failed", "message": "No faces have been detected in the uploaded video. Please upload a video with visible faces."}
                    )

                # Save to DB
                try:
                    response = create_video_face_swap_api(
                        generation_id=generation_id,
                        user_id=user_id,
                        template_id=template_id or generation_id
                    )

                    if response["success"]:
                        # Persist input_file_url into videofaceswap using dedicated endpoint
                        try:
                            _ = update_input_file_url_api(generation_id, input_file_url or "")
                        except Exception as _e:
                            print(f"[WARNING] Failed to store input_file_url: {_e}")
                        # Update with detected faces and completion status
                        updates = {
                            "detected_face_url": json.dumps(detected_faces_urls),
                            "target_url": "",
                            "swap_url": "",
                            "finished_at": datetime.now(timezone.utc).isoformat()
                        }

                        # Add confidence score if available
                        if confidence_score is not None:
                            updates["confidence_score"] = confidence_score
                            print(f"[DEBUG] Adding confidence_score {confidence_score} to videofaceswap updates for {generation_id}")
                        else:
                            print(f"[DEBUG] No confidence_score available for {generation_id}")

                        update_response = update_video_face_swap_api(
                            generation_id=generation_id,
                            updates=updates
                        )

                        if update_response["success"]:
                            print(f"[DEBUG] Successfully updated videofaceswap with confidence_score {confidence_score} for {generation_id}")

                            # Deduct credits after successful processing
                            try:
                                credit_deduction = await deduct_user_credits(user_id, CREDITS_PER_OPERATION, "Face Swap")
                                if credit_deduction["success"]:
                                    print(f"[CREDITS] Successfully deducted {CREDITS_PER_OPERATION} credits for user {user_id}")
                                else:
                                    print(f"[CREDITS WARNING] Failed to deduct credits: {credit_deduction['message']}")
                            except Exception as credit_error:
                                print(f"[CREDITS ERROR] Credit deduction failed: {credit_error}")
                        else:
                            print(f"[ERROR] Failed to update videofaceswap: {update_response['message']}")

                        if not update_response["success"]:
                            print(f"[WARNING] Failed to update record: {update_response['message']}")
                    else:
                        raise Exception(f"Failed to create record: {response['message']}")

                except Exception as e:
                    print(f"[ERROR] Database operation failed: {e}")
                    raise HTTPException(status_code=500, detail=f"Database operation failed: {str(e)}")

                # Full crop already completed above for file upload / video_url; worker will use full_crop_done.flag

                return JSONResponse(
                    content={
                        "generation_id": generation_id,
                        "template_id": template_id,
                        "face_groups_detected": face_groups_detected,
                        "detected_faces_urls": detected_faces_urls,
                        "total_face_groups": len(face_groups_detected),
                        "status": "processing",
                        "credits": CREDITS_PER_OPERATION,
                        "thumbnail_url": thumbnail_url
                    },
                    status_code=200
                )

            except HTTPException:
                # Re-raise HTTPException (like 400 for no faces detected) without modification
                raise
            except Exception as e:
                print(f"[ERROR] Processing failed for generation_id {generation_id}: {str(e)}")

                # Save error record to DB
                try:
                    response = create_video_face_swap_api(
                        generation_id=generation_id,
                        user_id=user_id,
                        template_id=template_id or generation_id
                    )

                    if response["success"]:
                        # Update with error information
                        update_response = update_video_face_swap_api(
                            generation_id=generation_id,
                            updates={
                                "detected_face_url": json.dumps({"error": str(e)}),
                                "target_url": "",
                                "swap_url": "",
                                "finished_at": datetime.now(timezone.utc).isoformat()
                            }
                        )

                        if not update_response["success"]:
                            print(f"[WARNING] Failed to update error record: {update_response['message']}")
                    else:
                        print(f"[ERROR] Failed to create error record: {response['message']}")

                except Exception as db_err:
                    print(f"[ERROR] Database error record creation failed: {db_err}")

                return JSONResponse(
                    status_code=500,
                    content={"code": 500, "error": "Video processing failed", "message": f"Video preprocessing failed: {str(e)}"}
                )

        else:
            # For template videos, process synchronously as before
            s3_client = get_s3_client()
            s3_base = f"VFS/uploaded_videos/{processing_template_id}/"
            required_files = [s3_base + fname for fname in ['face_embeddings.npy', 'face_bboxes.npy', 'face_kps.npy', 'all_info.json']]
            all_exist = all(s3_key_exists(s3_client, key) for key in required_files)

            # Check if cropped_faces exist
            cropped_faces_exist = False
            try:
                resp = s3_client.list_objects_v2(Bucket=BUCKET_NAME, Prefix=f"{s3_base}cropped_faces/")
                cropped_faces_exist = "Contents" in resp and len(resp["Contents"]) > 0
            except Exception:
                cropped_faces_exist = False

            # === If any file missing, run crop_faces and upload ===
            if not all_exist or not cropped_faces_exist:
                print(f"[INFO] Preprocessed data missing. Generating it using crop_faces for template_id={processing_template_id}")
                crop_faces(destination_video_path, processing_template_id)
                upload_local_preprocessing_to_s3(processing_template_id)

            # === Download all required files from S3 ===
            for file_name in ['face_embeddings.npy', 'face_bboxes.npy', 'face_kps.npy', 'all_info.json']:
                s3_key = s3_base + file_name
                destination_path = os.path.join(user_dir, file_name)
                s3_client.download_file(Bucket=BUCKET_NAME, Key=s3_key, Filename=destination_path)

            # === Process cropped_faces ===
            detected_faces_urls, face_groups_detected = process_cropped_faces_sync(
                processing_template_id, user_dir, generation_id
            )

            # Check if no faces were detected for template videos too
            if not face_groups_detected or len(face_groups_detected) == 0:
                print(f"[WARNING] No faces detected in template video: template_id={processing_template_id}")
                return JSONResponse(
                    status_code=400,
                    content={"code": 400, "error": "Face detection failed", "message": "No faces have been detected in the selected template video. Please choose a different template."}
                )

            # === Save to DB ===
            try:
                response = create_video_face_swap_api(
                    generation_id=generation_id,
                    user_id=user_id,
                    template_id=template_id or generation_id
                )

                if response["success"]:
                    # Persist input_file_url into videofaceswap using dedicated endpoint
                    try:
                        _ = update_input_file_url_api(generation_id, input_file_url or "")
                    except Exception as _e:
                        print(f"[WARNING] Failed to store input_file_url: {_e}")
                    # Update with detected faces
                    updates = {
                        "detected_face_url": json.dumps(detected_faces_urls),
                        "target_url": "",
                        "swap_url": "",
                        "finished_at": None
                    }

                    # Add confidence score if available
                    if confidence_score is not None:
                        updates["confidence_score"] = confidence_score
                        print(f"[DEBUG] Adding confidence_score {confidence_score} to videofaceswap updates for {generation_id}")
                    else:
                        print(f"[DEBUG] No confidence_score available for {generation_id}")

                    update_response = update_video_face_swap_api(
                        generation_id=generation_id,
                        updates=updates
                    )

                    if update_response["success"]:
                        print(f"[DEBUG] Successfully updated videofaceswap with confidence_score {confidence_score} for {generation_id}")

                        # Deduct credits after successful processing
                        try:
                            credit_deduction = await deduct_user_credits(user_id, CREDITS_PER_OPERATION, "Face Swap")
                            if credit_deduction["success"]:
                                print(f"[CREDITS] Successfully deducted {CREDITS_PER_OPERATION} credits for user {user_id}")
                            else:
                                print(f"[CREDITS WARNING] Failed to deduct credits: {credit_deduction['message']}")
                        except Exception as credit_error:
                            print(f"[CREDITS ERROR] Credit deduction failed: {credit_error}")
                    else:
                        print(f"[ERROR] Failed to update videofaceswap: {update_response['message']}")

                    if not update_response["success"]:
                        print(f"[WARNING] Failed to update record: {update_response['message']}")
                else:
                    raise Exception(f"Failed to create record: {response['message']}")

            except Exception as e:
                print(f"[ERROR] Database operation failed: {e}")
                raise HTTPException(status_code=500, detail=f"Database operation failed: {str(e)}")

            return JSONResponse(
                content={
                    "generation_id": generation_id,
                    "template_id": template_id,
                    "face_groups_detected": face_groups_detected,
                    "detected_faces_urls": detected_faces_urls,
                    "total_face_groups": len(face_groups_detected),
                    "status": "processing",
                    "credits": CREDITS_PER_OPERATION,
                    "thumbnail_url": thumbnail_url
                },
                status_code=200
            )

    except HTTPException:
        raise
    except Exception as e:
        print(f"[ERROR] {str(e)}")
        return JSONResponse(
            status_code=500,
            content={"code": 500, "error": "Server error", "message": str(e)}
        )


def process_cropped_faces_sync(
    processing_template_id: str,
    user_dir: str,
    generation_id: str,
    preview_from_quick: bool = False,
):
    """
    Process cropped faces synchronously - handles both S3 and local files.
    When preview_from_quick=True, read from cropped_faces_quick (1 fps preview) for fast response.
    """
    s3_client = get_s3_client()
    subdir = "cropped_faces_quick" if preview_from_quick else "cropped_faces"
    cropped_faces_dir = os.path.join(user_dir, subdir)

    # Check if we have local cropped faces directory
    if os.path.exists(cropped_faces_dir) and os.path.isdir(cropped_faces_dir):
        # Process local files
        print(f"[INFO] Processing local cropped faces in: {cropped_faces_dir}")
        group_to_image = {}

        # Walk through local directory
        for root, _, files in os.walk(cropped_faces_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    file_path = os.path.join(root, file)
                    relative_path = os.path.relpath(file_path, cropped_faces_dir)
                    parts = relative_path.split(os.sep)

                    if len(parts) >= 2:
                        group_name = parts[0]
                        image_name = parts[1]
                        file_size = os.path.getsize(file_path)
                        group_to_image.setdefault(group_name, []).append((file_path, file_size))
    elif preview_from_quick:
        # Preview requested but no quick crop dir yet (or empty)
        group_to_image = {}
    else:
        # Process from S3
        print(f"[INFO] Processing cropped faces from S3 for template: {processing_template_id}")
        s3_base = f"VFS/uploaded_videos/{processing_template_id}/"
        prefix = f"{s3_base}cropped_faces/"
        paginator = s3_client.get_paginator("list_objects_v2")
        pages = paginator.paginate(Bucket=BUCKET_NAME, Prefix=prefix)

        group_to_image = {}
        for page in pages:
            for obj in page.get("Contents", []):
                key = obj["Key"]
                parts = key.split('/')
                if len(parts) >= 6:
                    group_name = parts[4]
                    image_name = parts[5]
                    group_to_image.setdefault(group_name, []).append((key, obj["Size"]))

    detected_faces_urls = {}
    face_groups_detected = {}

    def handle_group_image(group_name: str, selected_item: str, image_name: str, is_local: bool):
        try:
            if is_local:
                # Handle local file
                local_path = selected_item
                new_s3_key = f"VFS/detected-faces/{generation_id}/cropped_faces/{group_name}/{image_name}"

                # Upload to S3
                s3_client.upload_file(local_path, BUCKET_NAME, new_s3_key)
                signed_url = generate_signed_url_for_image(new_s3_key)
                return group_name, signed_url, len(group_to_image[group_name]), None
            else:
                # Handle S3 file
                s3_key = selected_item
                dst_group_dir = os.path.join(user_dir, "cropped_faces", group_name)
                os.makedirs(dst_group_dir, exist_ok=True)
                local_dst = os.path.join(dst_group_dir, image_name)

                # Download from S3
                s3_client.download_file(BUCKET_NAME, s3_key, local_dst)

                # Re-upload to new location
                new_s3_key = f"VFS/detected-faces/{generation_id}/cropped_faces/{group_name}/{image_name}"
                s3_client.upload_file(local_dst, BUCKET_NAME, new_s3_key)
                signed_url = generate_signed_url_for_image(new_s3_key)
                return group_name, signed_url, len(group_to_image[group_name]), None
        except Exception as e:
            return group_name, None, 0, str(e)

    futures = []
    for group_name, images in group_to_image.items():
        if not images:
            continue

        # Select largest image in the group
        selected_item, _ = max(images, key=lambda x: x[1])
        image_name = os.path.basename(selected_item)

        # Determine if we're processing local or S3 files
        is_local = isinstance(selected_item, str) and os.path.exists(selected_item)

        futures.append(executor.submit(handle_group_image, group_name, selected_item, image_name, is_local))

    for future in as_completed(futures):
        group_name, signed_url, count, error = future.result()
        if error:
            print(f"[ERROR] Group {group_name} failed: {error}")
            continue
        detected_faces_urls[group_name] = signed_url
        face_groups_detected[group_name] = count

    return detected_faces_urls, face_groups_detected

# Keep all your existing functions unchanged
async def generate_and_upload_thumbnail(video_path: str, generation_id: str) -> str:
    """
    Generate a high-quality thumbnail from video and upload to S3

    Args:
        video_path: Path to the video file
        generation_id: Unique identifier for this generation

    Returns:
        Signed URL for the uploaded thumbnail
    """
    import cv2
    from PIL import Image
    import io

    try:
        # Open video file
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise Exception("Could not open video file")

        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        # Seek to a frame around 10% of the video or 2 seconds, whichever is smaller
        target_time = min(2.0, total_frames / fps * 0.1)
        target_frame = int(target_time * fps)

        # Set the frame position
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)

        # Read the frame
        ret, frame = cap.read()
        cap.release()

        if not ret:
            raise Exception("Could not read frame from video")

        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Convert to PIL Image for better quality processing
        pil_image = Image.fromarray(frame_rgb)

        # Resize to create a high-quality thumbnail (maintain aspect ratio)
        # Target size: 1280x720 for good quality
        target_width = 1280
        target_height = 720

        # Calculate dimensions maintaining aspect ratio
        original_width, original_height = pil_image.size
        aspect_ratio = original_width / original_height

        if aspect_ratio > target_width / target_height:
            # Wide image
            new_width = target_width
            new_height = int(target_width / aspect_ratio)
        else:
            # Tall image
            new_height = target_height
            new_width = int(target_height * aspect_ratio)

        # Resize with high-quality resampling
        thumbnail = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)

        # Save to bytes buffer with high quality
        img_buffer = io.BytesIO()
        thumbnail.save(img_buffer, format='JPEG', quality=95, optimize=True)
        img_buffer.seek(0)

        # Upload to S3
        s3_client = get_s3_client()
        thumbnail_key = f"VFS/thumbnails/{generation_id}.jpg"

        s3_client.upload_fileobj(
            img_buffer,
            BUCKET_NAME,
            thumbnail_key,
            ExtraArgs={
                'ContentType': 'image/jpeg',
                'CacheControl': 'max-age=31536000'  # Cache for 1 year
            }
        )

        # Generate signed URL
        signed_url = s3_client.generate_presigned_url(
            'get_object',
            Params={'Bucket': BUCKET_NAME, 'Key': thumbnail_key},
            ExpiresIn=3600 * 24 * 7  # 7 days
        )

        print(f"[INFO] Thumbnail generated and uploaded for generation_id: {generation_id}")
        return signed_url

    except Exception as e:
        print(f"[ERROR] Failed to generate thumbnail: {str(e)}")
        # Return None or a default thumbnail URL if generation fails
        return None



# Global variables for model
global_face_detector = None
model_lock = threading.Lock()


# ============= CLEANUP SERVICE =============
class FolderCleanupService:
    def __init__(self, folder_path, cleanup_interval_minutes=30, max_file_age_minutes=60):
        """
        Initialize the cleanup service

        Args:
            folder_path: Path to the folder to clean up
            cleanup_interval_minutes: How often to run cleanup (default: 30 minutes)
            max_file_age_minutes: Maximum age of files to keep (default: 60 minutes)
        """
        self.folder_path = Path(folder_path)
        self.cleanup_interval = cleanup_interval_minutes * 60  # Convert to seconds
        self.max_file_age = max_file_age_minutes * 60  # Convert to seconds
        self.cleanup_thread = None
        self.stop_event = threading.Event()
        self.running = False

    def cleanup_folder(self):
        """Clean up old files in the specified folder"""
        try:
            if not self.folder_path.exists():
                print(f"[CLEANUP] Folder {self.folder_path} does not exist")
                return

            current_time = time.time()
            files_deleted = 0
            total_size_freed = 0

            print(f"[CLEANUP] Starting cleanup of {self.folder_path}")

            # Walk through all files in the folder and subfolders
            for root, dirs, files in os.walk(self.folder_path):
                for file in files:
                    file_path = Path(root) / file
                    try:
                        # Get file modification time
                        file_mtime = file_path.stat().st_mtime
                        file_age = current_time - file_mtime

                        # Delete if file is older than max_file_age
                        if file_age > self.max_file_age:
                            file_size = file_path.stat().st_size
                            file_path.unlink()  # Delete the file
                            files_deleted += 1
                            total_size_freed += file_size

                            age_minutes = file_age / 60
                            print(f"[CLEANUP] Deleted: {file_path.name} (age: {age_minutes:.1f} minutes)")

                    except (OSError, FileNotFoundError) as e:
                        print(f"[CLEANUP ERROR] Could not delete {file_path}: {e}")
                        continue

            # Clean up empty directories
            empty_dirs_removed = 0
            for root, dirs, files in os.walk(self.folder_path, topdown=False):
                for dir_name in dirs:
                    dir_path = Path(root) / dir_name
                    try:
                        if dir_path != self.folder_path and not any(dir_path.iterdir()):
                            dir_path.rmdir()
                            empty_dirs_removed += 1
                            print(f"[CLEANUP] Removed empty directory: {dir_path}")
                    except OSError:
                        # Directory not empty or permission error
                        continue

            # Log cleanup summary
            size_mb = total_size_freed / (1024 * 1024)
            print(f"[CLEANUP] Completed: {files_deleted} files deleted, "
                  f"{empty_dirs_removed} empty dirs removed, "
                  f"{size_mb:.2f} MB freed")

        except Exception as e:
            print(f"[CLEANUP ERROR] Cleanup failed: {e}")

    def _cleanup_worker(self):
        """Background worker that runs cleanup periodically"""
        print(f"[CLEANUP] Service started - cleaning {self.folder_path} every {self.cleanup_interval/60:.1f} minutes")

        while not self.stop_event.wait(self.cleanup_interval):
            if not self.stop_event.is_set():
                try:
                    self.cleanup_folder()
                except Exception as e:
                    print(f"[CLEANUP ERROR] Worker error: {e}")

        print("[CLEANUP] Service stopped")

    def start(self):
        """Start the cleanup service"""
        if self.running:
            print("[CLEANUP] Service already running")
            return

        self.stop_event.clear()
        self.cleanup_thread = threading.Thread(target=self._cleanup_worker, daemon=True)
        self.cleanup_thread.start()
        self.running = True
        print("[CLEANUP] Service started")

    def stop(self):
        """Stop the cleanup service"""
        if not self.running:
            print("[CLEANUP] Service not running")
            return

        print("[CLEANUP] Stopping service...")
        self.stop_event.set()
        if self.cleanup_thread:
            self.cleanup_thread.join(timeout=5)
        self.running = False
        print("[CLEANUP] Service stopped")

# Global cleanup service
cleanup_service = None

def start_cleanup_service():
    """Start the cleanup service for uploaded_videos folder"""
    global cleanup_service

    if cleanup_service is not None:
        print("[CLEANUP] Service already running")
        return

    try:

        upload_folder = "./uploaded_videos"

        cleanup_service = FolderCleanupService(
            folder_path=upload_folder,
            cleanup_interval_minutes=30,
            max_file_age_minutes=60
        )
        cleanup_service.start()

        # Run initial cleanup
        cleanup_service.cleanup_folder()

        print(f"[CLEANUP] Cleanup service started for folder: {upload_folder}")

    except Exception as e:
        print(f"[CLEANUP ERROR] Failed to start cleanup service: {e}")

def stop_cleanup_service():
    """Stop the cleanup service"""
    global cleanup_service
    if cleanup_service:
        cleanup_service.stop()
        cleanup_service = None

# ============= END CLEANUP SERVICE =============
class _HostedFaceDetector:
    """Thin wrapper: .detect(img, input_size=...) calls hosted Triton arcface (RetinaFace) detection."""

    def detect(self, img, input_size=None):
        det, kpss = infer_resnetface_detection(img)
        return det, kpss


def initialize_face_detector():
    global global_face_detector

    if global_face_detector is not None:
        return global_face_detector

    with model_lock:
        if global_face_detector is not None:
            return global_face_detector
        try:
            dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
            infer_resnetface_detection(dummy_img)
            global_face_detector = _HostedFaceDetector()
            print("[INFO] Face detector initialized (hosted Triton arcface)")
            return global_face_detector
        except Exception as e:
            global_face_detector = None
            raise

def extract_confidence_score(results):
    """
    Extract confidence_score from NSFW API response.
    Handles:
      - direct confidence_score
      - face recognition confidence
    """
    # If input is a dict with a "results" key, unwrap it
    if isinstance(results, dict) and "results" in results:
        results = results["results"]

    # If input is a string (JSON), try to parse it
    if isinstance(results, str):
        import json
        try:
            results = json.loads(results)
            if "results" in results:
                results = results["results"]
        except Exception:
            return None

    # Must be a list at this point
    if not isinstance(results, list):
        return None

    for r in results:
        detail = r.get("detail", {})

        # Case 1: direct confidence_score field
        if isinstance(detail, dict) and "confidence_score" in detail and detail["confidence_score"] is not None:
            return detail["confidence_score"]

        # Case 2: face recognition confidence
        if isinstance(detail, dict) and detail.get("content_type") == "face":
            recognized = detail.get("details", {}).get("recognized", [])
            if recognized and isinstance(recognized[0], dict) and "confidence" in recognized[0]:
                return recognized[0]["confidence"]

    return None




@router.post('/ai/v1/uploadnewfaces/{uid}/')
async def upload_new_faces_missing_group_id(uid: str):
    """Handle requests missing group_id parameter"""
    return JSONResponse(
        status_code=400,
        content={
            "code": 400,
            "error": "Group ID Required",
            "message": "The 'group_id' parameter is required and cannot be empty."
        }
    )


@router.post('/ai/v1/uploadtargetface/{uid}')
async def upload_target_face(
    uid: str,
    file: UploadFile = File(None),
    perform_nsfw_check: Optional[bool] = Form(NSFW_CHECK_ENABLED),
):
    temp_path = None

    try:
        print(f"[INFO] Uploading target face for generation={uid}")

        # Check if file is empty
        if file is None or len(await file.read()) == 0:
            return JSONResponse(
                content={"code": 400, "error": "Image Required", "message": "The target face image file is required and cannot be empty."},
                status_code=400
            )
        await file.seek(0)
        file_content = await file.read()

        # ---------- Validate file type ----------
        if file.filename:
            extension = file.filename.rsplit('.', 1)[-1].lower()
            if extension not in ['jpg', 'jpeg', 'png']:
                return JSONResponse(
                    status_code=400,
                    content={
                        "code": 400,
                        "error": "Invalid Image Format",
                        "message": "Unsupported file type. Only JPG and PNG image formats are allowed."
                    }
                )

        # ---------- NSFW Check ----------
        if perform_nsfw_check:
            try:
                filename = os.path.basename(file.filename)
                temp_nsfw_path = os.path.join(UPLOAD_FOLDER, f"nsfw_{filename}")
                with open(temp_nsfw_path, "wb") as f:
                    f.write(file_content)
                with open(temp_nsfw_path, 'rb') as img_f:
                    res = requests.post(
                        NSFW_API_URL,
                        files={"images": (filename, img_f, 'image/jpeg')},
                        data={"check_animals": "true", "check_nsfw": "true", "check_up_image": "true"}
                    )
                    res.raise_for_status()
                    nsfw_response = res.json()
                    results = nsfw_response.get("results", [])
                    # confidence_score = extract_confidence_score(results)

                os.remove(temp_nsfw_path)

                if not results or not all(r.get("result", False) for r in results):
                    return JSONResponse(
                        content={"code": 400, "error": "Content blocked", "message": "**Blocked by moderation**\nThis content has been blocked for violating our guidelines."},
                        status_code=400
                    )
            except Exception as e:
                print(f"[NSFW ERROR] {e}")
                if 'temp_nsfw_path' in locals() and os.path.exists(temp_nsfw_path):
                    os.remove(temp_nsfw_path)
                return JSONResponse(
                    content={"code": 400, "error": "Content blocked", "message": "**Blocked by moderation**\nThis content has been blocked for violating our guidelines."},
                    status_code=400
                )

        # ---------- Validate generation_id ----------
        try:
            response = get_video_face_swap_api(uid)
            if not response["success"]:
                return JSONResponse(
                    status_code=400,
                    content={"code": 400, "error": "Invalid generation ID", "message": "Invalid generation ID"}
                )
            record_data = response["data"]
        except Exception as e:
            print(f"[ERROR] Failed to get VideoFaceSwap record: {e}")
            return JSONResponse(
                status_code=400,
                content={"code": 400, "error": "Invalid generation ID", "message": "Invalid generation ID"}
            )

        # ---------- Load and preprocess image ----------
        temp_path = os.path.join(UPLOAD_FOLDER, f"temp_{uid}.jpg")
        with open(temp_path, "wb") as f:
            f.write(file_content)

        del file_content
        gc.collect()

        img = cv2.imread(temp_path)
        if img is None:
            return JSONResponse(
                status_code=400,
                content={"code": 400, "error": "Image loading failed", "message": "Failed to load image for face detection"}
            )

        # Letterbox to same shape as crop_faces (1080x1920) so Triton gets identical input and returns faces
        TARGET_H, TARGET_W = 1080, 1920
        orig_h, orig_w = img.shape[:2]
        im_ratio = float(orig_h) / orig_w
        model_ratio = float(TARGET_H) / TARGET_W
        if im_ratio > model_ratio:
            new_h, new_w = TARGET_H, int(TARGET_H / im_ratio)
        else:
            new_w, new_h = TARGET_W, int(TARGET_W * im_ratio)
        img_det = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        det_canvas = np.zeros((TARGET_H, TARGET_W, 3), dtype=np.uint8)
        det_canvas[:new_h, :new_w] = img_det
        img = det_canvas
        print(f"[INFO] Letterboxed target face image to {TARGET_W}x{TARGET_H} for detection (same as crop_faces)")

        # ---------- Face detection: Python client (same as crop_faces), batch shape (1, 1080, 1920, 3) ----------
        from face_swap.triton_resnetface_python_client import infer_resnetface_python_single
        from face_swap.config import TRITON_DETECTION_EMBEDDING_2_URL
        det_start = time.time()
        try:
            out = infer_resnetface_python_single(img, url=TRITON_DETECTION_EMBEDDING_2_URL)
        except Exception as e:
            print(f"[DETECTION ERROR] arcface detection failed: {e}")
            return JSONResponse(
                status_code=500,
                content={"code": 500, "error": "Face detection failed", "message": "Face detection service unavailable"}
            )
        detection_time = time.time() - det_start
        log_timing("upload_target_face_detection", detection_time, uid=uid)

        bboxes = out.get("bboxes")
        if bboxes is None or len(bboxes) == 0:
            return JSONResponse(
                status_code=400,
                content={"code": 400, "error": "No faces detected", "message": "No faces detected in the uploaded image"}
            )

        # ---------- Process detected faces: 35% expansion on all sides for full face crop ----------
        img_h, img_w = img.shape[:2]
        uploaded_face_urls = []
        for idx in range(len(bboxes)):
            bbox = bboxes[idx]
            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            h, w = (y2 - y1), (x2 - x1)
            if w <= 80 or h <= 80:
                continue
            margin_y = int(h * 0.35)
            margin_x = int(w * 0.35)
            y1 = max(0, y1 - margin_y)
            y2 = min(img_h, y2 + margin_y)
            x1 = max(0, x1 - margin_x)
            x2 = min(img_w, x2 + margin_x)
            face_img = img[y1:y2, x1:x2]

            if face_img.size == 0 or face_img.shape[0] < 50 or face_img.shape[1] < 50:
                print(f"[WARNING] Cropped face {idx} too small ({face_img.shape[1]}x{face_img.shape[0]}), skipping")
                continue

            timestamp = int(time.time())
            face_filename = f"target_face_{uid}_face_{idx}_{timestamp}.jpg"
            face_path = os.path.join(UPLOAD_FOLDER, face_filename)
            cv2.imwrite(face_path, face_img, [cv2.IMWRITE_JPEG_QUALITY, 95])

            print(f"[INFO] Saved face {idx} with dimensions {face_img.shape[1]}x{face_img.shape[0]}")

            s3_key = f"VFS/target-faces/{uid}/{face_filename}"

            def upload_to_s3():
                with open(face_path, 'rb') as f:
                    return upload_bytes_to_s3(f.read(), s3_key, "image/jpeg")

            s3_stored_url = await asyncio.get_event_loop().run_in_executor(executor, upload_to_s3)
            uploaded_face_urls.append(s3_stored_url)

            if os.path.exists(face_path):
                os.remove(face_path)

        # Check if we got any valid faces
        if len(uploaded_face_urls) == 0:
            return JSONResponse(
                status_code=400,
                content={"code": 400, "error": "No valid faces", "message": "No valid faces could be extracted from the image"}
            )

        # ---------- Generate signed URLs ----------
        signed_face_urls = []
        for url in uploaded_face_urls:
            s3_key = url.split(f"{S3_ENDPOINT}/{BUCKET_NAME}/")[-1]
            signed_url = get_s3_client().generate_presigned_url(
                'get_object',
                Params={'Bucket': BUCKET_NAME, 'Key': s3_key},
                ExpiresIn=PRE_SIGNED_URL_EXPIRATION_TIME
            )
            signed_face_urls.append(signed_url)

        # ---------- Update DB ----------
        try:
            response = update_target_url_api(uid, json.dumps({"faces": uploaded_face_urls}))
            if not response["success"]:
                print(f"[WARNING] Failed to update target URL: {response['message']}")
        except Exception as e:
            print(f"[ERROR] Failed to update target URL: {e}")

        return JSONResponse(
            content={
                "message": f"Successfully uploaded {len(uploaded_face_urls)} faces with enhanced context",
                "generation_id": uid,
                "target_face_urls": uploaded_face_urls,
                "signed_target_face_urls": signed_face_urls,
                "status": "ready_for_swap"
            },
            status_code=200,
            headers=get_cors_headers()
        )

    except HTTPException:
        raise
    except Exception as e:
        print(f"[ERROR] Target face upload failed: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={"code": 500, "error": "Internal server error", "message": "Internal Server Error"}
        )

    finally:
        try:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
            if 'img' in locals():
                del img
            gc.collect()
        except Exception as cleanup_error:
            print(f"[WARNING] Cleanup error: {cleanup_error}")

# Modified startup function to include cleanup service



@router.post('/ai/v1/uploadnewfaces/{uid}/{group_id}')
async def upload_new_faces(
    uid: str,
    group_id: str,
    background_tasks: BackgroundTasks,
    image_url: Optional[str] = Form(None),
    perform_nsfw_check: Optional[bool] = Form(NSFW_CHECK_ENABLED)
):
    """Upload new face via signed URL with face detection validation"""
    temp_file = None

    try:
        print(f"[INFO] Uploading new face via URL: generation={uid}, group={group_id}, NSFW check={perform_nsfw_check}")
        if image_url is None or image_url.strip() == "":
            return JSONResponse(
                content={
                    "code": 400,
                    "error": "Image Required",
                    "message": "The face image url is required and cannot be empty."
                },
                status_code=400
            )
        # === STEP 1: Download image from signed URL ===
        try:
            response = http_requests.get(image_url, timeout=10)
            response.raise_for_status()
            file_content = response.content

            if not response.headers.get("content-type", "").startswith("image/"):
                return JSONResponse(
                    content={
                        "code": 400,
                        "error": "Invalid Image URL",
                        "message": "The provided URL does not point to a valid image."
                    },
                    status_code=400
                )
        except Exception as e:
            print(f"[ERROR] Failed to download image from URL: {str(e)}")
            return JSONResponse(
                content={
                    "code": 400,
                    "error": "Image Download Failed",
                    "message": "Failed to download image from the provided URL. Please check if the URL is valid and accessible."
                },
                status_code=400
            )

        # === STEP 2: NSFW VALIDATION ===
        if perform_nsfw_check:
            try:
                filename = f"{uid}_{group_id}.jpg"
                temp_file = os.path.join(UPLOAD_FOLDER, filename)

                with open(temp_file, "wb") as buffer:
                    buffer.write(file_content)

                with open(temp_file, 'rb') as img_file:
                    api_response = http_requests.post(
                        NSFW_API_URL,
                        files={"images": (filename, img_file, 'image/jpeg')},
                        data={"check_animals": "true", "check_nsfw": "true", "check_up_image": "true"}
                    )
                    api_response.raise_for_status()
                    api_json = api_response.json()

                results = api_json.get("results", [])

                if not results or not all(r.get("result", False) for r in results):
                    if os.path.exists(temp_file):
                        os.remove(temp_file)
                    return JSONResponse(
                        content={
                            "code": 400,
                            "error": "Content Blocked",
                            "message": "**Blocked by moderation**\nThis content has been blocked for violating our guidelines."
                        },
                        status_code=400
                    )

            except Exception as e:
                print(f"[ERROR] NSFW check failed: {str(e)}")
                if temp_file and os.path.exists(temp_file):
                    os.remove(temp_file)
                return JSONResponse(
                    content={
                        "code": 400,
                        "error": "Content Blocked",
                        "message": "**Blocked by moderation**\nThis content has been blocked for violating our guidelines."
                    },
                    status_code=400
                )

        # === STEP 3: Validate generation_id ===
        try:
            response = get_video_face_swap_api(uid)
            if not response["success"]:
                return JSONResponse(
                    status_code=400,
                    content={
                        "code": 400,
                        "error": "Invalid Generation ID",
                        "message": "Invalid generation ID. Please check and try again."
                    }
                )
            record_data = response["data"]
        except Exception as e:
            print(f"[ERROR] Failed to get VideoFaceSwap record: {e}")
            return JSONResponse(
                status_code=400,
                content={
                    "code": 400,
                    "error": "Invalid Generation ID",
                    "message": "Invalid generation ID. Please check and try again."
                }
            )

        # === STEP 4: Validate group_id ===
        all_info_path = os.path.join(UPLOAD_FOLDER, uid, 'all_info.json')
        if not os.path.exists(all_info_path):
            return JSONResponse(
                status_code=400,
                content={
                    "code": 400,
                    "error": "Missing Face Info",
                    "message": "Face information not found for this generation. Please re-upload your video."
                }
            )

        with open(all_info_path, 'r') as f:
            all_info = json.load(f)

        max_groups = int(all_info.get("max_groups", 0))
        if int(group_id) >= max_groups:
            return JSONResponse(
                status_code=400,
                content={
                    "code": 400,
                    "error": "Invalid Group ID",
                    "message": f"Invalid group ID {group_id}. Only groups 0 to {max_groups - 1} are available for this video."
                }
            )

        # === STEP 5: FACE DETECTION + EMBEDDING via arcface (same module/URL as uploadvideo) ===
        print(f"[VALIDATION] Starting face detection (arcface) for group {group_id}")

        # Create temp file if not exists (for non-NSFW path)
        if not temp_file:
            temp_file = os.path.join(UPLOAD_FOLDER, f"{uid}_{group_id}.jpg")
            with open(temp_file, "wb") as buffer:
                buffer.write(file_content)

        img = cv2.imread(temp_file)
        if img is None:
            if os.path.exists(temp_file):
                os.remove(temp_file)
            return JSONResponse(
                status_code=400,
                content={
                    "code": 400,
                    "error": "Invalid Image",
                    "message": "Failed to load the image. Please ensure it's a valid image file."
                }
            )

        h, w = img.shape[:2]
        print(f"[VALIDATION] Image dimensions: {w}x{h}")

        from face_swap.triton_resnetface_python_client import infer_resnetface_python_single
        from face_swap.config import TRITON_DETECTION_EMBEDDING_2_URL
        face_detected = False
        from_padded = False
        bbox_save = None
        kps_save = None
        det_score_save = 0.0
        embedding_save = None

        try:
            out = infer_resnetface_python_single(img, url=TRITON_DETECTION_EMBEDDING_2_URL)
            bboxes, keypoints, embeddings = out["bboxes"], out["keypoints"], out["embeddings"]
            if len(bboxes) > 0:
                face_detected = True
                bbox_save = bboxes[0, 0:4].tolist()
                kps_save = keypoints[0].tolist()
                det_score_save = float(bboxes[0, 4])
                embedding_save = embeddings[0].tolist()
                print(f"[VALIDATION] Face detected via arcface")
        except Exception as e:
            print(f"[VALIDATION] arcface failed: {e}")

        if not face_detected:
            print("[VALIDATION] No face in original image, trying with padding...")
            try:
                padding = 50
                padded_img = cv2.copyMakeBorder(
                    img, padding, padding, padding, padding,
                    cv2.BORDER_CONSTANT, value=[128, 128, 128]
                )
                out = infer_resnetface_python_single(padded_img, url=TRITON_DETECTION_EMBEDDING_2_URL)
                bboxes, keypoints, embeddings = out["bboxes"], out["keypoints"], out["embeddings"]
                if len(bboxes) > 0:
                    face_detected = True
                    from_padded = True
                    bbox_save = (bboxes[0, 0:4] - padding).tolist()
                    kps_save = (np.array(keypoints[0]) - padding).tolist()
                    det_score_save = float(bboxes[0, 4])
                    embedding_save = embeddings[0].tolist()
                    print("[VALIDATION] Face detected in padded image")
            except Exception as e:
                print(f"[VALIDATION] Padded arcface failed: {e}")

        del img
        if os.path.exists(temp_file):
            os.remove(temp_file)
        gc.collect()

        if not face_detected:
            print(f"[VALIDATION] FAILED - No face detected in image for group {group_id}")
            return JSONResponse(
                status_code=400,
                content={
                    "status": "error",
                    "error": "Face Detection Failed",
                    "message": "No face detected in the uploaded image. Please upload a clear image with a visible face."
                }
            )

        print(f"[VALIDATION] SUCCESS - Face detected for group {group_id}; saving bbox, kps, embedding for face swap")

        # Save bbox, kps, det_score, embedding so 4th endpoint (faceswap) does not call ResnetFace or ArcFace
        meta_dir = os.path.join(UPLOAD_FOLDER, uid, 'new_faces_meta')
        os.makedirs(meta_dir, exist_ok=True)
        meta_path = os.path.join(meta_dir, f"{group_id}.json")
        with open(meta_path, 'w') as mf:
            json.dump({
                "bbox": bbox_save,
                "kps": kps_save,
                "det_score": det_score_save,
                "embedding": embedding_save,
            }, mf)

        # === STEP 6: Save to local directory ===
        new_faces_dir = os.path.join(UPLOAD_FOLDER, uid, 'new_faces')
        os.makedirs(new_faces_dir, exist_ok=True)
        file_location = os.path.join(new_faces_dir, f"{group_id}.jpg")

        def save_file_thread():
            with open(file_location, "wb") as file_object:
                file_object.write(file_content)
            print(f"[THREAD] Saved validated face locally: {file_location}")

        await asyncio.get_event_loop().run_in_executor(executor, save_file_thread)

        # === STEP 7: Upload to S3 ===
        s3_file_path = f"VFS/uploads/{uid}/new_faces/{group_id}.jpg"

        def upload_to_s3_thread():
            print(f"[THREAD] Uploading to S3: {s3_file_path}")
            return upload_bytes_to_s3(file_content, s3_file_path, "image/jpeg")

        s3_url = await asyncio.get_event_loop().run_in_executor(executor, upload_to_s3_thread)

        # Generate signed URL for preview
        s3_presigned_url = get_s3_client().generate_presigned_url(
            'get_object',
            Params={'Bucket': BUCKET_NAME, 'Key': s3_file_path},
            ExpiresIn=PRE_SIGNED_URL_EXPIRATION_TIME
        )

        return JSONResponse(
            content={
                "message": "Face uploaded and validated successfully",
                "generation_id": uid,
                "group_id": group_id,
                "target_url": s3_presigned_url,
                "status": "ready_for_swap",
                "face_validated": True
            },
            status_code=200,
            headers=get_cors_headers()
        )

    except HTTPException:
        raise
    except Exception as e:
        print(f"[ERROR] Face upload failed: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "error": "Internal Server Error",
                "message": "An unexpected error occurred. Please try again or contact support."
            }
        )

    finally:
        # Cleanup
        try:
            if temp_file and os.path.exists(temp_file):
                os.remove(temp_file)
            if 'img' in locals():
                del img
            gc.collect()
        except Exception as cleanup_error:
            print(f"[WARNING] Cleanup error: {cleanup_error}")



def cleanup_uploaded_files(uid: str) -> None:
    """
    Clean up all locally saved files for the given `uid` inside `uploaded_videos` directory.

    This will delete:
    - cropped faces
    - face embeddings
    - video inputs/outputs
    - any temporary files created during processing.

    :param uid: The user ID or generation ID to clean up the files.
    """
    try:
        # Path to the user's uploaded video directory
        user_dir = os.path.join(UPLOAD_FOLDER, uid)

        # Check if the directory exists
        if not os.path.exists(user_dir):
            print(f"[INFO] No files found for {uid} to clean.")
            return

        # List of subdirectories and files to delete (now handled by deleting the user_dir itself)
        directories_to_delete = []

        # Deleting all files and directories
        for item in directories_to_delete:
            if os.path.exists(item):
                if os.path.isdir(item):
                    shutil.rmtree(item)  # Delete the directory
                    print(f"[DEBUG] Deleted directory: {item}")
                else:
                    os.remove(item)  # Delete the file
                    print(f"[DEBUG] Deleted file: {item}")
            else:
                print(f"[INFO] File or directory not found: {item}")

        # Delete the user directory itself after cleanup
        if os.path.isdir(user_dir):
            try:
                shutil.rmtree(user_dir)
                print(f"[DEBUG] Deleted user directory: {user_dir}")
                print(f"[INFO] Cleanup completed for {user_dir}.")
            except Exception as e:
                print(f"[ERROR] Failed to delete user directory {user_dir}: {e}")

        print(f"[INFO] Cleanup completed for {uid}.")

    except Exception as e:
        print(f"[ERROR] Failed to clean up files for {uid}: {str(e)}")




# GPU monitoring with pynvml
try:
    import pynvml
    pynvml.nvmlInit()
    NVML_AVAILABLE = True

    # Check if GPU is actually available
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        GPU_AVAILABLE = True
        print("[INFO] GPU detected and available for face swap processing")
    except Exception as e:
        GPU_AVAILABLE = False
        print(f"[INFO] GPU not available, will fallback to CPU processing: {e}")

except Exception as e:
    print(f"[WARNING] NVML not available for GPU monitoring: {e}")
    NVML_AVAILABLE = False
    GPU_AVAILABLE = False
    print("[INFO] No GPU monitoring available, will use CPU processing")

# Global lock and queue
swap_lock = threading.Lock()
queue = []

def get_gpu_utilization() -> float:
    """Returns current GPU utilization percentage if available, else 0."""
    if not NVML_AVAILABLE or not GPU_AVAILABLE:
        return 0.0
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)  # assuming single GPU
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        return util.gpu  # in percentage
    except Exception as e:
        print(f"[ERROR] Failed to get GPU utilization: {e}")
        return 0.0


async def process_face_swap_threadsafe(
    uid: str,
    group_ids: List[str],
    enhancement_settings,
    loaded_dict: dict,
    # Database operations handled via API service
):
    """Thread-safe wrapper: only use queue/lock if GPU is >=80% utilized"""

    # Check if GPU is available
    if not GPU_AVAILABLE:
        print(f"[FALLBACK] No GPU available for {uid} - processing with CPU")
        queue.append(uid)
        try:
            await process_face_swap_simple(
                uid,
                group_ids,
                enhancement_settings,
                loaded_dict,
                # Database operations handled via API service
            )
        except Exception as e:
            print(f"[ERROR] Exception during CPU face swap for {uid}: {str(e)}")
            raise
        finally:
            if uid in queue:
                queue.remove(uid)
            if len(queue) > 0:
                print(f"[QUEUE] Queue now: {queue[0]} is next.")
            else:
                print("[QUEUE] Queue is now empty.")
        return

    # Original GPU logic
    gpu_usage = get_gpu_utilization()
    should_queue = gpu_usage >= 80.0

    # Always add to queue for tracking
    queue.append(uid)
    try:
        print(f"[QUEUE] GPU utilization is {gpu_usage:.1f}% -> queueing {'enabled' if should_queue else 'disabled'} for {uid}")

        if len(queue) > 1:
            prev_user = queue[-2] if len(queue) > 1 else None
            if prev_user:
                print(f"[QUEUE] You are in the queue, waiting for {prev_user} to finish (if applicable).")

        if should_queue:
            print(f"[QUEUE] High GPU load ({gpu_usage:.1f}%) - waiting for lock to process {uid}")
            with swap_lock:
                print(f"[QUEUE] Acquired lock for {uid} (GPU-heavy mode)")
                try:
                    await process_face_swap_simple(
                        uid,
                        group_ids,
                        enhancement_settings,
                        loaded_dict,
                        # Database operations handled via API service
                    )
                finally:
                    print(f"[QUEUE] Released lock for {uid}")
        else:
            print(f"[QUEUE] Low GPU load ({gpu_usage:.1f}%) - skipping lock, processing {uid} concurrently")
            await process_face_swap_simple(
                uid,
                group_ids,
                enhancement_settings,
                loaded_dict,
                # Database operations handled via API service
            )
    except Exception as e:
        print(f"[ERROR] Exception during face swap for {uid}: {str(e)}")
        raise
    finally:
        # Always remove from queue
        if uid in queue:
            queue.remove(uid)
        if len(queue) > 0:
            print(f"[QUEUE] Queue now: {queue[0]} is next.")
        else:
            print("[QUEUE] Queue is now empty.")


async def process_face_swap_simple(
    uid: str,
    group_ids: List[str],
    enhancement_settings,
    loaded_dict: dict,
    # Database operations handled via API service
):
    processing_mode = "CPU" if not GPU_AVAILABLE else "GPU"
    print(f"[PROCESS] Starting face swap for {uid} using {processing_mode}...")
    # Simulate async work (replace with real logic)
    await asyncio.sleep(5)
    print(f"[PROCESS] Finished face swap for {uid} using {processing_mode}")


@router.post('/ai/v1/faceswap/{uid}')
async def face_swap_queued(
    uid: str,
    request: FaceSwapRequest,
    background_tasks: BackgroundTasks,
):
    """
    Submit face swap job to queue
    Returns job_id immediately for status tracking
    """
    try:
        # =============================================================================
        # VALIDATION
        # =============================================================================
        
        # Validate UUID format
        try:
            from uuid import UUID
            UUID(uid)
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={
                    "code": 400,
                    "error": "Invalid Generation ID Format",
                    "message": "Generation ID must be a valid UUID format."
                }
            )

        group_ids = request.group_ids
        enhancement_settings = request.enhancement_settings

        print(f"[INFO] Queueing face swap: generation={uid}, groups={group_ids}")

        # Load face info
        try:
            with open(os.path.join(UPLOAD_FOLDER, uid, 'all_info.json'), 'r') as file:
                loaded_dict = json.load(file)
        except FileNotFoundError:
            return JSONResponse(
                status_code=404,
                content={"code": 404, "error": "Face info not found", "message": "Face info file not found"}
            )

        # Validate group IDs
        for group_id in group_ids:
            if int(group_id) >= int(loaded_dict['max_groups']):
                return JSONResponse(
                    status_code=400,
                    content={"code": 400, "error": "Invalid group ID", "message": f"Group ID {group_id} not found"}
                )

        # Validate generation ID in database
        try:
            response = get_video_face_swap_api(uid)
            if not response["success"]:
                return JSONResponse(
                    status_code=400,
                    content={
                        "code": 400,
                        "error": "Invalid generation ID",
                        "message": "Invalid generation ID"
                    }
                )
            record_data = response["data"]
            user_id = record_data.get("user_id")
        except Exception as e:
            print(f"[ERROR] Failed to get VideoFaceSwap record: {e}")
            return JSONResponse(
                status_code=400,
                content={
                    "code": 400,
                    "error": "Invalid generation ID",
                    "message": "Invalid generation ID"
                }
            )

        # Check if already completed
        swap_url = record_data.get("swap_url")
        finished_at = record_data.get("finished_at")
        if swap_url and finished_at:
            # Already completed - return existing result
            if "VFS/videos/" in swap_url:
                if "/vh/" in swap_url:
                    orientation = "horizontal"
                elif "/vv/" in swap_url:
                    orientation = "vertical"
                else:
                    orientation = "horizontal"
                s3_presigned_url = generate_signed_url_for_video_with_orientation(uid, orientation)
            else:
                s3_key = swap_url.replace(f"{S3_ENDPOINT}/{BUCKET_NAME}/", "")
                s3_presigned_url = generate_signed_url_for_video(s3_key)
            
            return JSONResponse(
                content={
                    "status": "completed",
                    "generation_id": uid,
                    "video_url": s3_presigned_url,
                    "message": "Face swap already completed"
                },
                status_code=200
            )

        # Check that all required new face images exist
        for group_id in group_ids:
            face_file_path = os.path.join(UPLOAD_FOLDER, uid, 'new_faces', f"{group_id}.jpg")
            if not os.path.exists(face_file_path):
                return JSONResponse(
                    status_code=400,
                    content={
                        "code": 400,
                        "error": "Missing face image",
                        "message": f"Missing new face image for group ID {group_id}. Please upload it using /uploadnewfaces/{uid}/{group_id}"
                    }
                )

        # =============================================================================
        # CREDIT VALIDATION
        # =============================================================================
        
        # Check if user has sufficient credits
        has_sufficient_credits = await validate_user_has_sufficient_credits(user_id, CREDITS_PER_OPERATION)
        if not has_sufficient_credits:
            return JSONResponse(
                status_code=402,
                content={
                    "code": 402,
                    "error": "Insufficient Credits",
                    "message": f"You don't have enough credits. Required: {CREDITS_PER_OPERATION} credits."
                }
            )

        # =============================================================================
        # PROCESS DIRECTLY (NO QUEUE)
        # =============================================================================
        
        # Start background processing directly
        background_tasks.add_task(
            process_face_swap_threadsafe,
            uid,
            group_ids,
            enhancement_settings,
            loaded_dict,
        )
        
        # Determine processing mode
        processing_mode = "CPU" if not GPU_AVAILABLE else "GPU"
        estimated_time = "3-5 minutes" if not GPU_AVAILABLE else "1-2 minutes"
        
        print(f"[INFO] Face swap processing started for {uid} using {processing_mode}")
        
        return JSONResponse(
            status_code=202,
            content={
                "status": "processing",
                "generation_id": uid,
                "processing_mode": processing_mode,
                "message": f"Face swap processing started using {processing_mode}. Check status using /faceswap/status/{uid}",
                "estimated_time": estimated_time,
                "check_status_url": f"/ai/v1/faceswap/status/{uid}"
            }
        )

    except Exception as e:
        print(f"[ERROR] Face swap queueing failed: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={"code": 500, "error": "Internal server error", "message": str(e)}
        )

LOGO_PATH = "logo.png"

def overlay_logo_on_video(video_path: str, logo_path: str):
    """
    Overlays a transparent logo on video with proper responsive positioning.
    Places logo in top-right corner with padding proportional to video size.
    """
    try:
        # Step 1: Get video dimensions and properties
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("[LOGO ERROR] Cannot open video.")
            return

        video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        print(f"[LOGO] Video dimensions: {video_width}x{video_height}")

        # Step 2: Calculate responsive logo size and padding
        # Logo size: 15-20% of video width (adjustable based on video size)
        if video_width <= 720:  # Smaller videos
            logo_size_percent = 0.18
            padding_percent = 0.03  # 3% of video width as padding
        elif video_width <= 1920:  # HD videos
            logo_size_percent = 0.15
            padding_percent = 0.025  # 2.5% padding
        else:  # 4K and above
            logo_size_percent = 0.12
            padding_percent = 0.02  # 2% padding

        target_logo_width = int(video_width * logo_size_percent)
        padding_x = int(video_width * padding_percent)
        padding_y = int(video_height * padding_percent)

        print(f"[LOGO] Target logo width: {target_logo_width}px, Padding: {padding_x}x{padding_y}px")

        # Step 3: Resize logo maintaining aspect ratio
        resized_logo_path = tempfile.mktemp(suffix=".png")

        subprocess.run([
            "ffmpeg", "-i", logo_path,
            "-vf", f"scale={target_logo_width}:-1",
            resized_logo_path, "-y"
        ], check=True, capture_output=True)

        # Step 4: Get resized logo dimensions for precise positioning
        logo_cap = cv2.VideoCapture(resized_logo_path)
        if not logo_cap.isOpened():
            print("[LOGO ERROR] Cannot read resized logo.")
            return

        ret, logo_frame = logo_cap.read()
        if ret:
            logo_height = logo_frame.shape[0]
            logo_width = logo_frame.shape[1]
        else:
            # Fallback calculation
            logo_height = int(target_logo_width * 0.5)  # Assume 2:1 aspect ratio
            logo_width = target_logo_width

        logo_cap.release()

        print(f"[LOGO] Actual logo dimensions: {logo_width}x{logo_height}px")

        # Step 5: Calculate precise position
        # Position from top-right corner with padding
        x_position = video_width - logo_width - padding_x
        y_position = padding_y

        # Ensure logo doesn't go outside video bounds
        x_position = max(0, x_position)
        y_position = max(0, y_position)

        print(f"[LOGO] Logo position: x={x_position}, y={y_position}")

        # Step 6: Apply overlay with precise positioning
        output_path = video_path.replace("result.mp4", "result_with_logo.mp4")

        overlay_filter = f"overlay={x_position}:{y_position}"

        subprocess.run([
            "ffmpeg",
            "-i", video_path,
            "-i", resized_logo_path,
            "-filter_complex", f"{overlay_filter}:enable='between(t,0,999999)'",  # Show throughout video
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "18",
            "-c:a", "copy",
            output_path,
            "-y"
        ], check=True, capture_output=True)

        # Step 7: Replace original file and cleanup
        os.replace(output_path, video_path)

        # Cleanup temporary logo file
        if os.path.exists(resized_logo_path):
            os.remove(resized_logo_path)

        print(f"[LOGO] Logo successfully placed at ({x_position}, {y_position}) - top-right with proper padding")

    except subprocess.CalledProcessError as e:
        print(f"[LOGO ERROR] FFmpeg command failed: {e}")
        if hasattr(e, 'stderr') and e.stderr:
            print(f"[LOGO ERROR] FFmpeg stderr: {e.stderr.decode()}")
    except Exception as e:
        print(f"[LOGO ERROR] Logo overlay failed: {e}")
        import traceback
        traceback.print_exc()


def detect_and_standardize_error(error_message: str) -> dict:
    """
    Detect specific error types and return standardized mobile-friendly error responses.
    Returns dict with 'status', 'error', and 'message' fields.
    """
    error_str = str(error_message).lower()

    # Face Detection Errors - MUST BE CHECKED FIRST
    if any(keyword in error_str for keyword in [
        "no face detected",
        "face detection failed",
        "failed to read image"
    ]):
        return {
            "status": "error",
            "error": "Face Detection Failed",
            "message": "No face detected in the uploaded image. Please upload a clear image with a visible face."
        }

    # CUDA/GPU Out of Memory Errors - Specific CUBLAS/CUDA errors
    if any(keyword in error_str for keyword in [
        "cublas_status_alloc_failed",
        "cublas failure 3",
        "cuda failure 2: out of memory",
        "cuda out of memory",
        "cudamalloc failed",
        "cuda_call.cc"
    ]):
        return {
            "status": "error",
            "error": "GPU Memory Full",
            "message": "The GPU is currently overloaded. Please try again in a few minutes or contact support if the issue persists."
        }

    # ONNX Runtime Errors (only if they mention CUDA/GPU allocation)
    if "onnxruntimeerror" in error_str and any(cuda_keyword in error_str for cuda_keyword in [
        "cuda", "cublas", "gpu", "alloc_failed"
    ]):
        return {
            "status": "error",
            "error": "GPU Memory Full",
            "message": "The GPU is currently overloaded. Please try again in a few minutes or contact support if the issue persists."
        }

    # File/IO Errors
    if any(keyword in error_str for keyword in [
        "file not found",
        "filenotfounderror",
        "permission denied",
        "permissionerror",
        "i/o error",
        "no such file"
    ]):
        return {
            "status": "error",
            "error": "File Error",
            "message": "Please try uploading again."
        }

    # Network/S3 Errors
    if any(keyword in error_str for keyword in [
        "s3 upload failed",
        "network error",
        "connection timeout",
        "upload failed"
    ]):
        return {
            "status": "error",
            "error": "Upload Error",
            "message": "Failed to save your video. Please check your connection and try again."
        }

    # Generic fallback for unknown errors
    return {
        "status": "error",
        "error": "Processing Failed",
        "message": "An error occurred during processing. Please try again or contact support if the issue persists."
    }

async def process_face_swap_simple(
    uid: str,
    group_ids: list,
    enhancement_settings,
    loaded_dict: dict,
    # Database operations handled via API service
):
    """Background task to process face swap"""
    # Database operations handled via API service
    try:
        processing_mode = "GPU"
        print(f"[BACKGROUND] Starting face swap processing for {uid} using {processing_mode}")

        ready = await asyncio.get_event_loop().run_in_executor(
            None, wait_for_full_crop, uid, 180, 2.0
        )
        if not ready:
            input_video = os.path.join(UPLOAD_FOLDER, uid, "input.mp4")
            if os.path.exists(input_video):
                print(f"[BACKGROUND] Full crop not ready for {uid}; running full crop_faces now for all frames...")
                await asyncio.get_event_loop().run_in_executor(
                    None, crop_faces, input_video, uid
                )
                print(f"[BACKGROUND] Full crop completed for {uid}")
            else:
                print(f"[BACKGROUND] Full crop not ready for {uid} after timeout; proceeding with available data")
        else:
            print(f"[BACKGROUND] Full crop ready for {uid}")

        embeddings_file = os.path.join(UPLOAD_FOLDER, uid, 'face_embeddings.npy')
        bboxes_file = os.path.join(UPLOAD_FOLDER, uid, 'face_bboxes.npy')
        kps_file = os.path.join(UPLOAD_FOLDER, uid, 'face_kps.npy')
        all_info_path = os.path.join(UPLOAD_FOLDER, uid, 'all_info.json')
        if os.path.isfile(all_info_path):
            with open(all_info_path, 'r') as f:
                loaded_dict = json.load(f)
        all_embeddings = np.load(embeddings_file)
        all_bboxes = np.load(bboxes_file)
        all_kps = np.load(kps_file)
        all_face_info = loaded_dict['all_face_info']

        result_file_path = os.path.join(UPLOAD_FOLDER, uid, 'result.mp4')
        input_file_path = os.path.join(UPLOAD_FOLDER, uid, 'input.mp4')

        # Run face swap
        await asyncio.get_event_loop().run_in_executor(
            faceswap_executor,
            run_face_swap,
            uid,
            all_face_info,
            group_ids,
            all_embeddings,
            all_bboxes,
            all_kps,
            input_file_path,
            result_file_path
        )

        # overlay_logo_on_video(result_file_path, LOGO_PATH)

        # Apply logo based on subscription
        try:
            # Get user_id from database record
            response = get_video_face_swap_api(uid)
            if response["success"] and response["data"]:
                user_id = response["data"].get("user_id")
                if user_id:
                    await overlay_logo_based_on_subscription(result_file_path, user_id, uid)
                else:
                    print(f"[LOGO] User ID not found in database for {uid}, applying watermark as safety measure")
                    if os.path.exists(LOGO_PATH):
                        overlay_logo_on_video(result_file_path, LOGO_PATH)
            else:
                print(f"[LOGO] Could not retrieve user info for {uid}, applying watermark as safety measure")
                if os.path.exists(LOGO_PATH):
                    overlay_logo_on_video(result_file_path, LOGO_PATH)
        except Exception as logo_error:
            print(f"[LOGO ERROR] Failed to apply subscription-based logo: {logo_error}")
            # If we can't determine user, add watermark for safety
            print(f"[LOGO] Applying watermark as fallback for {uid}")
            if os.path.exists(LOGO_PATH):
                overlay_logo_on_video(result_file_path, LOGO_PATH)


        # Upload to S3 with orientation-based path
        s3_url = await asyncio.get_event_loop().run_in_executor(
            faceswap_executor,
            upload_video_to_s3_with_orientation,
            result_file_path,
            uid,
            "video/mp4"
        )

        # Update database
        try:
            response = update_swap_url_api(uid, s3_url)
            if not response["success"]:
                print(f"[WARNING] Failed to update swap URL: {response['message']}")
        except Exception as e:
            print(f"[ERROR] Failed to update swap URL: {e}")

        # Cleanup
        cleanup_uploaded_files(uid)

        print(f"[BACKGROUND] Face swap completed successfully for {uid} using {processing_mode}")

    except Exception as e:
        print(f"[BACKGROUND ERROR] Face swap failed for {uid}: {str(e)}")

        # Detect and standardize the error
        standardized_error = detect_and_standardize_error(str(e))
        user_friendly_message = standardized_error["message"]

        print(f"[ERROR DETECTION] Original error: {str(e)}")
        print(f"[ERROR DETECTION] Standardized to: {standardized_error['error']} - {user_friendly_message}")

        # Write error to progress file with standardized message
        try:
            progress_path = os.path.join(UPLOAD_FOLDER, uid, 'progress.json')
            error_data = {
                "progress": 0.0,
                "status": "failed",
                "error": True,
                "error_type": standardized_error["error"],
                "error_message": user_friendly_message,
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            with open(progress_path, 'w') as f:
                json.dump(error_data, f)
        except Exception as progress_err:
            print(f"[ERROR] Failed to write error progress for {uid}: {progress_err}")

        # Write error to error file with standardized message
        try:
            error_file_path = os.path.join(UPLOAD_FOLDER, uid, 'error.json')
            error_info = {
                "error": True,
                "error_message": user_friendly_message,
                "original_error": str(e),  # Keep original for debugging
                "error_type": standardized_error["error"],
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "generation_id": uid
            }
            with open(error_file_path, 'w') as f:
                json.dump(error_info, f)
        except Exception as error_file_err:
            print(f"[ERROR] Failed to write error file for {uid}: {error_file_err}")

        # Update database with error status using standardized message
        try:
            # Add error information to detected_face_url field as JSON with standardized message
            error_json = json.dumps({
                "error": True,
                "error_message": user_friendly_message,
                "error_type": standardized_error["error"],
                "original_error": str(e),  # Keep original for debugging
                "timestamp": datetime.now(timezone.utc).isoformat()
            })
            response = update_video_face_swap_api(
                uid,
                {
                    "detected_face_url": error_json,
                    "finished_at": datetime.now(timezone.utc).isoformat()
                }
            )
            if response["success"]:
                print(f"[ERROR] Updated database with standardized error status for {uid}")
            else:
                print(f"[ERROR] Failed to update database with error: {response['message']}")
        except Exception as db_err:
            print(f"[ERROR] Failed to update database with error for {uid}: {db_err}")

    finally:
        # Database operations handled via API service
        pass


def get_ai_tool_id(tool_name: str) -> str:
    """Retrieve the AI tool ID from the database based on tool name."""
    try:
        tool_id = get_ai_tool_id_api(tool_name)
        if tool_id:
            return str(tool_id)
        else:
            raise Exception(f"AI tool '{tool_name}' not found or not approved")
    except Exception as e:
        print(f"[ERROR] Failed to get AI tool ID: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to retrieve AI tool ID: {str(e)}")


@router.get("/ai/v1/faceswap/status/{uid}")
async def check_face_swap_status_queued(uid: str):
    """
    Get the status and result URL of the face swap process from database
    """
    try:
        # Validate UUID format
        try:
            from uuid import UUID
            UUID(uid)
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={
                    "code": 400,
                    "error": "Invalid Generation ID",
                    "message": "Invalid generation_id format. Must be a valid UUID."
                }
            )

        # Get status from database
        try:
            response = get_video_face_swap_api(uid)
            if not response["success"]:
                return JSONResponse(
                    status_code=404,
                    content={
                        "code": 404,
                        "error": "Invalid Generation ID",
                        "message": "The provided generation_id does not exist."
                    }
                )
            record_data = response["data"]
        except Exception as e:
            print(f"[ERROR] Failed to get VideoFaceSwap record: {e}")
            return JSONResponse(
                status_code=404,
                content={
                    "code": 404,
                    "error": "Invalid Generation ID",
                    "message": "The provided generation_id does not exist."
                }
            )

        # Check if completed in database
        swap_url = record_data.get("swap_url")
        finished_at = record_data.get("finished_at")
        
        if swap_url and finished_at:
            # Completed - generate signed URL
            if "VFS/videos/" in swap_url:
                if "/vh/" in swap_url:
                    orientation = "horizontal"
                elif "/vv/" in swap_url:
                    orientation = "vertical"
                else:
                    orientation = "horizontal"
                s3_presigned_url = generate_signed_url_for_video_with_orientation(uid, orientation)
            else:
                s3_key = swap_url.replace(f"{S3_ENDPOINT}/{BUCKET_NAME}/", "")
                s3_presigned_url = generate_signed_url_for_video(s3_key)
            
            return JSONResponse(
                content={
                    "generation_id": uid,
                    "status": "completed",
                    "progress": 100.0,
                    "message": "Face swap completed successfully",
                    "result_url": swap_url,
                    "video_url": s3_presigned_url,
                    "created_at": record_data.get("created_at"),
                    "finished_at": finished_at
                }
            )
        
        # Check for error in detected_face_url (error info stored there)
        detected_face_url = record_data.get("detected_face_url")
        if detected_face_url:
            try:
                error_info = json.loads(detected_face_url)
                if isinstance(error_info, dict) and error_info.get("error"):
                    return JSONResponse(
                        status_code=400,
                        content={
                            "status": "error",
                            "error": error_info.get("error_type", "Face Swap Failed"),
                            "message": error_info.get("error_message", "Face swap processing failed")
                        }
                    )
            except (json.JSONDecodeError, TypeError):
                pass  # Not an error JSON, continue
        
        # Still processing
        return JSONResponse(
            content={
                "generation_id": uid,
                "status": "processing",
                "progress": 0.0,
                "message": "Face swap is being processed",
                "estimated_time": "1-2 minutes",
                "created_at": record_data.get("created_at")
            }
        )

    except Exception as e:
        print(f"[ERROR] Unexpected error in check_face_swap_status: {str(e)}")
        return JSONResponse(
            status_code=400,
            content={
                "code": 400,
                "error": "Face swap status check failed",
                "message": "Please try again after some time"
            }
        )


@router.post("/ai/v1/downloadurl/")
def get_download_url(view_url: str = Form(...), filename: str = Form(None)):
    parsed = urlparse(view_url)

    # Path-style handling
    path_parts = parsed.path.lstrip("/").split("/", 1)
    bucket = path_parts[0]  # immersobuk01
    key = path_parts[1] if len(path_parts) > 1 else ""

    filename = filename or os.path.basename(key)

    download_url = s3_client.generate_presigned_url(
        "get_object",
        Params={
            "Bucket": bucket,
            "Key": key,
            "ResponseContentDisposition": f'attachment; filename="{filename}"'
        },
        ExpiresIn=3600
    )

    return {"download_url": download_url}



@router.options("/{path:path}")
async def options_route(path: str):
    """Handle OPTIONS requests for CORS"""
    return JSONResponse(
        content={"message": "OK"},
        headers=get_cors_headers()
    )

@router.api_route("/ai/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
async def catch_all_invalid_ai_v1(path: str, request: Request):
    """Handle any undefined endpoint under /ai/v1/."""
    return JSONResponse(
        status_code=404,
        content={
            "code": 404,
            "error": "Not Found",
            "message": "The requested endpoint does not exist."
        },
        headers=get_cors_headers()
    )

# =============================================================================
# OPTIONS HANDLER FOR CORS
# =============================================================================

# =============================================================================
# INCLUDE ROUTER AND ROOT ENDPOINT
# =============================================================================

# Include router in the app
app.include_router(router)

# Root endpoint
@app.get("/")
async def root():
    """Root endpoint"""
    return JSONResponse(
        content={
            "message": "Production Video Face Swap API",
            "version": "1.0.0",
            "status": "running",
            "endpoints": {
                "upload_video": "/uploadvideo/",
                "upload_faces": "/uploadnewfaces/{uid}/{group_id}",
                "face_swap": "/faceswap/{uid}",
                "health_check": "/health"
            }
        },
        status_code=200
    )

# =============================================================================
# STARTUP AND SHUTDOWN EVENTS
# =============================================================================
# Note: Startup and shutdown events are handled in main.py
# This file only exports the functions needed for initialization



# Shutdown event is handled in main.py

# =============================================================================
# ERROR HANDLERS
# =============================================================================

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions"""

    # Format 404 errors specifically
    if exc.status_code == 404 or exc.status_code == 405:
        return JSONResponse(
            status_code=404,
            content={
                "code": 404,
                "error": "Not Found",
                "message": "The requested endpoint does not exist."
            },
            headers=get_cors_headers()
        )
    
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "status_code": exc.status_code
        },
        headers=get_cors_headers()
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions"""
    print(f"[ERROR] Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "message": str(exc)
        },
        headers=get_cors_headers()
    )


async def overlay_logo_based_on_subscription(video_path: str, user_uuid: str, generation_id: str):
    """
    Overlay logo only if user has Lite Plan subscription AND NSFW check was enabled during upload
    Note: perform_nsfw_check field is not stored in DB, so we use alternative approach
    """
    try:
        print(f"[LOGO] Checking subscription for user {user_uuid} to determine watermarking")

        # No NSFW check condition since we're not storing that field
        # Check if user wants to bypass watermarking (we'll implement this via a special flag file)

        # Check for bypass flag (if exists, skip watermarking)
        bypass_file = os.path.join(UPLOAD_FOLDER, generation_id, 'skip_watermark.flag')
        if os.path.exists(bypass_file):
            print(f"[LOGO] Skipping watermark for {generation_id} - bypass flag detected")
            os.remove(bypass_file)  # Clean up the flag file
            return

        # Get user subscription status
        subscription_data = await get_user_subscription_status(user_uuid)

        # Check if we should add watermark based on subscription
        if should_add_watermark(subscription_data):
            print(f"[LOGO] Adding watermark for generation {generation_id} (Lite Plan)")

            # Check if logo file exists
            if not os.path.exists(LOGO_PATH):
                print(f"[LOGO WARNING] Logo file not found at {LOGO_PATH}, skipping watermark")
                return

            # Apply the logo overlay
            overlay_logo_on_video(video_path, LOGO_PATH)
            print(f"[LOGO] Watermark successfully applied for {generation_id}")
        else:
            print(f"[LOGO] No watermark applied for {generation_id} (Premium Plan)")

    except Exception as e:
        print(f"[LOGO ERROR] Failed to process logo decision: {e}")
        # In case of error, keep existing behavior (add watermark for safety)
        try:
            if os.path.exists(LOGO_PATH):
                overlay_logo_on_video(video_path, LOGO_PATH)
                print(f"[LOGO] Watermark applied as fallback for {generation_id}")
        except Exception as fallback_error:
            print(f"[LOGO ERROR] Fallback watermark also failed: {fallback_error}")


@app.api_route("/ai/v1/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
async def catch_all_invalid_ai_v1(full_path: str, request: Request):
    """Handle any undefined endpoint under /ai/v1/."""
    return JSONResponse(
        status_code=404,
        content={
            "code": 404,
            "error": "Not Found",
            "message": "The requested endpoint does not exist."
        },
        headers=get_cors_headers()
    )

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Queue-based Black & White API on port 8000...")
    uvicorn.run(app, host="0.0.0.0", port=8000)