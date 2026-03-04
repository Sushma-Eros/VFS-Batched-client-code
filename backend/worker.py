# worker.py - Complete Face Swap Worker with Detailed Error Logging
import os
import json
import asyncio
import time
import traceback
import sys
from datetime import datetime, timezone
from typing import List
import numpy as np

import aio_pika
import redis.asyncio as redis

# Your existing face swap imports
from face_swap.face_swap import run_face_swap, write_progress, wait_for_full_crop
from face_swap.api import (
    overlay_logo_based_on_subscription,
    upload_video_to_s3_with_orientation,
    cleanup_uploaded_files,
    get_video_face_swap_api,
    update_swap_url_api,
    update_video_face_swap_api,
    UPLOAD_FOLDER,
    LOGO_PATH,
    detect_and_standardize_error,
    overlay_logo_on_video,
)

# =============================================================================
# CONFIGURATION
# =============================================================================

RABBITMQ_URL = os.getenv("RABBITMQ_URL", "amqp://guest:guest@192.168.1.172:5672/")
QUEUE_NAME = "faceswap_queue"

# Redis Configuration
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_DB = int(os.getenv("REDIS_DB", "0"))

# Worker configuration
WORKER_ID = os.getenv("WORKER_ID", "worker-1")
MAX_CONCURRENT_VIDEOS = int(os.getenv("MAX_CONCURRENT_VIDEOS", "2"))

# Batching configuration
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "4"))
BATCH_TIMEOUT = float(os.getenv("BATCH_TIMEOUT", "0.5"))

print("=" * 80)
print("🔧 Face Swap Worker Configuration:")
print(f"  Worker ID: {WORKER_ID}")
print(f"  Redis: {REDIS_HOST}:{REDIS_PORT}")
print(f"  RabbitMQ: {RABBITMQ_URL}")
print(f"  Upload Folder: {UPLOAD_FOLDER}")
print(f"  Max Concurrent Videos: {MAX_CONCURRENT_VIDEOS}")
print(f"  Job Batch Size: {BATCH_SIZE}")
print(f"  Batch Timeout: {BATCH_TIMEOUT}s")
print(f"  Queue: {QUEUE_NAME}")
print("=" * 80)
print("\n📊 Triton Integration:")
print("  ✅ ResNetFace (face detection) - via Triton")
print("  ✅ ArcFace (face embedding) - via Triton")
print("  ✅ perform_faceswap (reswapper + RealESRGAN) - via Triton")
print("  ✅ RealESRGAN (face enhancement) - via Triton or local batched")
print("  ✅ Frame batching handled internally by face_swap.py")
print("=" * 80)

# Initialize Redis client
redis_client = None

# =============================================================================
# REDIS HELPER FUNCTIONS
# =============================================================================

async def update_job_status(job_id: str, status: str, **kwargs):
    """Update job status in Redis"""
    try:
        # Try both key formats for compatibility
        key = f"faceswap:{job_id}"
        
        # Get current status
        current_data = await redis_client.get(key)
        if current_data:
            job_data = json.loads(current_data)
        else:
            job_data = {"job_id": job_id}
        
        # Update fields
        job_data["status"] = status
        job_data["updated_at"] = datetime.now(timezone.utc).isoformat()
        
        # Add any additional fields
        for key_name, value in kwargs.items():
            job_data[key_name] = value
        
        # Save back to Redis (24 hour expiry)
        await redis_client.setex(
            key,
            86400,
            json.dumps(job_data)
        )
        
        print(f"[{WORKER_ID}]   📊 Status updated: {status}")
        
    except Exception as e:
        print(f"[{WORKER_ID}]   ⚠️  Failed to update Redis status: {str(e)}")

# =============================================================================
# DETAILED ERROR LOGGING
# =============================================================================

def log_error_details(worker_id: str, generation_id: str, error: Exception, job_data: dict):
    """Log detailed error information for debugging"""
    print(f"\n{'='*80}")
    print(f"[{worker_id}] ❌ DETAILED ERROR REPORT")
    print(f"{'='*80}")
    print(f"Generation ID: {generation_id}")
    print(f"Error Type: {type(error).__name__}")
    print(f"Error Message: {str(error)}")
    print(f"\n📋 Job Data:")
    print(json.dumps(job_data, indent=2))
    print(f"\n📁 File System Check:")
    
    # Check if files exist
    base_path = os.path.join(UPLOAD_FOLDER, generation_id)
    print(f"Base Path: {base_path}")
    print(f"Base Path Exists: {os.path.exists(base_path)}")
    
    if os.path.exists(base_path):
        print(f"\nFiles in directory:")
        try:
            for item in os.listdir(base_path):
                item_path = os.path.join(base_path, item)
                if os.path.isfile(item_path):
                    size = os.path.getsize(item_path)
                    print(f"  ✓ {item} ({size:,} bytes)")
                elif os.path.isdir(item_path):
                    print(f"  📁 {item}/")
                    try:
                        sub_items = os.listdir(item_path)
                        for sub_item in sub_items[:5]:  # Show first 5
                            print(f"     - {sub_item}")
                        if len(sub_items) > 5:
                            print(f"     ... and {len(sub_items) - 5} more")
                    except:
                        pass
        except Exception as e:
            print(f"  Error listing directory: {e}")
    
    # Check required files
    required_files = [
        'all_info.json',
        'face_embeddings.npy',
        'face_bboxes.npy',
        'face_kps.npy',
        'input.mp4'
    ]
    
    print(f"\n📋 Required Files Check:")
    for file in required_files:
        file_path = os.path.join(base_path, file)
        exists = os.path.exists(file_path)
        status = "✓" if exists else "✗"
        print(f"  {status} {file}: {exists}")
        if exists:
            try:
                size = os.path.getsize(file_path)
                print(f"     Size: {size:,} bytes")
            except:
                pass
    
    # Check new faces
    group_ids = job_data.get("group_ids", [])
    if group_ids:
        print(f"\n👤 New Faces Check (groups: {group_ids}):")
        new_faces_path = os.path.join(base_path, 'new_faces')
        print(f"  new_faces/ directory exists: {os.path.exists(new_faces_path)}")
        
        if os.path.exists(new_faces_path):
            try:
                existing_faces = os.listdir(new_faces_path)
                print(f"  Files in new_faces/: {existing_faces}")
            except:
                pass
        
        for gid in group_ids:
            face_path = os.path.join(new_faces_path, f'{gid}.jpg')
            exists = os.path.exists(face_path)
            status = "✓" if exists else "✗"
            print(f"  {status} new_faces/{gid}.jpg: {exists}")
    
    print(f"\n🔍 Full Traceback:")
    print(traceback.format_exc())
    print(f"{'='*80}\n")

# =============================================================================
# FACE SWAP PROCESSING
# =============================================================================

async def process_face_swap_job(job_data: dict):
    """Process a single face swap job with detailed error logging"""
    generation_id = job_data.get("job_id") or job_data.get("generation_id")
    user_id = job_data.get("user_id")
    group_ids = job_data.get("group_ids", [])
    enhancement_settings = job_data.get("enhancement_settings")
    tier = job_data.get("subscription_tier", "free")
    
    job_start = datetime.now()
    
    print(f"\n[{WORKER_ID}] 🎬 Processing {generation_id[:8]} ({tier.upper()})")
    print(f"[{WORKER_ID}]   User: {user_id}")
    print(f"[{WORKER_ID}]   Groups: {group_ids}")
    
    try:
        # ✅ UPDATE STATUS TO PROCESSING
        await update_job_status(generation_id, "processing", worker_id=WORKER_ID, progress=0)
        
        # Validate generation_id
        if not generation_id:
            raise ValueError("No generation_id in job data")
        
        # Check base path exists
        base_path = os.path.join(UPLOAD_FOLDER, generation_id)
        print(f"[{WORKER_ID}]   📁 Checking path: {base_path}")
        
        if not os.path.exists(base_path):
            raise FileNotFoundError(f"Generation directory not found: {base_path}")

        # Wait for full crop (all frames) so we use complete data; 1-fps quick pass already returned UI
        print(f"[{WORKER_ID}]   ⏳ Waiting for full crop (if any)...")
        ready = await asyncio.get_event_loop().run_in_executor(
            None, wait_for_full_crop, generation_id, 180, 2.0
        )
        if ready:
            print(f"[{WORKER_ID}]   ✓ Full crop ready")
        else:
            # Background full crop may not have run or finished; run it here so perform_faceswap has all frames
            input_video = os.path.join(UPLOAD_FOLDER, generation_id, "input.mp4")
            if os.path.exists(input_video):
                print(f"[{WORKER_ID}]   ⚠ Full crop not ready; running full crop_faces now for all frames...")
                await asyncio.get_event_loop().run_in_executor(
                    None, crop_faces, input_video, generation_id
                )
                print(f"[{WORKER_ID}]   ✓ Full crop completed (run by worker)")
            else:
                print(f"[{WORKER_ID}]   ⚠ Full crop not ready and no input video; using available data")
        
        # Load face data and metadata
        all_info_path = os.path.join(UPLOAD_FOLDER, generation_id, 'all_info.json')
        print(f"[{WORKER_ID}]   📄 Loading all_info.json...")
        
        if not os.path.exists(all_info_path):
            raise FileNotFoundError(f"all_info.json not found at {all_info_path}")
        
        with open(all_info_path, 'r') as file:
            loaded_dict = json.load(file)
        
        print(f"[{WORKER_ID}]   ✓ all_info.json loaded")
        
        # Load embeddings and other data
        print(f"[{WORKER_ID}]   📊 Loading face data...")
        embeddings_file = os.path.join(UPLOAD_FOLDER, generation_id, 'face_embeddings.npy')
        bboxes_file = os.path.join(UPLOAD_FOLDER, generation_id, 'face_bboxes.npy')
        kps_file = os.path.join(UPLOAD_FOLDER, generation_id, 'face_kps.npy')
        
        # Check files exist
        for fpath, fname in [(embeddings_file, 'face_embeddings.npy'), 
                              (bboxes_file, 'face_bboxes.npy'),
                              (kps_file, 'face_kps.npy')]:
            if not os.path.exists(fpath):
                raise FileNotFoundError(f"{fname} not found")
        
        all_embeddings = np.load(embeddings_file)
        all_bboxes = np.load(bboxes_file)
        all_kps = np.load(kps_file)
        all_face_info = loaded_dict['all_face_info']
        
        print(f"[{WORKER_ID}]   ✓ Face data loaded ({len(all_embeddings)} faces)")
        
        # Check new faces exist
        print(f"[{WORKER_ID}]   👤 Checking new faces...")
        for gid in group_ids:
            new_face_path = os.path.join(UPLOAD_FOLDER, generation_id, 'new_faces', f'{gid}.jpg')
            if not os.path.exists(new_face_path):
                raise FileNotFoundError(
                    f"New face image not found for group {gid}. "
                    f"Please upload face using /uploadnewfaces/{generation_id}/{gid}"
                )
        print(f"[{WORKER_ID}]   ✓ All new faces found")
        
        # Check input video
        result_file_path = os.path.join(UPLOAD_FOLDER, generation_id, 'result.mp4')
        input_file_path = os.path.join(UPLOAD_FOLDER, generation_id, 'input.mp4')
        
        if not os.path.exists(input_file_path):
            raise FileNotFoundError(f"Input video not found: {input_file_path}")
        
        print(f"[{WORKER_ID}]   ✓ Input video found")
        
        # Write initial progress
        await update_job_status(generation_id, "processing", progress=5)
        write_progress(generation_id, 5.0)
        
        # 🎯 Run face swap processing
        print(f"[{WORKER_ID}]   🔄 Starting face swap with Triton...")
        
        await asyncio.get_event_loop().run_in_executor(
            None,
            run_face_swap,
            generation_id,
            all_face_info,
            group_ids,
            all_embeddings,
            all_bboxes,
            all_kps,
            input_file_path,
            result_file_path
        )
        
        print(f"[{WORKER_ID}]   ✓ Face swap completed")
        
        # Check result file was created
        if not os.path.exists(result_file_path):
            raise FileNotFoundError(f"Result video not created: {result_file_path}")
        
        # Apply logo based on subscription
        print(f"[{WORKER_ID}]   🎨 Applying watermark...")
        await update_job_status(generation_id, "processing", progress=90)
        
        try:
            response = get_video_face_swap_api(generation_id)
            if response["success"] and response["data"]:
                user_id_from_db = response["data"].get("user_id")
                if user_id_from_db:
                    await overlay_logo_based_on_subscription(
                        result_file_path,
                        user_id_from_db,
                        generation_id
                    )
                else:
                    if os.path.exists(LOGO_PATH):
                        overlay_logo_on_video(result_file_path, LOGO_PATH)
            else:
                if os.path.exists(LOGO_PATH):
                    overlay_logo_on_video(result_file_path, LOGO_PATH)
        except Exception as logo_error:
            print(f"[{WORKER_ID}]   ⚠️  Logo application error: {logo_error}")
            if os.path.exists(LOGO_PATH):
                overlay_logo_on_video(result_file_path, LOGO_PATH)
        
        print(f"[{WORKER_ID}]   ✓ Watermark applied")
        
        # Upload result to S3
        print(f"[{WORKER_ID}]   ☁️  Uploading to S3...")
        await update_job_status(generation_id, "processing", progress=95)
        
        s3_url = await asyncio.get_event_loop().run_in_executor(
            None,
            upload_video_to_s3_with_orientation,
            result_file_path,
            generation_id,
            "video/mp4"
        )
        
        print(f"[{WORKER_ID}]   ✓ Uploaded to S3: {s3_url[:50]}...")
        
        # Update database with result
        response = update_swap_url_api(generation_id, s3_url)
        if not response.get("success"):
            print(f"[{WORKER_ID}]   ⚠️  Failed to update swap URL: {response.get('message')}")
        
        # ✅ UPDATE STATUS TO COMPLETED
        await update_job_status(
            generation_id,
            "completed",
            result_url=s3_url,
            progress=100,
            completed_at=datetime.now(timezone.utc).isoformat()
        )
        
        # Write final progress
        write_progress(generation_id, 100.0)
        
        # Cleanup local files
        print(f"[{WORKER_ID}]   🧹 Cleaning up...")
        cleanup_uploaded_files(generation_id)
        
        elapsed = (datetime.now() - job_start).total_seconds()
        print(f"[{WORKER_ID}] ✅ Completed {generation_id[:8]} in {elapsed:.1f}s")
        
        return {"status": "success", "generation_id": generation_id, "tier": tier}
        
    except Exception as e:
        # Detailed error logging
        log_error_details(WORKER_ID, generation_id, e, job_data)
        
        # Standardize error message
        standardized_error = detect_and_standardize_error(str(e))
        user_friendly_message = standardized_error["message"]
        
        print(f"[{WORKER_ID}] ❌ Failed {generation_id[:8]}: {user_friendly_message}")
        
        # ❌ UPDATE STATUS TO FAILED
        await update_job_status(
            generation_id,
            "failed",
            error=user_friendly_message,
            error_type=standardized_error["error"],
            progress=0,
            failed_at=datetime.now(timezone.utc).isoformat()
        )
        
        # Write error to progress file
        try:
            progress_path = os.path.join(UPLOAD_FOLDER, generation_id, 'progress.json')
            os.makedirs(os.path.dirname(progress_path), exist_ok=True)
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
            print(f"[{WORKER_ID}]   ⚠️  Failed to write error progress: {progress_err}")
        
        # Update database with error
        try:
            error_json = json.dumps({
                "error": True,
                "error_message": user_friendly_message,
                "error_type": standardized_error["error"],
                "timestamp": datetime.now(timezone.utc).isoformat()
            })
            update_video_face_swap_api(
                generation_id,
                {
                    "detected_face_url": error_json,
                    "finished_at": datetime.now(timezone.utc).isoformat()
                }
            )
        except Exception as db_err:
            print(f"[{WORKER_ID}]   ⚠️  Failed to update database: {db_err}")
        
        return {"status": "failed", "generation_id": generation_id, "error": str(e), "tier": tier}

# =============================================================================
# BATCHED WORKER CLASS
# =============================================================================

class BatchedFaceSwapWorker:
    def __init__(self, worker_id: str, max_concurrent_videos: int = 2, batch_size: int = 4):
        self.worker_id = worker_id
        self.max_concurrent_videos = max_concurrent_videos
        self.batch_size = batch_size
        self.connection = None
        self.channel = None
        self.queue = None
        self.total_processed = 0
        self.total_batches = 0
        
        # Batch collection
        self.pending_jobs = []
        self.pending_messages = []
        self.batch_lock = asyncio.Lock()
        self.batch_collection_task = None
        
        # Concurrency control
        self.semaphore = asyncio.Semaphore(max_concurrent_videos)
        
    async def connect(self):
        """Connect to RabbitMQ"""
        try:
            self.connection = await aio_pika.connect_robust(RABBITMQ_URL)
            self.channel = await self.connection.channel()
            await self.channel.set_qos(prefetch_count=self.batch_size * 2)
            
            # Declare priority queue
            self.queue = await self.channel.declare_queue(
                QUEUE_NAME,
                durable=True,
                arguments={"x-max-priority": 15}
            )
            
            print(f"[{self.worker_id}] ✓ Connected to RabbitMQ")
            print(f"[{self.worker_id}]   Queue: {QUEUE_NAME}")
            print(f"[{self.worker_id}]   Batch size: {self.batch_size}")
        except Exception as e:
            print(f"[{self.worker_id}] ❌ Failed to connect to RabbitMQ: {e}")
            raise
    
    async def process_batch(self):
        """Process a batch of jobs"""
        async with self.batch_lock:
            if not self.pending_jobs:
                return
            
            batch_jobs = self.pending_jobs[:self.batch_size]
            batch_messages = self.pending_messages[:self.batch_size]
            
            self.pending_jobs = self.pending_jobs[self.batch_size:]
            self.pending_messages = self.pending_messages[self.batch_size:]
        
        batch_start = datetime.now()
        self.total_batches += 1
        
        print(f"\n[{self.worker_id}] 🎯 BATCH #{self.total_batches} - Processing {len(batch_jobs)} jobs")
        
        # Process jobs concurrently
        tasks = []
        for job_data in batch_jobs:
            task = asyncio.create_task(self._process_with_semaphore(job_data))
            tasks.append(task)
        
        # Wait for all jobs to complete
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Acknowledge all messages
        for msg in batch_messages:
            await msg.ack()
        
        # Stats
        batch_elapsed = (datetime.now() - batch_start).total_seconds()
        self.total_processed += len(batch_jobs)
        
        successful = sum(1 for r in results if isinstance(r, dict) and r.get("status") == "success")
        failed = len(batch_jobs) - successful
        
        # Count by tier
        tier_counts = {}
        for result in results:
            if isinstance(result, dict) and result.get("status") == "success":
                tier = result.get("tier", "unknown")
                tier_counts[tier] = tier_counts.get(tier, 0) + 1
        
        tier_str = ", ".join([f"{t[:3].upper()}:{c}" for t, c in tier_counts.items()]) if tier_counts else ""
        
        print(f"[{self.worker_id}] ✅ BATCH #{self.total_batches} completed in {batch_elapsed:.1f}s")
        print(f"              ✓ {successful} succeeded, ✗ {failed} failed | {tier_str} | Total: {self.total_processed}")
    
    async def _process_with_semaphore(self, job_data: dict):
        """Process job with semaphore control"""
        async with self.semaphore:
            return await process_face_swap_job(job_data)
    
    async def batch_collection_loop(self):
        """Collect jobs into batches"""
        while True:
            await asyncio.sleep(BATCH_TIMEOUT)
            
            async with self.batch_lock:
                if len(self.pending_jobs) >= self.batch_size:
                    asyncio.create_task(self.process_batch())
                elif len(self.pending_jobs) > 0:
                    asyncio.create_task(self.process_batch())
    
    async def on_message(self, message: aio_pika.IncomingMessage):
        """Handle incoming message"""
        try:
            job_data = json.loads(message.body.decode())
            
            # Ensure generation_id exists (handle both formats)
            if "generation_id" not in job_data and "job_id" in job_data:
                job_data["generation_id"] = job_data["job_id"]
            elif "job_id" not in job_data and "generation_id" in job_data:
                job_data["job_id"] = job_data["generation_id"]
            
            async with self.batch_lock:
                self.pending_jobs.append(job_data)
                self.pending_messages.append(message)
                
                # If batch is full, process immediately
                if len(self.pending_jobs) >= self.batch_size:
                    asyncio.create_task(self.process_batch())
        
        except Exception as e:
            print(f"[{self.worker_id}] ❌ Error collecting message: {str(e)}")
            print(f"Message body: {message.body.decode()}")
            await message.reject()
    
    async def start(self):
        """Start consuming messages"""
        print(f"[{self.worker_id}] 🎧 Listening for jobs...")
        print(f"[{self.worker_id}]   Batch size: {self.batch_size}")
        print(f"[{self.worker_id}]   Concurrent videos: {self.max_concurrent_videos}")
        print(f"[{self.worker_id}]   Batch timeout: {BATCH_TIMEOUT}s")
        
        # Start batch collection loop
        self.batch_collection_task = asyncio.create_task(self.batch_collection_loop())
        
        # Start consuming
        await self.queue.consume(self.on_message, no_ack=False)
        
        # Keep running
        await asyncio.Future()

# =============================================================================
# MAIN
# =============================================================================

async def run_worker():
    global redis_client
    
    print(f"\n🚀 Initializing {WORKER_ID}...")
    
    # Connect to Redis
    print(f"📡 Connecting to Redis at {REDIS_HOST}:{REDIS_PORT}...")
    redis_client = redis.Redis(
        host=REDIS_HOST,
        port=REDIS_PORT,
        db=REDIS_DB,
        decode_responses=True
    )
    
    try:
        await redis_client.ping()
        print("✅ Redis connected\n")
    except Exception as e:
        print(f"❌ Redis connection failed: {e}")
        print(f"   Host: {REDIS_HOST}")
        print(f"   Port: {REDIS_PORT}")
        raise SystemExit(1)
    
    print("=" * 80)
    print(f"🚀 Starting Face Swap Worker: {WORKER_ID}")
    print(f"   Job batch size: {BATCH_SIZE} jobs")
    print(f"   Max concurrent videos: {MAX_CONCURRENT_VIDEOS}")
    print(f"   Batch timeout: {BATCH_TIMEOUT}s")
    print(f"   Status updates: Redis ({REDIS_HOST}:{REDIS_PORT})")
    print(f"   Upload folder: {UPLOAD_FOLDER}")
    print("=" * 80 + "\n")
    
    # Create and start worker
    worker = BatchedFaceSwapWorker(
        WORKER_ID,
        max_concurrent_videos=MAX_CONCURRENT_VIDEOS,
        batch_size=BATCH_SIZE
    )
    
    await worker.connect()
    await worker.start()


if __name__ == "__main__":
    try:
        asyncio.run(run_worker())
    except KeyboardInterrupt:
        print("\n👋 Worker stopped by user")
    except SystemExit as e:
        print(f"\n❌ Worker startup failed with code {e.code}")
        sys.exit(e.code)
    except Exception as e:
        print(f"\n❌ Worker crashed: {e}")
        print(traceback.format_exc())
        sys.exit(1)