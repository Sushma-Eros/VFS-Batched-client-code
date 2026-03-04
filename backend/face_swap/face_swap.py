
import cv2
import numpy as np
import os
import json
import logging
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple
from moviepy.editor import VideoFileClip


from face_swap.utils.common import Face
from face_swap.timing_logger import log_timing
from face_swap.triton_detection_client import infer_detection_embedding_1_batch, BATCH_SIZE as TRITON_DETECTION_BATCH_SIZE
from face_swap.triton_perform_faceswap_client import infer_perform_faceswap, infer_perform_faceswap_batch
from face_swap.triton_resnetface_python_client import infer_resnetface_python_single
from config import (
    UPLOAD_FOLDER,
    BASE_DIR,
    RESNETFACE_PYTHON_MAX_PARALLEL_BATCHES,
    TRITON_PERFORM_FACESWAP_URL,
    TRITON_DETECTION_EMBEDDING_2_URL,
    PERFORM_FACESWAP_BATCH_SIZE,
    PERFORM_FACESWAP_MAX_PARALLEL_BATCHES,
)

# 4th endpoint: face swap uses hosted perform_faceswap (reswapper + RealESRGAN); TRITON_PERFORM_FACESWAP_URL required
USE_PERFORM_FACESWAP = bool(TRITON_PERFORM_FACESWAP_URL)

# === Video Enhancement: disabled to avoid grain (use False for clean output like reference pipeline) ===
SHARPEN_BACKGROUND = False
SHARPEN_KERNEL = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])

# Check if OpenCV was built with CUDA support
USE_CUDA = cv2.cuda.getCudaEnabledDeviceCount() > 0
if USE_CUDA:
    print("CUDA acceleration detected for video enhancement.")
else:
    print("CUDA not available for video enhancement. Using CPU fallback.")

def sharpen_frame(frame, kernel):
    """Apply sharpening filter to entire frame using CUDA if available."""
    if USE_CUDA:
        gpu_img = cv2.cuda_GpuMat()
        gpu_img.upload(frame)
        sharpened_gpu = cv2.cuda.filter2D(gpu_img, -1, kernel)
        sharpened = sharpened_gpu.download()
        return sharpened
    else:
        return cv2.filter2D(frame, -1, kernel)
# === END NEW: Video Enhancement Configuration ===

# Get the number of available CPU cores (use 28 for parallel face swap / upload; leave headroom on 32-core)
cpu_cores = os.cpu_count()
PARALLEL_WORKERS = min(32, (cpu_cores or 8))
min_workers = PARALLEL_WORKERS
max_workers = min_workers

# Initialize the ThreadPoolExecutor with the dynamic max_workers
faceswap_executor = ThreadPoolExecutor(max_workers=max_workers)

print(f"Using {max_workers} workers for face swap execution.")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Detection + embedding via hosted arcface only; swap via perform_faceswap.
EMBEDDING_DIM = 512


def _crop_faces_process_single_frame(frame: np.ndarray, frame_number: int, get_embedding: bool) -> Tuple[int, list]:
    """Process one frame via hosted arcface (detection + embedding in one call).
    Returns (frame_number, [(face, face_crop), ...])."""
    try:
        out = infer_resnetface_python_single(frame, url=TRITON_DETECTION_EMBEDDING_2_URL)
    except Exception as e:
        logger.error(f"Error processing frame {frame_number}: {str(e)}")
        return (frame_number, [])
    bboxes = out["bboxes"]
    keypoints = out["keypoints"]
    embeddings = out["embeddings"]
    if bboxes is None or len(bboxes) == 0:
        return (frame_number, [])
    face_list = []
    frame_h, frame_w = frame.shape[:2]
    for i in range(len(bboxes)):
        bbox = bboxes[i]
        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        if (x2 - x1) <= 80 or (y2 - y1) <= 80:
            continue
        det_score = float(bbox[4])
        kps = keypoints[i] if keypoints is not None else None
        emb = embeddings[i] if get_embedding and embeddings is not None and i < len(embeddings) else np.zeros(EMBEDDING_DIM, dtype=np.float32)
        face = Face(bbox=bbox[:4], kps=kps, det_score=det_score)
        face["frame_number"] = frame_number
        face["embedding"] = np.asarray(emb, dtype=np.float32).flatten()
        try:
            # Expand bbox by 35% on all sides for full face crop (same as upload_target_face)
            h, w = (y2 - y1), (x2 - x1)
            margin_y, margin_x = int(h * 0.35), int(w * 0.35)
            y1_e = max(0, y1 - margin_y)
            y2_e = min(frame_h, y2 + margin_y)
            x1_e = max(0, x1 - margin_x)
            x2_e = min(frame_w, x2 + margin_x)
            face_crop = frame[y1_e:y2_e, x1_e:x2_e]
            if face_crop.size == 0:
                continue
            face_list.append((face, face_crop.copy()))
        except Exception:
            continue
    return (frame_number, face_list)


# Max concurrent frames sent to hosted arcface (e.g. 64)
CROP_MAX_CONCURRENT_FRAMES = 64


def _crop_faces_process_frames_chunk(frames_with_idx, get_embedding: bool = True):
    """Process a chunk of (frame, frame_number) for crop_faces; returns list of (frame_number, [(face, face_crop), ...]).
    Kept for compatibility; prefer submitting single frames via _crop_faces_process_single_frame for parallel instance use."""
    result = []
    for frame, frame_number in frames_with_idx:
        fn, face_list = _crop_faces_process_single_frame(frame, frame_number, get_embedding)
        if face_list:
            result.append((fn, face_list))
    return result


FULL_CROP_DONE_FLAG = "full_crop_done.flag"


def _crop_faces_merge_and_save(uid: str, directory: str, ordered_results: list, face_distance: float = 1.5):
    """Merge face results by embedding similarity and save .npy + all_info.json.
    Groups are assigned by comparing face embeddings (same identity = same group). Used by crop_faces and crop_faces_quick."""
    embeddings = []
    all_bboxes = []
    all_kps = []
    all_face_info = {}
    filename_counter = 1
    all_faces = {0: []}
    unique_id = 0

    for fn, face_list in ordered_results:
        for face, face_crop in face_list:
            if unique_id == 0:
                sim_id = 0
                unique_id += 1
            else:
                max_sim = 0
                max_index = unique_id
                for group_id, known_faces in all_faces.items():
                    if not known_faces:
                        continue
                    similarities = np.array([
                        np.sum(np.square(face.normed_embedding - known_face.normed_embedding))
                        for known_face in known_faces
                    ])
                    group_sim = np.mean(similarities < face_distance)
                    if group_sim > max_sim:
                        max_sim = group_sim
                        max_index = group_id
                sim_id = max_index if max_sim > 0.25 else unique_id
                if sim_id == unique_id:
                    unique_id += 1
            face['group_id'] = sim_id
            if sim_id in all_faces:
                all_faces[sim_id].append(face)
            else:
                all_faces[sim_id] = [face]
            try:
                sim_id_directory = os.path.join(directory, str(sim_id))
                os.makedirs(sim_id_directory, exist_ok=True)
                filename = f"images_{filename_counter}.jpg"
                cv2.imwrite(os.path.join(sim_id_directory, filename), face_crop)
                filename_counter += 1
            except Exception as e:
                logger.warning(f"Error saving face crop: {str(e)}")
                continue
            if fn in all_face_info:
                if face['group_id'] in all_face_info[fn]:
                    all_face_info[fn][face['group_id']].append(len(embeddings))
                else:
                    all_face_info[fn][face['group_id']] = [len(embeddings)]
            else:
                all_face_info[fn] = {face['group_id']: [len(embeddings)]}
            embeddings.append(face['embedding'])
            all_bboxes.append(face['bbox'])
            all_kps.append(face['kps'])
    np.save(os.path.join(UPLOAD_FOLDER, uid, 'face_embeddings.npy'), embeddings)
    np.save(os.path.join(UPLOAD_FOLDER, uid, 'face_bboxes.npy'), all_bboxes)
    np.save(os.path.join(UPLOAD_FOLDER, uid, 'face_kps.npy'), all_kps)
    info = {'max_groups': unique_id, 'all_face_info': all_face_info}
    with open(os.path.join(UPLOAD_FOLDER, uid, 'all_info.json'), 'w') as file:
        json.dump(info, file, indent=4)


def crop_faces_quick(video_path: str, uid: str):
    """
    Sample 1 frame per second for fast response. Writes to cropped_faces_quick so
    process_cropped_faces_sync(preview_from_quick=True) can return face_groups_detected quickly.
    Full extraction runs in background via crop_faces() to cropped_faces.
    """
    try:
        t_crop_start = time.perf_counter()
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        if total_frames <= 0:
            cap.release()
            np.save(os.path.join(UPLOAD_FOLDER, uid, 'face_embeddings.npy'), np.array([]))
            np.save(os.path.join(UPLOAD_FOLDER, uid, 'face_bboxes.npy'), [])
            np.save(os.path.join(UPLOAD_FOLDER, uid, 'face_kps.npy'), [])
            with open(os.path.join(UPLOAD_FOLDER, uid, 'all_info.json'), 'w') as f:
                json.dump({'max_groups': 0, 'all_face_info': {}}, f, indent=4)
            return
        sample_interval = max(1, int(round(fps)))
        sample_indices = list(range(0, total_frames, sample_interval))
        directory = os.path.join(UPLOAD_FOLDER, uid, "cropped_faces_quick")
        os.makedirs(directory, exist_ok=True)
        frames_for_chunks = []
        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue
            frames_for_chunks.append((frame.copy(), idx))
        cap.release()
        cap = None
        frame_extraction_time = time.perf_counter() - t_crop_start
        logger.info(f"[TIMING] {uid} | crop_faces_quick | frame_extraction: {frame_extraction_time:.2f}s")
        if not frames_for_chunks:
            np.save(os.path.join(UPLOAD_FOLDER, uid, 'face_embeddings.npy'), np.array([]))
            np.save(os.path.join(UPLOAD_FOLDER, uid, 'face_bboxes.npy'), [])
            np.save(os.path.join(UPLOAD_FOLDER, uid, 'face_kps.npy'), [])
            with open(os.path.join(UPLOAD_FOLDER, uid, 'all_info.json'), 'w') as f:
                json.dump({'max_groups': 0, 'all_face_info': {}}, f, indent=4)
            return
        # Send as frames in batches of 32, multiple batches in parallel (e.g. 4 batch requests at a time)
        batch_size = TRITON_DETECTION_BATCH_SIZE
        num_batches = max(1, (len(frames_for_chunks) + batch_size - 1) // batch_size)
        max_workers = min(RESNETFACE_PYTHON_MAX_PARALLEL_BATCHES, num_batches)

        def process_batch(batch_start):
            batch_frames = frames_for_chunks[batch_start:batch_start + batch_size]
            orig_frames = [f for f, _ in batch_frames]
            frame_indices = [fn for _, fn in batch_frames]
            ref_h, ref_w = orig_frames[0].shape[:2]
            frames_for_infer = []
            for f in orig_frames:
                if f.shape[0] != ref_h or f.shape[1] != ref_w:
                    frames_for_infer.append(cv2.resize(f, (ref_w, ref_h)))
                else:
                    frames_for_infer.append(f)
            try:
                out = infer_detection_embedding_1_batch(frames_for_infer)
            except Exception as e:
                logger.warning(f"Triton arcface batch failed for batch at {batch_start}: {e}")
                return []
            bboxes = out["bboxes"]
            keypoints = out["keypoints"]
            embeddings = out["embeddings"]
            batch_indices = out["batch_indices"]
            if len(bboxes) == 0:
                return []
            batch_results = []
            for b in range(len(orig_frames)):
                frame_orig = orig_frames[b]
                frame_idx = frame_indices[b]
                mask = (batch_indices == b)
                if not np.any(mask):
                    continue
                bboxes_b = bboxes[mask]
                kps_b = keypoints[mask]
                embs_b = embeddings[mask]
                face_list = []
                h, w = frame_orig.shape[:2]
                for i in range(len(bboxes_b)):
                    bbox = bboxes_b[i]
                    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                    if (x2 - x1) <= 80 or (y2 - y1) <= 80:
                        continue
                    # Expand bbox by 35% on all sides for full face crop (same as upload_target_face)
                    bw, bh = (x2 - x1), (y2 - y1)
                    margin_x, margin_y = int(bw * 0.35), int(bh * 0.35)
                    x1_e, y1_e = max(0, x1 - margin_x), max(0, y1 - margin_y)
                    x2_e, y2_e = min(w, x2 + margin_x), min(h, y2 + margin_y)
                    if x2_e <= x1_e or y2_e <= y1_e:
                        continue
                    face = Face(bbox=bbox[:4], kps=kps_b[i], det_score=float(bbox[4]), embedding=embs_b[i])
                    face['frame_number'] = frame_idx
                    try:
                        face_crop = frame_orig[y1_e:y2_e, x1_e:x2_e]
                        if face_crop.size == 0:
                            continue
                        face_list.append((face, face_crop.copy()))
                    except Exception:
                        continue
                if face_list:
                    batch_results.append((frame_idx, face_list))
            return batch_results

        ordered_results = []
        t_model_start = time.perf_counter()
        batch_starts = list(range(0, len(frames_for_chunks), batch_size))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(process_batch, start) for start in batch_starts]
            for fut in as_completed(futures):
                ordered_results.extend(fut.result())
        model_time = time.perf_counter() - t_model_start
        logger.info(f"[TIMING] {uid} | crop_faces_quick | model_inference: {model_time:.2f}s ({len(frames_for_chunks)} frames)")
        log_timing("detection_model_time_all_frames", model_time, uid=uid, num_frames=len(frames_for_chunks))
        ordered_results.sort(key=lambda x: x[0])
        t_merge_start = time.perf_counter()
        _crop_faces_merge_and_save(uid, directory, ordered_results)
        merge_time = time.perf_counter() - t_merge_start
        elapsed = time.perf_counter() - t_crop_start
        logger.info(f"[TIMING] {uid} | crop_faces_quick | merge_and_save: {merge_time:.2f}s")
        logger.info(f"[TIMING] {uid} | crop_faces_quick | total: {elapsed:.2f}s (extract={frame_extraction_time:.2f}s + model={model_time:.2f}s + merge={merge_time:.2f}s)")
        log_timing("crop_faces_quick", elapsed, uid=uid, num_frames=len(frames_for_chunks))
        logger.info(f"[QUICK] crop_faces_quick done for {uid} ({len(sample_indices)} frames at 1 fps)")
    except Exception as e:
        logger.error(f"Error in crop_faces_quick: {str(e)}")
        raise
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


def wait_for_full_crop(uid: str, timeout_sec: float = 300, poll_interval: float = 2.0) -> bool:
    """Wait for full_crop_done.flag so face swap uses complete frame data. Returns True if ready, False if timeout."""
    flag_path = os.path.join(UPLOAD_FOLDER, uid, FULL_CROP_DONE_FLAG)
    elapsed = 0.0
    while elapsed < timeout_sec:
        if os.path.isfile(flag_path):
            return True
        time.sleep(poll_interval)
        elapsed += poll_interval
    return False


def crop_faces(video_path: str, uid: str):
    t_start = time.perf_counter()
    try:
        print(f"[BACKGROUND] Full crop_faces started for {uid}")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: {video_path}")

        directory = os.path.join(UPLOAD_FOLDER, uid, "cropped_faces")
        os.makedirs(directory, exist_ok=True)

        # Read all frames (no chunking)
        all_frames = []
        frame_number = -1
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_number += 1
            all_frames.append((frame.copy(), frame_number))
        cap.release()
        cap = None
        frame_extraction_time = time.perf_counter() - t_start
        print(f"[BACKGROUND] Full crop: read {len(all_frames)} frames for {uid} | frame_extraction: {frame_extraction_time:.2f}s")

        if not all_frames:
            np.save(os.path.join(UPLOAD_FOLDER, uid, 'face_embeddings.npy'), np.array([]))
            np.save(os.path.join(UPLOAD_FOLDER, uid, 'face_bboxes.npy'), [])
            np.save(os.path.join(UPLOAD_FOLDER, uid, 'face_kps.npy'), [])
            with open(os.path.join(UPLOAD_FOLDER, uid, 'all_info.json'), 'w') as file:
                json.dump({'max_groups': 0, 'all_face_info': {}}, file, indent=4)
            return

        # Full background crop uses arcface (same as uploadvideo / crop_faces_quick)
        frames_for_chunks = all_frames
        batch_size = TRITON_DETECTION_BATCH_SIZE
        num_batches = max(1, (len(frames_for_chunks) + batch_size - 1) // batch_size)
        max_workers = min(RESNETFACE_PYTHON_MAX_PARALLEL_BATCHES, num_batches)

        def process_batch(batch_start):
            batch_frames = frames_for_chunks[batch_start:batch_start + batch_size]
            orig_frames = [f for f, _ in batch_frames]
            frame_indices = [fn for _, fn in batch_frames]
            ref_h, ref_w = orig_frames[0].shape[:2]
            frames_for_infer = []
            for f in orig_frames:
                if f.shape[0] != ref_h or f.shape[1] != ref_w:
                    frames_for_infer.append(cv2.resize(f, (ref_w, ref_h)))
                else:
                    frames_for_infer.append(f)
            try:
                out = infer_detection_embedding_1_batch(frames_for_infer)
            except Exception as e:
                logger.warning(f"Triton arcface batch failed for batch at {batch_start}: {e}")
                return []
            bboxes = out["bboxes"]
            keypoints = out["keypoints"]
            embeddings = out["embeddings"]
            batch_indices = out["batch_indices"]
            if len(bboxes) == 0:
                return []
            batch_results = []
            for b in range(len(orig_frames)):
                frame_orig = orig_frames[b]
                frame_idx = frame_indices[b]
                mask = (batch_indices == b)
                if not np.any(mask):
                    continue
                bboxes_b = bboxes[mask]
                kps_b = keypoints[mask]
                embs_b = embeddings[mask]
                face_list = []
                h, w = frame_orig.shape[:2]
                for i in range(len(bboxes_b)):
                    bbox = bboxes_b[i]
                    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                    if (x2 - x1) <= 80 or (y2 - y1) <= 80:
                        continue
                    # Expand bbox by 35% on all sides for full face crop (same as upload_target_face)
                    bw, bh = (x2 - x1), (y2 - y1)
                    margin_x, margin_y = int(bw * 0.35), int(bh * 0.35)
                    x1_e, y1_e = max(0, x1 - margin_x), max(0, y1 - margin_y)
                    x2_e, y2_e = min(w, x2 + margin_x), min(h, y2 + margin_y)
                    if x2_e <= x1_e or y2_e <= y1_e:
                        continue
                    face = Face(bbox=bbox[:4], kps=kps_b[i], det_score=float(bbox[4]), embedding=embs_b[i])
                    face['frame_number'] = frame_idx
                    try:
                        face_crop = frame_orig[y1_e:y2_e, x1_e:x2_e]
                        if face_crop.size == 0:
                            continue
                        face_list.append((face, face_crop.copy()))
                    except Exception:
                        continue
                if face_list:
                    batch_results.append((frame_idx, face_list))
            return batch_results

        ordered_results = []
        t_model_start = time.perf_counter()
        batch_starts = list(range(0, len(frames_for_chunks), batch_size))
        num_batches = len(batch_starts)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(process_batch, start) for start in batch_starts]
            for done, fut in enumerate(as_completed(futures)):
                ordered_results.extend(fut.result())
                print(f"[BACKGROUND] Full crop: batch {done + 1}/{num_batches} done ({len(ordered_results)} face results so far) for {uid}")
        model_time = time.perf_counter() - t_model_start
        logger.info(f"[TIMING] {uid} | crop_faces (full) | model_inference: {model_time:.2f}s ({len(all_frames)} frames)")
        print(f"[BACKGROUND] Full crop | model_inference: {model_time:.2f}s for {uid}")
        log_timing("crop_faces_model_time_all_frames", model_time, uid=uid, num_frames=len(all_frames))
        ordered_results.sort(key=lambda x: x[0])
        t_merge_start = time.perf_counter()
        try:
            _crop_faces_merge_and_save(uid, directory, ordered_results)
        except Exception as e:
            logger.error(f"Error saving processed data: {str(e)}")
            raise
        merge_time = time.perf_counter() - t_merge_start
        total_time = time.perf_counter() - t_start
        print(f"[BACKGROUND] Full crop | merge_and_save: {merge_time:.2f}s | total: {total_time:.2f}s (extract={frame_extraction_time:.2f}s + model={model_time:.2f}s + merge={merge_time:.2f}s)")
        log_timing("crop_faces", total_time, uid=uid, num_frames=len(all_frames))
        flag_path = os.path.join(UPLOAD_FOLDER, uid, FULL_CROP_DONE_FLAG)
        try:
            with open(flag_path, 'w') as f:
                f.write('1')
        except Exception as e:
            logger.warning(f"Could not write full_crop_done flag: {e}")
        print(f"[BACKGROUND] Full crop_faces completed for {uid} ({len(all_frames)} frames in {time.perf_counter() - t_start:.2f}s)")

    except Exception as e:
        logger.error(f"Error in crop_faces: {str(e)}")
        raise
    finally:
        if cap is not None:
            cap.release()
            
 
def _find_first_frame_with_group(frame_face_info, group_id):
    """Return the first (minimum) frame index that has this group_id, or None."""
    gid_str = str(int(group_id))
    try:
        frame_indices_with_group = [int(fn_str) for fn_str in frame_face_info if gid_str in frame_face_info.get(fn_str, {})]
        return min(frame_indices_with_group) if frame_indices_with_group else None
    except (ValueError, TypeError):
        return None


def _find_previous_frame_with_group(frame_face_info, frame_idx, group_id):
    """Return the largest frame index < frame_idx that has this group_id, or None."""
    gid_str = str(int(group_id))
    try:
        candidates = [int(fn_str) for fn_str in frame_face_info if gid_str in frame_face_info.get(fn_str, {}) and int(fn_str) < frame_idx]
        return max(candidates) if candidates else None
    except (ValueError, TypeError):
        return None


def _collect_frame_swap_faces(frame_face_info, frame_idx, group_ids, group_new_faces, all_bboxes, all_kps):
    """Collect source_embeddings (N,512), target_bboxes (N,5), target_keypoints (N,5,2) for faces to swap in this frame.
    If the current frame has no face data for a requested group, use bbox/kp from the first frame where the group
    appears (for frames before that) or the previous frame that had the group (for gaps). Never use a future frame's
    bbox so the swapped face does not jump or move incorrectly."""
    group_ids_set = {int(g) for g in group_ids}
    emb_list, bbox_list, kp_list = [], [], []
    current_frame_data = frame_face_info.get(str(frame_idx)) or {}

    for gid in group_ids_set:
        new_face = group_new_faces.get(gid)
        if new_face is None:
            continue
        emb = getattr(new_face, 'embedding', None)
        if emb is None:
            continue
        emb_arr = np.asarray(emb, dtype=np.float32)
        if np.linalg.norm(emb_arr) < 1e-8:
            continue
        gid_str = str(gid)
        indices_to_use = None
        if gid_str in current_frame_data:
            indices_to_use = current_frame_data[gid_str]
        else:
            # Person not detected in this frame - skip, don't use stale bbox
            print(f"[DEBUG _collect] gid={gid}: not in frame {frame_idx}, skipping")
            continue
        # gid_str = str(gid)
        # indices_to_use = None
        # if gid_str in current_frame_data:
        #     indices_to_use = current_frame_data[gid_str]
        # else:
        #     first_fn = _find_first_frame_with_group(frame_face_info, gid)
        #     if first_fn is None:
        #         continue
        #     if frame_idx < first_fn:
        #         ref_fn = first_fn
        #     else:
        #         ref_fn = _find_previous_frame_with_group(frame_face_info, frame_idx, gid) or first_fn
        #     if str(ref_fn) in frame_face_info and gid_str in frame_face_info[str(ref_fn)]:
        #         indices_to_use = frame_face_info[str(ref_fn)][gid_str]

        if not indices_to_use:
            continue
        for gi in indices_to_use:
            bbox = np.asarray(all_bboxes[gi], dtype=np.float32)
            if bbox.ndim == 1 and bbox.size == 4:
                bbox = np.append(bbox, 1.0)
            bbox_list.append(bbox)
            kp_list.append(np.asarray(all_kps[gi], dtype=np.float32))
            emb = np.asarray(emb_arr, dtype=np.float32)
            emb_list.append(emb.reshape(-1)[:512])

    if not emb_list:
        return None, None, None
    source_embeddings = np.stack(emb_list, axis=0)
    if np.linalg.norm(source_embeddings) < 1e-8:
        logger.error(f"[_collect_frame_swap_faces] frame {frame_idx}: source_embeddings are zeros (check new_faces_meta embedding)")
        return None, None, None
    target_bboxes = np.stack(bbox_list, axis=0)
    target_keypoints = np.stack(kp_list, axis=0)
    return source_embeddings, target_bboxes, target_keypoints


def _process_single_frame_faceswap(frame_idx, frame, frame_face_info, group_ids, group_new_faces, all_bboxes, all_kps):
    """Run infer_perform_faceswap for one frame. Returns (frame_idx, processed_frame or None on error)."""
    try:
        processed_frame = frame.copy()
        source_emb, target_bboxes, target_kps = _collect_frame_swap_faces(
            frame_face_info, frame_idx, group_ids, group_new_faces, all_bboxes, all_kps
        )
        if source_emb is not None:
            processed_frame = infer_perform_faceswap(
                source_emb, processed_frame, target_bboxes, target_kps
            )
        if SHARPEN_BACKGROUND:
            processed_frame = sharpen_frame(processed_frame, SHARPEN_KERNEL)
        return (frame_idx, processed_frame)
    except Exception as e:
        logger.error(f"Failed to process frame {frame_idx}: {str(e)}")
        return (frame_idx, frame.copy())


def process_frame_batch(batch_data): 
    batch_frames, batch_indices, frame_face_info, group_ids, group_new_faces, all_embeddings, all_bboxes, all_kps = batch_data 
    processed_batch = [] 
    try: 
        if USE_PERFORM_FACESWAP:
            # Try swap for every frame (use nearest-frame fallback when current frame has no face data for a group)
            swap_frames = list(zip(batch_indices, batch_frames))
            batch_size = PERFORM_FACESWAP_BATCH_SIZE
            for start in range(0, len(swap_frames), batch_size):
                chunk = swap_frames[start:start + batch_size]
                batch_inputs = []
                swap_indices_in_chunk = []  # frame_idx for each entry in batch_inputs
                for frame_idx, frame in chunk:
                    source_emb, target_bboxes, target_kps = _collect_frame_swap_faces(
                        frame_face_info, frame_idx, group_ids, group_new_faces, all_bboxes, all_kps
                    )
                    if source_emb is not None:
                        batch_inputs.append((source_emb, frame.copy(), target_bboxes, target_kps))
                        swap_indices_in_chunk.append(frame_idx)
                    else:
                        processed_frame = frame.copy()
                        if SHARPEN_BACKGROUND:
                            processed_frame = sharpen_frame(processed_frame, SHARPEN_KERNEL)
                        processed_batch.append((frame_idx, processed_frame))
                if batch_inputs:
                    try:
                        enhanced = infer_perform_faceswap_batch(batch_inputs)
                        for i, frame_idx in enumerate(swap_indices_in_chunk):
                            processed_frame = enhanced[i] if i < len(enhanced) else chunk[0][1].copy()
                            if SHARPEN_BACKGROUND:
                                processed_frame = sharpen_frame(processed_frame, SHARPEN_KERNEL)
                            processed_batch.append((frame_idx, processed_frame))
                    except Exception as e:
                        logger.error(f"perform_faceswap_batch failed: {e}, falling back to single-frame")
                        for (frame_idx, frame) in chunk:
                            if frame_idx in swap_indices_in_chunk:
                                try:
                                    _, processed_frame = _process_single_frame_faceswap(
                                        frame_idx, frame, frame_face_info, group_ids, group_new_faces,
                                        all_bboxes, all_kps,
                                    )
                                    processed_batch.append((frame_idx, processed_frame))
                                except Exception as e2:
                                    logger.error(f"Frame {frame_idx} failed: {e2}")
                                    processed_batch.append((frame_idx, frame.copy()))
            processed_batch.sort(key=lambda x: x[0])
            return processed_batch
        raise RuntimeError("TRITON_PERFORM_FACESWAP_URL must be set. Face swap uses hosted perform_faceswap only.")
    except Exception as e: 
        logger.error(f"Batch processing failed: {str(e)}") 
        for i, (frame_idx, frame) in enumerate(zip(batch_indices, batch_frames)): 
            processed_batch.append((frame_idx, frame)) 
    return processed_batch

def process_frames_batched(uid, frames, all_face_info, group_ids, group_new_faces, all_embeddings, all_bboxes, all_kps):
    total_frames = len(frames)
    print(f"[BACKGROUND] Face swap started for {uid} ({total_frames} frames)")
    if USE_PERFORM_FACESWAP:
        batch_size = max(1, min(PERFORM_FACESWAP_BATCH_SIZE, total_frames))
        num_batches = (total_frames + batch_size - 1) // batch_size
        frame_workers = min(
            PERFORM_FACESWAP_MAX_PARALLEL_BATCHES or num_batches,
            num_batches,
            PARALLEL_WORKERS,
        )
        print(f"[BACKGROUND] Face swap: {num_batches} batches of up to {batch_size} frames, {frame_workers} batches in parallel")
    else:
        frame_workers = min(PARALLEL_WORKERS, os.cpu_count() or 8)
        batch_size = max(1, total_frames // (frame_workers * 2))
        print(f"[INFO] Using {frame_workers} workers with batch size {batch_size}")
    
    batches = []
    for i in range(0, total_frames, batch_size):
        batch_frames = frames[i:i + batch_size]
        batch_indices = list(range(i, min(i + batch_size, total_frames)))
        batch_data = (batch_frames, batch_indices, all_face_info, group_ids, group_new_faces, all_embeddings, all_bboxes, all_kps)
        batches.append(batch_data)
    
    print(f"[INFO] Created {len(batches)} batches for processing")
    
    processed_frames = [None] * total_frames
    
    with ThreadPoolExecutor(max_workers=frame_workers) as executor:
        future_to_batch = {
            executor.submit(process_frame_batch, batch_data): i 
            for i, batch_data in enumerate(batches)
        }
        
        completed_batches = 0
        for future in as_completed(future_to_batch):
            batch_results = future.result()
            
            for frame_idx, processed_frame in batch_results:
                processed_frames[frame_idx] = processed_frame
            
            completed_batches += 1
            progress = (completed_batches / len(batches)) * 100
            print(f"[BACKGROUND] Face swap: batch {completed_batches}/{len(batches)} done ({progress:.1f}%) for {uid}")
            # Write progress to file
            write_progress(uid, round(progress, 1))
    
    print(f"[BACKGROUND] Face swap completed for {uid} ({total_frames} frames)")
    return processed_frames

def write_video_output_fast(processed_frames, video_info, result_file_path, input_file_path):
    print("[INFO] Writing processed frames to video...")
    
    temp_output = os.path.join(os.path.dirname(result_file_path), 'temp_' + os.path.basename(result_file_path))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(
        temp_output,
        fourcc,
        video_info['fps'],
        (video_info['width'], video_info['height'])
    )
    
    chunk_size = 100
    for i in range(0, len(processed_frames), chunk_size):
        chunk = processed_frames[i:i + chunk_size]
        for frame in chunk:
            out.write(frame)
        
        if i % (chunk_size * 5) == 0:
            progress = (i / len(processed_frames)) * 100
            # print(f"[PROGRESS] Written {i}/{len(processed_frames)} frames ({progress:.1f}%)")
    
    out.release()
    print(f"[SUCCESS] Video written to {temp_output}")
    
    try:
        print("[INFO] Adding audio to final video...")
        original_video = VideoFileClip(input_file_path)
        face_swapped_video = VideoFileClip(temp_output)

        final_video = face_swapped_video.set_audio(original_video.audio)
        final_video.write_videofile(
            result_file_path,
            codec='libx264',
            audio_codec='aac',
            remove_temp=True,
            verbose=False,
            logger=None,
            threads=8
        )

        original_video.close()
        face_swapped_video.close()
        print(f"[SUCCESS] Final video saved to {result_file_path}")

    except Exception as e:
        print(f"[WARNING] Error processing audio: {str(e)}")
        if os.path.exists(temp_output):
            os.rename(temp_output, result_file_path)
            print(f"[INFO] Video saved without audio to {result_file_path}")
    finally:
        if os.path.exists(temp_output):
            try:
                os.remove(temp_output)
            except Exception as e:
                print(f"[WARNING] Error removing temporary file: {str(e)}")

def run_face_swap(uid, all_face_info, group_ids, all_embeddings, all_bboxes, all_kps, input_file_path, result_file_path):
    print(f"[INFO] Starting ultra-optimized face swap for generation {uid}")
    start_time = time.time()
    
    try:
        print("[INFO] Loading target faces...")
        group_ids = [int(g) for g in group_ids]
        group_new_faces = {}
        for gi in group_ids:
            new_face = get_processed_face(
                os.path.join(UPLOAD_FOLDER, uid, 'new_faces', f'{gi}.jpg'),
                uid=uid, group_id=str(gi)
            )
            group_new_faces[gi] = new_face
            emb = getattr(new_face, 'embedding', None)
            if emb is not None:
                norm_val = float(np.linalg.norm(np.asarray(emb)))
                print(f"[INFO] Target face group {gi}: embedding norm={norm_val:.4f}")
            else:
                print(f"[INFO] Target face group {gi}: WARNING - no embedding")
        print(f"[INFO] Loaded {len(group_new_faces)} target faces")

        cap = cv2.VideoCapture(input_file_path)
        if not cap.isOpened():
            raise ValueError("Unable to read input video")
            
        video_info = {
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        }
        cap.release()
        
        total_frames = video_info['total_frames']
        estimated_memory_mb = (total_frames * video_info['width'] * video_info['height'] * 3) / (1024 * 1024)
        
        print(f"[INFO] Video info: {total_frames} frames, {estimated_memory_mb:.1f}MB estimated")
        
        if estimated_memory_mb > 6000 or total_frames > 3000:
            print(f"[WARNING] Large video detected, using optimized sequential processing")
            return run_face_swap_streaming(uid, all_face_info, group_ids, all_embeddings, all_bboxes, all_kps, input_file_path, result_file_path)
        
        print("[INFO] Reading frames for batch processing...")
        frames = []
        cap = cv2.VideoCapture(input_file_path)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
        
        print(f"[INFO] Loaded {len(frames)} frames into memory")
        
        # Write initial progress
        write_progress(uid, 0.0)
        processed_frames = process_frames_batched(
            uid, frames, all_face_info, group_ids, group_new_faces, 
            all_embeddings, all_bboxes, all_kps
        )
        
        write_video_output_fast(processed_frames, video_info, result_file_path, input_file_path)
        
        # Write 100% progress at end
        write_progress(uid, 100.0)
        end_time = time.time()
        processing_time = end_time - start_time
        fps_processed = total_frames / processing_time
        log_timing("run_face_swap", processing_time, uid=uid, total_frames=total_frames)
        print(f"[SUCCESS] Face swap completed in {processing_time:.2f} seconds")
        print(f"[STATS] Processed {fps_processed:.2f} frames per second")
        
    except Exception as e:
        print(f"[ERROR] Optimized face swap failed: {str(e)}")
        print("[INFO] Falling back to streaming processing...")
        return run_face_swap_streaming(uid, all_face_info, group_ids, all_embeddings, all_bboxes, all_kps, input_file_path, result_file_path)

def run_face_swap_streaming(uid, all_face_info, group_ids, all_embeddings, all_bboxes, all_kps, input_file_path, result_file_path):
    print("[INFO] Using optimized streaming processing with parallel workers")
    start_time = time.time()
    group_ids = [int(g) for g in group_ids]
    group_new_faces = {}
    for gi in group_ids:
        new_face = get_processed_face(
            os.path.join(UPLOAD_FOLDER, uid, 'new_faces', f'{gi}.jpg'),
            uid=uid, group_id=str(gi)
        )
        group_new_faces[gi] = new_face
        emb = getattr(new_face, 'embedding', None)
        if emb is not None:
            norm_val = float(np.linalg.norm(np.asarray(emb)))
            print(f"[INFO] Target face group {gi}: embedding norm={norm_val:.4f}")
        else:
            print(f"[INFO] Target face group {gi}: WARNING - no embedding")

    temp_output = os.path.join(UPLOAD_FOLDER, uid, 'temp_streaming.mp4')

    cap = cv2.VideoCapture(input_file_path)
    if not cap.isOpened():
        raise ValueError("Unable to read input video")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_output, fourcc, fps, (frame_width, frame_height))

    batch_size = PERFORM_FACESWAP_BATCH_SIZE if USE_PERFORM_FACESWAP else 32
    frame_batch = []
    frame_indices = []
    frame_number = 0
    streaming_workers = min(PARALLEL_WORKERS, (os.cpu_count() or 8))
    pending_futures = []
    
    print(f"[INFO] Processing {total_frames} frames in batches of {batch_size} with {streaming_workers} parallel workers")
    write_progress(uid, 0.0)

    with ThreadPoolExecutor(max_workers=streaming_workers) as streaming_executor:
        while True:
            ret, frame = cap.read()
            if not ret:
                if frame_batch:
                    processed_batch = process_streaming_batch(
                        frame_batch, frame_indices, all_face_info, group_ids, 
                        group_new_faces, all_embeddings, all_bboxes, all_kps
                    )
                    for processed_frame in processed_batch:
                        out.write(processed_frame)
                break

            frame_batch.append(frame)
            frame_indices.append(frame_number)
            
            if len(frame_batch) >= batch_size:
                batch_frames_copy = list(frame_batch)
                batch_indices_copy = list(frame_indices)
                fut = streaming_executor.submit(
                    process_streaming_batch,
                    batch_frames_copy, batch_indices_copy, all_face_info, group_ids,
                    group_new_faces, all_embeddings, all_bboxes, all_kps
                )
                pending_futures.append(fut)
                frame_batch = []
                frame_indices = []
                
                while pending_futures and pending_futures[0].done():
                    processed_batch = pending_futures.pop(0).result()
                    for processed_frame in processed_batch:
                        out.write(processed_frame)
                
                if frame_number % 320 == 0:
                    progress = (frame_number / total_frames) * 100
                    print(f"[PROGRESS] Processed {frame_number}/{total_frames} frames ({progress:.1f}%)")
                    write_progress(uid, round(progress, 1))
            
            frame_number += 1

        for fut in pending_futures:
            processed_batch = fut.result()
            for processed_frame in processed_batch:
                out.write(processed_frame)

    cap.release()
    out.release()
    # Write 100% progress at end
    write_progress(uid, 100.0)
    elapsed = time.time() - start_time
    log_timing("run_face_swap_streaming", elapsed, uid=uid, total_frames=total_frames)
    print(f"[SUCCESS] Streaming face swap completed for {uid}")

    try:
        original_video = VideoFileClip(input_file_path)
        face_swapped_video = VideoFileClip(temp_output)
        final_video = face_swapped_video.set_audio(original_video.audio)
        final_video.write_videofile(
            result_file_path,
            codec='libx264',
            audio_codec='aac',
            remove_temp=True,
            verbose=False,
            logger=None,
            threads=8
        )
        original_video.close()
        face_swapped_video.close()
    except Exception as e:
        print(f"Error processing audio: {str(e)}")
        if os.path.exists(temp_output):
            os.rename(temp_output, result_file_path)
    finally:
        if os.path.exists(temp_output):
            try:
                os.remove(temp_output)
            except Exception as e:
                print(f"Error removing temporary file: {str(e)}")

def process_streaming_batch(frame_batch, frame_indices, all_face_info, group_ids, group_new_faces, all_embeddings, all_bboxes, all_kps):
    if USE_PERFORM_FACESWAP:
        # Try swap for every frame (nearest-frame fallback when current frame has no face data)
        batch_workers = min(len(frame_batch), PERFORM_FACESWAP_BATCH_SIZE, 32)
        results = [None] * len(frame_batch)
        swap_indices = [(i, frame_idx, frame) for i, (frame, frame_idx) in enumerate(zip(frame_batch, frame_indices))]
        if swap_indices:
            with ThreadPoolExecutor(max_workers=batch_workers) as executor:
                futures = {}
                for i, frame_idx, frame in swap_indices:
                    fut = executor.submit(
                        _process_single_frame_faceswap,
                        frame_idx, frame, all_face_info, group_ids, group_new_faces, all_bboxes, all_kps,
                    )
                    futures[fut] = (i, frame_idx)
                for future in as_completed(futures):
                    i, _ = futures[future]
                    _, processed_frame = future.result()
                    results[i] = processed_frame
        for i in range(len(frame_batch)):
            if results[i] is None:
                frame, frame_idx = frame_batch[i], frame_indices[i]
                results[i] = frame.copy()
                if SHARPEN_BACKGROUND:
                    results[i] = sharpen_frame(results[i], SHARPEN_KERNEL)
        return results
    raise RuntimeError("TRITON_PERFORM_FACESWAP_URL must be set. Face swap uses hosted perform_faceswap only.")

def get_processed_face(img_path: str, uid: str = None, group_id: str = None) -> Face:
    """Load face from image. If uid/group_id and new_faces_meta exist with embedding, use saved bbox/kps/embedding (no ResnetFace/ArcFace)."""
    try:
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image file not found: {img_path}")
            
        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"Failed to read image: {img_path}")

        bbox = None
        kps = None
        det_score = 0.0
        embedding = None

        if uid is not None and group_id is not None:
            meta_path = os.path.join(UPLOAD_FOLDER, uid, 'new_faces_meta', f"{group_id}.json")
            if os.path.exists(meta_path):
                with open(meta_path, 'r') as f:
                    meta = json.load(f)
                bbox = np.array(meta['bbox'])
                kps = np.array(meta['kps'])
                det_score = meta.get('det_score', 0.0)
                if 'embedding' in meta and meta['embedding'] is not None:
                    embedding = np.array(meta['embedding'], dtype=np.float32)
                    emb_norm = float(np.linalg.norm(embedding))
                    if emb_norm < 1e-8:
                        logger.warning(f"[get_processed_face] Meta embedding for group {group_id} is zero (norm={emb_norm}), will recompute via ArcFace")
                        embedding = None
                    else:
                        logger.info(f"[get_processed_face] Loaded embedding from meta for group {group_id}, norm={emb_norm:.4f}")
            else:
                logger.warning(f"[get_processed_face] Meta not found at {meta_path}, will compute embedding via ArcFace")

        if embedding is not None and bbox is not None and kps is not None:
            face = Face(bbox=bbox, kps=kps, det_score=det_score)
            face['embedding'] = embedding
            return face

        # Fallback: compute embedding via arcface (same Triton URL as uploadnewfaces)
        try:
            # Debug: print input image we send to arcface
            print(f"[DEBUG get_processed_face] Input image path: {img_path}", flush=True)
            print(f"[DEBUG get_processed_face] Input image shape: {image.shape}, dtype: {image.dtype}", flush=True)
            print(f"[DEBUG get_processed_face] Input image min: {image.min()}, max: {image.max()}, mean: {image.mean():.2f}", flush=True)
            print(f"[DEBUG get_processed_face] Triton URL: {TRITON_DETECTION_EMBEDDING_2_URL}", flush=True)
            out = infer_resnetface_python_single(image, url=TRITON_DETECTION_EMBEDDING_2_URL)
            bboxes_out = out["bboxes"]
            keypoints_out = out["keypoints"]
            embeddings_out = out["embeddings"]
            # Debug: print embeddings returned by arcface
            emb_arr = np.asarray(embeddings_out, dtype=np.float32)
            emb_norm = float(np.linalg.norm(emb_arr))
            emb_min, emb_max = float(np.min(emb_arr)), float(np.max(emb_arr))
            print(f"[DEBUG arcface] embeddings shape: {emb_arr.shape}", flush=True)
            print(f"[DEBUG arcface] embeddings norm: {emb_norm:.6f}, min: {emb_min:.6f}, max: {emb_max:.6f}", flush=True)
            print(f"[DEBUG arcface] embeddings first 10 values: {emb_arr.flat[:10].tolist()}", flush=True)
            print(f"[DEBUG arcface] embeddings last 10 values: {emb_arr.flat[-10:].tolist()}", flush=True)
            if len(bboxes_out) == 0:
                raise ValueError("No face detected in the image")
            bbox = bboxes_out[0, 0:4]
            det_score = float(bboxes_out[0, 4])
            kps = keypoints_out[0]
            embedding = np.asarray(embeddings_out[0], dtype=np.float32)
            if np.linalg.norm(embedding) < 1e-8:
                raise ValueError("arcface returned zero embedding")
            face = Face(bbox=bbox, kps=kps, det_score=det_score)
            face['embedding'] = embedding
            logger.info(f"[get_processed_face] Computed embedding via arcface, norm={np.linalg.norm(embedding):.4f}")
            return face
        except Exception as e:
            logger.error(f"get_processed_face fallback (arcface) failed: {e}")
            raise

    except Exception as e:
        logger.error(f"Error in get_processed_face: {str(e)}")
        raise

def get_images_from_group(uid: str, num_images: int = 5) -> Dict:
    try:
        base_path = os.path.join(BASE_DIR, uid, "cropped_faces")
        if not os.path.exists(base_path):
            raise FileNotFoundError(f"Directory not found: {base_path}")

        groups = os.listdir(base_path)
        group_images = {}

        for group in groups:
            group_path = os.path.join(base_path, group)
            if os.path.isdir(group_path):
                images = sorted(os.listdir(group_path))[:num_images]
                images = [f"{uid}/cropped_faces/{group}/{img}" for img in images]
                group_images[group] = images

        return group_images

    except Exception as e:
        logger.error(f"Error in get_images_from_group: {str(e)}")
        raise

def write_progress(uid, progress):
    """Write progress percentage to a progress.json file for the given uid."""
    try:
        progress_path = os.path.join(UPLOAD_FOLDER, uid, 'progress.json')
        with open(progress_path, 'w') as f:
            json.dump({"progress": progress}, f)
    except Exception as e:
        print(f"[WARNING] Could not write progress for {uid}: {e}")