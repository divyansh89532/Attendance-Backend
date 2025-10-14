from fastapi import FastAPI, UploadFile, Form, HTTPException, Depends, status
import uvicorn
import cv2
import os
from face_detection import FaceDetector
from face_recognition import FaceRecognition
import numpy as np
from pymongo import MongoClient
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import base64
from azure.storage.blob import BlobServiceClient, ContentSettings
from dotenv import load_dotenv
from email_utils import send_attendance_email
import logging
from pathlib import Path
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, EmailStr, validator
from typing import Optional, List, Tuple, Any, Dict
from bson import ObjectId
import tempfile
import jwt
from passlib.context import CryptContext
from datetime import datetime, timedelta

app = FastAPI()
load_dotenv()

# Azure Blob Storage configuration
AZURE_STORAGE_CONNECTION_STRING = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
CONTAINER_NAME = os.getenv("CONTAINER_NAME")

# Configure a logger for this module
logger = logging.getLogger("detect_and_recognize")
logger.setLevel(logging.DEBUG)
handler = logging.StreamHandler()
formatter = logging.Formatter(
    "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
handler.setFormatter(formatter)
logger.addHandler(handler)

# Initialize Azure Blob Storage client
blob_service_client = BlobServiceClient.from_connection_string(AZURE_STORAGE_CONNECTION_STRING)
container_client = blob_service_client.get_container_client(CONTAINER_NAME)

# Allow CORS for React to communicate with FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize face detector and recognition
face_detector = FaceDetector()
face_recognition = FaceRecognition()

# Create Results directory if it doesn't exist
os.makedirs("Results", exist_ok=True)

# MongoDB configuration with PyMongo
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
client = MongoClient(MONGO_URI)
db = client.AttendanceSystem
users_collection = db.users

# Password hashing
pwd_context = CryptContext(schemes=["argon2"], deprecated="auto")

# JWT configuration
SECRET_KEY = os.getenv("SECRET_KEY", "your-secret-key-here")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 120

security = HTTPBearer()

# Pydantic models
class UserBase(BaseModel):
    email: EmailStr

class UserCreate(UserBase):
    password: str
    confirmPassword: str

    @validator('password')
    def password_length(cls, v):
        if len(v) < 6:
            raise ValueError('Password must be at least 6 characters long')
        if len(v) > 128:
            raise ValueError('Password must be less than 128 characters long')
        return v

    @validator('confirmPassword')
    def passwords_match(cls, v, values):
        if 'password' in values and v != values['password']:
            raise ValueError('Passwords do not match')
        return v

class UserLogin(BaseModel):
    email: EmailStr
    password: str

class UserResponse(UserBase):
    id: str

class Token(BaseModel):
    access_token: str
    token_type: str
    user: UserResponse

# Utility functions
def verify_password(plain_password, hashed_password):
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password):
    return pwd_context.hash(password)

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
        email: str = payload.get("sub")
        if email is None:
            raise credentials_exception
    except jwt.PyJWTError:
        raise credentials_exception
    
    user = users_collection.find_one({"email": email})
    if user is None:
        raise credentials_exception
    return UserResponse(email=user["email"], id=str(user["_id"]))

# UPDATED: Robust validation functions
def validate_and_filter_detections(detections: List, embeddings: List) -> Tuple[List, List]:
    """
    Validate and filter out invalid face detections and embeddings.
    """
    valid_detections = []
    valid_embeddings = []
    
    if not detections or not embeddings:
        return valid_detections, valid_embeddings
    
    for i, (detection, embedding) in enumerate(zip(detections, embeddings)):
        try:
            # Validate detection
            if (detection is None or len(detection) < 4 or 
                any(coord is None for coord in detection[:4])):
                logger.warning(f"Invalid detection at index {i}: {detection}")
                continue
            
            # Validate embedding
            if (embedding is None or not hasattr(embedding, '__len__') or 
                len(embedding) == 0 or not np.isfinite(embedding).all()):
                logger.warning(f"Invalid embedding at index {i}")
                continue
            
            # Check for reasonable bounding box dimensions
            x1, y1, x2, y2 = detection[:4]
            width = x2 - x1
            height = y2 - y1
            if width <= 5 or height <= 5:  # Too small to be a valid face
                logger.warning(f"Detection too small at index {i}: {width}x{height}")
                continue
                
            valid_detections.append(detection)
            valid_embeddings.append(embedding)
            
        except Exception as e:
            logger.error(f"Error validating detection {i}: {e}")
            continue
    
    return valid_detections, valid_embeddings

def validate_recognition_results(results: List) -> List:
    """
    Validate and normalize recognition results.
    """
    validated_results = []
    for i, result in enumerate(results):
        try:
            if not result or len(result) < 3:
                logger.warning(f"Result {i} has insufficient data: {result}")
                continue
                
            # Ensure result has proper structure
            bbox = result[0]
            label = result[1] if len(result) > 1 else "Unknown"
            confidence = result[2] if len(result) > 2 else 0.0
            person_id = result[3] if len(result) > 3 else None
            
            # Validate bounding box
            if bbox is None or len(bbox) < 4:
                logger.warning(f"Result {i} has invalid bbox: {bbox}")
                continue
                
            # Normalize confidence to float
            try:
                confidence_float = float(confidence)
            except (ValueError, TypeError):
                confidence_float = 0.0
                
            validated_results.append([bbox, label, confidence_float, person_id])
            
        except Exception as e:
            logger.error(f"Error validating result {i}: {e}")
            continue
    
    return validated_results

# UPDATED: Robust bounding box drawing
def draw_bounding_boxes(frame: np.ndarray, results: List):
    """
    Draw bounding boxes with labels on the frame with robust error handling.
    """
    for i, result in enumerate(results):
        try:
            # Validate result structure
            if not result or len(result) < 4:
                logger.warning(f"Result {i} has invalid structure: {result}")
                continue
                
            # Extract and validate bounding box
            bbox = result[0]
            if bbox is None or len(bbox) < 4:
                logger.warning(f"Result {i} has invalid bbox: {bbox}")
                continue
                
            # Extract label and confidence with defaults
            label = result[1] if result[1] is not None else "Unknown"
            confidence = result[2] if result[2] is not None else 0.0
            
            # Convert coordinates to integers
            x1, y1, x2, y2 = map(int, bbox[:4])
            
            # Validate coordinate logic
            if x1 >= x2 or y1 >= y2:
                logger.warning(f"Result {i} has invalid coordinates: ({x1}, {y1}, {x2}, {y2})")
                continue
                
            # Ensure coordinates are within frame bounds
            frame_height, frame_width = frame.shape[:2]
            x1 = max(0, min(x1, frame_width - 1))
            y1 = max(0, min(y1, frame_height - 1))
            x2 = max(0, min(x2, frame_width - 1))
            y2 = max(0, min(y2, frame_height - 1))
            
            # Set color based on label
            color = (0, 255, 0) if label != "Unknown" else (0, 255, 255)
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Prepare label text
            try:
                confidence_float = float(confidence)
                label_text = f"{label} ({confidence_float:.2f})"
            except (ValueError, TypeError):
                label_text = f"{label} (N/A)"
            
            # Calculate text position (ensure it's within frame)
            text_y = max(15, y1 - 10)
            cv2.putText(frame, label_text, (x1, text_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
        except Exception as e:
            logger.error(f"Error drawing bounding box for result {i}: {e}")
            continue

def save_attendance_to_db(section: str, attendance_data: List, date: Optional[str] = None):
    """
    Save attendance records to a dedicated collection in MongoDB.
    """
    if date is None:
        date = datetime.now().date().isoformat()
   
    collection_name = f"Attendance_{section}"
    collection = face_recognition.db[collection_name]
   
    # Create attendance record
    attendance_record = {
        "date": date,
        "section": section,
        "records": attendance_data,
        "created_at": datetime.now()
    }
   
    # Insert or update attendance record
    result = collection.update_one(
        {"date": date, "section": section},
        {"$set": attendance_record},
        upsert=True
    )
   
    return result

# UPDATED: Main detection endpoint with robust error handling
@app.post("/detect_and_recognize/")
async def detect_and_recognize(file: UploadFile, section: str = Form()):
    """
    Endpoint to detect and recognize faces in a classroom image.
    """
    results_dir = Path("Results")
    try:
        results_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        logger.error("Failed to create Results directory", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Internal Server Error: unable to prepare Results directory."
        )

    try:
        # Read raw bytes from uploaded file
        contents = await file.read()
        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty. Please send a valid image."
            )

        # Decode into OpenCV image
        np_arr = np.frombuffer(contents, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(
                status_code=400,
                detail="Failed to decode image. Ensure the file is a valid JPEG/PNG."
            )

        # Run face detection
        try:
            detections, embeddings = face_detector.detect_faces(frame)
        except Exception as det_err:
            logger.error("Error during face detection", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail="Internal Server Error: face detection failed."
            )

        # NEW: Validate and filter detections
        valid_detections, valid_embeddings = validate_and_filter_detections(detections, embeddings)

        if not valid_detections:
            return {
                "message": "No valid faces detected in the image.",
                "result_path": "",
                "image_base64": "",
                "identified_names": []
            }

        # Run face recognition only on valid detections
        try:
            results = face_recognition.recognize_faces(valid_detections, valid_embeddings, section)
        except Exception as recog_err:
            logger.error("Error during face recognition", exc_info=True)
            # Instead of failing completely, mark all as unknown
            results = []
            for detection in valid_detections:
                results.append([detection, "Unknown", 0.0, None])

        # NEW: Validate recognition results
        validated_results = validate_recognition_results(results)

        # Draw bounding boxes with validated results
        try:
            draw_bounding_boxes(frame, validated_results)
        except Exception as draw_err:
            logger.error("Error drawing bounding boxes", exc_info=True)
            # Don't fail the request, just continue without boxes

        # Save the processed image locally
        local_result_path = results_dir / f"processed_{file.filename}"
        try:
            write_success = cv2.imwrite(str(local_result_path), frame)
            if not write_success:
                raise RuntimeError("cv2.imwrite returned False.")
        except Exception as write_err:
            logger.error(f"Failed to write image to {local_result_path}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail="Internal Server Error: failed to save processed image."
            )

        # Encode processed image to base64
        try:
            _, buffer = cv2.imencode(".jpg", frame)
            base64_image = base64.b64encode(buffer.tobytes()).decode("utf-8")
        except Exception as enc_err:
            logger.error("Error encoding image to base64", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail="Internal Server Error: failed to encode image."
            )

        # Upload to Azure Blob Storage
        blob_name = f"{section}/recognized_images/processed_{file.filename}"
        try:
            container_client.upload_blob(
                name=blob_name,
                data=buffer.tobytes(),
                content_settings=ContentSettings(content_type="image/jpeg"),
                overwrite=True
            )
        except Exception as azure_err:
            logger.error("Azure Blob upload failed", exc_info=True)
            # Don't fail the request if Azure upload fails
            logger.warning("Azure upload failed but continuing with response")

        # Extract identified names from validated results
        identified_persons = []
        for res in validated_results:
            try:
                person_data = {
                    "name": res[1] if res[1] else "Unknown",
                    "confidence": float(res[2]) if res[2] is not None else 0.0,
                    "id": res[3] if len(res) > 3 and res[3] is not None else "unknown"
                }
                identified_persons.append(person_data)
            except (ValueError, TypeError, IndexError) as e:
                logger.warning(f"Error extracting person data: {e}")
                continue

        # Delete the local file
        try:
            os.remove(local_result_path)
        except FileNotFoundError:
            logger.warning(f"Tried to remove {local_result_path}, but file was not found.")
        except Exception as rm_err:
            logger.error(f"Failed to delete local file {local_result_path}", exc_info=True)

        # Return successful JSON payload
        return {
            "message": "Detection and recognition complete.",
            "result_path": str(local_result_path),
            "image_base64": base64_image,
            "identified_names": identified_persons,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Unhandled exception in detect_and_recognize", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Internal Server Error: an unexpected error occurred."
        )

# UPDATED: Video processing with robust error handling
@app.post("/detect_and_recognize_video/")
async def detect_and_recognize_video(file: UploadFile, section: str = Form()):
    """
    Process uploaded video with robust error handling for multiple faces.
    """
    results_dir = Path("Results")
    try:
        results_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        logger.exception("Failed to create Results directory")
        raise HTTPException(status_code=500, detail="Internal Server Error: unable to prepare Results directory.")

    # Save uploaded file to temporary file safely
    try:
        suffix = Path(file.filename).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = Path(tmp.name)
            contents = await file.read()
            if not contents:
                raise HTTPException(status_code=400, detail="Uploaded video is empty.")
            tmp.write(contents)
    except HTTPException:
        raise
    except Exception:
        logger.exception("Failed to save uploaded video to temp file")
        raise HTTPException(status_code=400, detail="Failed to read uploaded video.")

    def process_video(tmp_filepath: str, out_filepath: str, process_every_sec: int = 1):
        """
        CPU-bound video processing with robust error handling.
        """
        identified_persons = []
        first_processed_thumb = None

        cap = cv2.VideoCapture(tmp_filepath)
        if not cap.isOpened():
            raise RuntimeError("cv2.VideoCapture failed to open the uploaded video.")

        # Get properties (with fallbacks)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # Determine how many frames to skip = fps * seconds
        frame_step = max(1, int(round(fps * process_every_sec)))

        # Prepare writer with same fps and resolution
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_filepath, fourcc, fps, (width, height))
        if not writer.isOpened():
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            writer = cv2.VideoWriter(out_filepath, fourcc, fps, (width, height))
            if not writer.isOpened():
                cap.release()
                raise RuntimeError("Failed to open VideoWriter with mp4v/XVID codecs.")

        last_annotated_frame = None
        frame_idx = 0
        processed_frame_count = 0
        faces_detected = False

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx += 1

                if (frame_idx - 1) % frame_step == 0:
                    processed_frame_count += 1
                    
                    # Run face detection with error handling
                    try:
                        detections, embeddings = face_detector.detect_faces(frame)
                        # FILTER INVALID DETECTIONS
                        valid_detections, valid_embeddings = validate_and_filter_detections(detections, embeddings)
                    except Exception as det_err:
                        logger.warning(f"Detection error on frame {frame_idx}: {det_err}")
                        valid_detections, valid_embeddings = [], []

                    results = []
                    if valid_detections:
                        faces_detected = True
                        try:
                            results = face_recognition.recognize_faces(valid_detections, valid_embeddings, section)
                        except Exception as recog_err:
                            logger.warning(f"Recognition error on frame {frame_idx}: {recog_err}")
                            # Mark all valid detections as unknown instead of failing
                            for detection in valid_detections:
                                results.append([detection, "Unknown", 0.0, None])

                        # VALIDATE RESULTS before processing
                        validated_results = validate_recognition_results(results)
                        
                        # Collect identified persons with error handling
                        for r in validated_results:
                            try:
                                if len(r) > 3 and r[1] and r[3]:
                                    person_data = {
                                        "name": r[1],
                                        "id": r[3],
                                        "confidence": float(r[2]) if len(r) > 2 else 0.0
                                    }
                                    existing_person = next((p for p in identified_persons if p["id"] == person_data["id"]), None)
                                    if not existing_person:
                                        identified_persons.append(person_data)
                            except Exception as e:
                                logger.warning(f"Error collecting person data: {e}")
                                continue

                        # Draw bounding boxes with error handling
                        try:
                            draw_bounding_boxes(frame, validated_results)
                        except Exception as draw_err:
                            logger.warning(f"Error drawing boxes on frame {frame_idx}: {draw_err}")

                    last_annotated_frame = frame.copy()

                    if first_processed_thumb is None:
                        try:
                            _, buf = cv2.imencode(".jpg", frame)
                            first_processed_thumb = base64.b64encode(buf.tobytes()).decode("utf-8")
                        except Exception:
                            first_processed_thumb = None

                    writer.write(frame)

                else:
                    if last_annotated_frame is not None:
                        writer.write(last_annotated_frame)
                    else:
                        writer.write(frame)
                        
        except Exception as e:
            logger.error(f"Video processing error: {e}")
            raise
        finally:
            cap.release()
            writer.release()

        # If no faces were detected in the entire video, return a special flag
        if not faces_detected:
            return {
                "no_faces_detected": True,
                "identified_persons": [],
                "thumbnail_base64": first_processed_thumb,
                "input_fps": fps,
                "total_frames": total_frames,
                "processed_frame_count": processed_frame_count,
            }

        return {
            "no_faces_detected": False,
            "identified_persons": identified_persons,
            "thumbnail_base64": first_processed_thumb,
            "input_fps": fps,
            "total_frames": total_frames,
            "processed_frame_count": processed_frame_count,
        }

    # Build output path & name
    processed_filename = f"processed_video_{Path(tmp_path).stem}.mp4"
    local_result_path = results_dir / processed_filename

    # Run CPU-bound processing in threadpool
    try:
        result_meta = await run_in_threadpool(process_video, str(tmp_path), str(local_result_path), 1)
    except RuntimeError as re:
        logger.exception("Video processing failed")
        try:
            os.remove(tmp_path)
        except Exception:
            pass
        raise HTTPException(status_code=400, detail="Failed to process uploaded video.")
    except Exception:
        logger.exception("Unhandled error while processing video")
        try:
            os.remove(tmp_path)
        except Exception:
            pass
        raise HTTPException(status_code=500, detail="Internal Server Error during video processing.")

    # Check if no faces were detected in the video
    if result_meta.get("no_faces_detected", False):
        # Clean up the output file since no faces were detected
        try:
            os.remove(local_result_path)
        except Exception:
            logger.warning("Could not remove output file %s", local_result_path)
       
        # Cleanup: remove temporary uploaded file
        try:
            os.remove(tmp_path)
        except Exception:
            logger.warning("Could not remove temp uploaded file %s", tmp_path)
           
        return {
            "message": "No faces detected in the video.",
            "result_path": "",
            "video_blob_url": None,
            "thumbnail_base64": None,
            "identified_persons": [],
            "input_fps": result_meta.get("input_fps"),
            "total_frames": result_meta.get("total_frames"),
            "processed_frame_count": result_meta.get("processed_frame_count"),
        }

    # Try upload to Azure Blob (best-effort)
    blob_url = None
    blob_name = f"{section}/recognized_videos/{processed_filename}"
    try:
        with open(local_result_path, "rb") as f:
            container_client.upload_blob(
                name=blob_name,
                data=f,
                content_settings=ContentSettings(content_type="video/mp4"),
                overwrite=True,  # Fixed typo: overwert -> overwrite
            )
        blob_url = container_client.get_blob_client(blob_name).url
    except Exception:
        logger.exception("Azure blob upload failed for processed video (non-fatal)")

    # Cleanup: remove temporary uploaded file
    try:
        os.remove(tmp_path)
    except Exception:
        logger.warning("Could not remove temp uploaded file %s", tmp_path)

    return {
        "message": "Video processed successfully.",
        "result_path": str(local_result_path),
        "video_blob_url": blob_url,
        "thumbnail_base64": result_meta.get("thumbnail_base64"),
        "identified_persons": result_meta.get("identified_persons", []),
        "input_fps": result_meta.get("input_fps"),
        "total_frames": result_meta.get("total_frames"),
        "processed_frame_count": result_meta.get("processed_frame_count"),
    }

# Existing routes remain the same but with minor error handling improvements
@app.post("/register_person/")
async def register_person(file: UploadFile, label: str = Form(...), Contact: int = Form(...), section: str = Form(), email: str = Form(), rollNumber: str = Form()):
    try:
        contents = await file.read()
        np_arr = np.frombuffer(contents, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            raise HTTPException(status_code=400, detail="Failed to process the image. Ensure the file is a valid image.")

        # Register the person
        message = face_recognition.register_person(frame, face_detector, label, Contact, section, email, rollNumber)

        if message == "No face detected. Please try again.":
            return {"error": "No face detected. Please try again."}
        else:
            return {"message": f"'{label}' has been successfully registered."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

@app.get("/get_registered_users/{section}")
async def get_registered_users(section: str):
    try:
        collection_name = f"Embeddings_{section}"
        collection = face_recognition.db[collection_name]
        users = collection.find({}, {"_id": 1, "label": 1, "email": 1, "rollNumber": 1, "Contact": 1})
       
        registered_users = []
        for user in users:
            registered_users.append({
                "id": str(user["_id"]),
                "name": user["label"],
                "email": user.get("email", ""),
                "rollNumber": user.get("rollNumber", ""),
                "contact": user.get("Contact", "")
            })
       
        return {"registered_users": registered_users}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

@app.post("/submit_attendance/")
async def submit_attendance(data: dict):
    try:
        section = data.get("section")
        attendance = data.get("attendance", [])
       
        if not section or not attendance:
            raise HTTPException(status_code=400, detail="Section or attendance data is missing.")
       
        collection_name = f"Embeddings_{section}"
        collection = face_recognition.db[collection_name]
       
        attendance_results = []
       
        for entry in attendance:
            person_id = entry.get("id")
            present = entry.get("present")
           
            if not person_id:
                continue
               
            try:
                person = collection.find_one({"_id": ObjectId(person_id)})
            except:
                person = None
               
            if person:
                # send attendance notification
                email_address = person.get("email")
                name = person.get("label")

                # if email_address:
                #     # Create a message based on attendance status
                #     if present:
                #         subject = "Attendance Notification: Present"
                #         message = f"Dear {name}, your attendance for section {section} has been marked as Present."
                #     else:
                #         subject = "Attendance Notification: Absent"
                #         message = f"Dear {name}, your attendance for section {section} has been marked as Absent."
 
                #     # Send email
                #     send_attendance_email(to_email=email_address, subject=subject, plain_text_body=message)
               
                attendance_results.append({
                    "id": person_id,
                    "name": name,
                    "present": present,
                    "email_sent": bool(email_address)
                })
            else:
                attendance_results.append({
                    "id": person_id,
                    "name": "Unknown",
                    "present": present,
                    "email_sent": False,
                    "error": "Person not found in section"
                })

        save_attendance_to_db(section, attendance_results)
       
        return {
            "message": "Attendance submitted successfully!",
            "results": attendance_results
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

@app.get("/get_sections/")
async def get_sections():
    try:
        collection_names = face_recognition.db.list_collection_names()
        sections = [name.replace("Embeddings_", "") for name in collection_names if name.startswith("Embeddings_")]
        return {"sections": sections}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

# Attendance management routes
from typing import Optional
from fastapi import Query

@app.get("/attendance/sessions")
async def get_attendance_sessions(
    section: Optional[str] = None,
    limit: int = 50,
    skip: int = 0,
    date_from: Optional[str] = Query(None, description="Filter sessions from this date (inclusive), format YYYY-MM-DD"),
    date_to: Optional[str] = Query(None, description="Filter sessions up to this date (inclusive), format YYYY-MM-DD")
):
    try:
        def serialize_doc(doc, section_name):
            return {
                "_id": str(doc.get("_id")),
                "section": section_name,
                "date": doc.get("date"),
                "created_at": (
                    doc.get("created_at").isoformat()
                    if doc.get("created_at") is not None else None
                ),
                "records": doc.get("records", []),
            }

        date_filter = {}
        if date_from:
            date_filter["$gte"] = date_from
        if date_to:
            date_filter["$lte"] = date_to

        sessions = []

        if section:
            coll_name = f"Attendance_{section}"
            if coll_name not in face_recognition.db.list_collection_names():
                return {"sections": []}
            coll = face_recognition.db[coll_name]

            query = {}
            if date_filter:
                query["date"] = date_filter

            cursor = (
                coll.find(query)
                .sort("date", -1)
                .skip(max(0, skip))
                .limit(max(1, limit))
            )
            for doc in cursor:
                sessions.append(serialize_doc(doc, section))
        else:
            all_docs = []
            for name in face_recognition.db.list_collection_names():
                if not name.startswith("Attendance_"):
                    continue
                coll = face_recognition.db[name]
                query = {}
                if date_filter:
                    query["date"] = date_filter
                for doc in coll.find(query):
                    section_name = name.replace("Attendance_", "")
                    all_docs.append(serialize_doc(doc, section_name))
            all_docs.sort(key=lambda d: d.get("date") or "", reverse=True)
            sessions = all_docs[skip : skip + limit]

        return {"sessions": sessions}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

@app.get("/attendance/stats")
async def get_attendance_stats(
    section: str,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None
):
    try:
        collection_name = f"Attendance_{section}"
        collection = face_recognition.db[collection_name]

        query = {}
        if date_from or date_to:
            query["date"] = {}
            if date_from:
                query["date"]["$gte"] = date_from
            if date_to:
                query["date"]["$lte"] = date_to

        sessions = collection.find(query, {"_id": 0, "date": 1, "records": 1}).sort("date", 1)

        timeseries = []
        for s in sessions:
            records = s.get("records", [])
            total = len(records)
            present_count = sum(1 for r in records if r.get("present"))
            timeseries.append({
                "date": s["date"],
                "total": total,
                "presentCount": present_count,
            })

        return {"timeseries": timeseries}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

# Auth routes
@app.post("/register", response_model=Token)
def register(user_data: UserCreate):
    existing_user = users_collection.find_one({"email": user_data.email})
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered"
        )
    
    hashed_password = get_password_hash(user_data.password)
    user_dict = {
        "email": user_data.email,
        "password": hashed_password,
        "created_at": datetime.utcnow()
    }
    
    result = users_collection.insert_one(user_dict)
    
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user_data.email}, expires_delta=access_token_expires
    )
    
    user_response = UserResponse(email=user_data.email, id=str(result.inserted_id))
    
    return Token(
        access_token=access_token,
        token_type="bearer",
        user=user_response
    )

@app.post("/login", response_model=Token)
def login(user_data: UserLogin):
    user = users_collection.find_one({"email": user_data.email})
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password"
        )
    
    if not verify_password(user_data.password, user["password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password"
        )
    
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user_data.email}, expires_delta=access_token_expires
    )
    
    user_response = UserResponse(email=user["email"], id=str(user["_id"]))
    
    return Token(
        access_token=access_token,
        token_type="bearer",
        user=user_response
    )

@app.get("/protected")
def protected_route(current_user: UserResponse = Depends(get_current_user)):
    return {
        "message": f"Hello {current_user.email}! This is a protected route.",
        "user": current_user
    }

@app.get("/users")
def get_all_users():
    users = list(users_collection.find({}, {"password": 0}))
    for user in users:
        user["_id"] = str(user["_id"])
    return {"users": users}

@app.get("/verify-token")
def verify_token(current_user: UserResponse = Depends(get_current_user)):
    return {
        "valid": True,
        "user": current_user,
        "message": "Token is valid"
    }

@app.get("/")
def root():
    return {"message": "Backend API in Running!"}

if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000)
 