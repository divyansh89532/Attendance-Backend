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
from typing import Optional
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
logger.setLevel(logging.DEBUG)  # or INFO in production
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
    allow_origins=["*"],  # Replace * with your React app's domain in production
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





 
def draw_bounding_boxes(frame, results):
    """
    Draw bounding boxes with labels on the frame.
    :param frame: Input frame.
    :param results: List of results with bounding boxes, labels, and confidence.
    """
    for result in results:
        bbox = result[0][:4]  # Extract the first four values (x1, y1, x2, y2)
        label = result[1]
        confidence = result[2]
 
        x1, y1, x2, y2 = map(int, bbox)  # Ensure coordinates are integers
        color = (0, 255, 0) if label != "Unknown" else (0, 255, 255)  # Green for known, Yellow for unknown
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{label} ({confidence:.2f})", (x1, y1 - 10),cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
 
 
def save_attendance_to_db(section, attendance_data, date=None):
    """
    Save attendance records to a dedicated collection in MongoDB.
    :param section: The class section
    :param attendance_data: List of attendance records
    :param date: Date of attendance (defaults to current date)
    """
    if date is None:
        from datetime import datetime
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
 
 
 
@app.post("/detect_and_recognize/")
async def detect_and_recognize(file: UploadFile, section: str = Form()):
    """
    Endpoint to detect and recognize faces in a classroom image.
    :param file: Uploaded classroom image file.
    :param section: Section of the classroom.
    :return: JSON with message, result_path, image_base64, identified_names.
    """
    # 1) Ensure the "Results" directory exists (so cv2.imwrite + os.remove won't fail)
    results_dir = Path("Results")
    try:
        results_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        # If even directory creation fails, log and return 500
        logger.error("Failed to create Results directory", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Internal Server Error: unable to prepare Results directory."
        )
 
    try:
        # 2) Read raw bytes from uploaded file
        contents = await file.read()
        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty. Please send a valid image."
            )
 
        # 3) Decode into OpenCV image
        np_arr = np.frombuffer(contents, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(
                status_code=400,
                detail="Failed to decode image. Ensure the file is a valid JPEG/PNG."
            )
 
        # 4) Run face detection
        try:
            detections, embeddings = face_detector.detect_faces(frame)
        except Exception as det_err:
            logger.error("Error during face detection", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail="Internal Server Error: face detection failed."
            )
 
        if not detections:
            # Return response with no faces detected instead of raising exception
            return {
                "message": "No faces detected in the image.",
                "result_path": "",
                "image_base64": "",
                "identified_names": []
            }
 
        # 5) Run face recognition
        try:
            results = face_recognition.recognize_faces(detections, embeddings, section)
        except Exception as recog_err:
            logger.error("Error during face recognition", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail="Internal Server Error: face recognition failed."
            )
 
        # 6) Draw bounding boxes on the frame
        try:
            draw_bounding_boxes(frame, results)
        except Exception as draw_err:
            logger.error("Error drawing bounding boxes", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail="Internal Server Error: drawing boxes failed."
            )
 
        # 7) Save the processed image locally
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
 
        # 8) Encode processed image to base64
        try:
            _, buffer = cv2.imencode(".jpg", frame)
            base64_image = base64.b64encode(buffer.tobytes()).decode("utf-8")
        except Exception as enc_err:
            logger.error("Error encoding image to base64", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail="Internal Server Error: failed to encode image."
            )
 
        # 9) Upload to Azure Blob Storage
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
            raise HTTPException(
                status_code=500,
                detail="Internal Server Error: failed to upload to storage."
            )
 
        # 10) Extract identified names for the response
        identified_persons = []
        for res in results:
            person_data = {
                "name": res[1],
                "confidence": float(res[2]),
                "id": res[3]  # Include the unique ID
            }
            identified_persons.append(person_data)
 
        # 11) Delete the local file
        try:
            os.remove(local_result_path)
        except FileNotFoundError:
            # If file is already gone or write failed earlier, just log a warning
            logger.warning(f"Tried to remove {local_result_path}, but file was not found.")
        except Exception as rm_err:
            logger.error(f"Failed to delete local file {local_result_path}", exc_info=True)
            # We do NOT block the response—just log this error. Return success anyway.
 
        # 12) Return a successful JSON payload
        return {
            "message": "Detection and recognition complete.",
            "result_path": str(local_result_path),
            "image_base64": base64_image,
            "identified_names": identified_persons,
        }
 
    except HTTPException:
        # If we raised a 400 or 422 explicitly above, let it pass through:
        raise
    except Exception as e:
        # Catch-all: log full traceback, then return generic 500
        logger.error("Unhandled exception in detect_and_recognize", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Internal Server Error: an unexpected error occurred."
        )
 
 
@app.post("/detect_and_recognize_video/")
async def detect_and_recognize_video(file: UploadFile, section: str = Form()):
    """
    Process uploaded video: run detection+recognition once per second, draw boxes,
    write a processed video (same fps/resolution), upload to Azure (best-effort),
    and return metadata with both names and IDs.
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
            # read all bytes from UploadFile and write to temp file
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
        CPU-bound video processing: detect/recognize every `process_every_sec` seconds.
        Writes out a video at same fps/resolution. Returns metadata dict.
        """
        identified_persons = []  # Changed from set to list to store person data with IDs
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
            # try alternate codec if mp4v fails
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            writer = cv2.VideoWriter(out_filepath, fourcc, fps, (width, height))
            if not writer.isOpened():
                cap.release()
                raise RuntimeError("Failed to open VideoWriter with mp4v/XVID codecs.")
 
        last_annotated_frame = None
        frame_idx = 0
        processed_frame_count = 0
        faces_detected = False  # Track if any faces were detected
 
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx += 1
 
                # Decide whether to run detection on this frame (every `frame_step` frames)
                if (frame_idx - 1) % frame_step == 0:
                    processed_frame_count += 1
                    # Run face detection
                    try:
                        detections, embeddings = face_detector.detect_faces(frame)
                    except Exception:
                        logger.exception("Detection error on frame %d", frame_idx)
                        detections = []
                        embeddings = None
 
                    results = []
                    if detections:
                        faces_detected = True  # Mark that at least one face was detected
                        try:
                            results = face_recognition.recognize_faces(detections, embeddings, section)
                        except Exception:
                            logger.exception("Recognition error on frame %d", frame_idx)
                            results = []
 
                        # collect identified persons with their IDs
                        for r in results:
                            if len(r) > 3 and r[1] and r[3]:  # Check if name and ID exist
                                person_data = {
                                    "name": r[1],
                                    "id": r[3],
                                    "confidence": float(r[2]) if len(r) > 2 else 0.0
                                }
                                # Check if this person (by ID) is already in our list
                                existing_person = next((p for p in identified_persons if p["id"] == person_data["id"]), None)
                                if not existing_person:
                                    identified_persons.append(person_data)
 
                        # draw bounding boxes (function should operate in-place)
                        try:
                            draw_bounding_boxes(frame, results)
                        except Exception:
                            logger.exception("Error drawing boxes on frame %d", frame_idx)
 
                    # Save this processed frame as the "last annotated" (so we can reuse for subsequent frames)
                    last_annotated_frame = frame.copy()
 
                    # first processed frame thumbnail
                    if first_processed_thumb is None:
                        try:
                            _, buf = cv2.imencode(".jpg", frame)
                            first_processed_thumb = base64.b64encode(buf.tobytes()).decode("utf-8")
                        except Exception:
                            first_processed_thumb = None
 
                    # write the processed frame
                    writer.write(frame)
 
                else:
                    # For non-processed frames, write the last annotated frame if available;
                    # otherwise write the original un-annotated frame.
                    if last_annotated_frame is not None:
                        writer.write(last_annotated_frame)
                    else:
                        writer.write(frame)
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
                overwert=True,
            )
        # obtain URL (depends on your client config)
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
 
 
@app.post("/register_person/")
async def register_person(file: UploadFile, label: str = Form(...), Contact: int = Form(...), section: str = Form(), email: str = Form(), rollNumber: str = Form()):
    """
    Endpoint to register a new person using an image.
    :param file: Uploaded registration image file.
    :param label: Name of the person to register.
    :param Contact: Contact of the person to register.
    :param section: Section of the person to register.
    :return: Success or error message.
    """
    try:
        contents = await file.read()
        np_arr = np.frombuffer(contents, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
 
        if frame is None:
            raise HTTPException(status_code=400, detail="Failed to process the image. Ensure the file is a valid image.")
 
        # Register the person
        message = face_recognition.register_person(frame, face_detector, label, Contact, section, email, rollNumber)
 
        if message == "No face detected. Please try again.":
            # Return error response instead of raising exception
            return {"error": "No face detected. Please try again."}
        else:
            return {"message": f"'{label}' has been successfully registered."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")
 
@app.get("/get_registered_users/{section}")
async def get_registered_users(section: str):
    """
    Get all registered users for a given section with their IDs.
    """
    try:
        collection_name = f"Embeddings_{section}"
        collection = face_recognition.db[collection_name]
        users = collection.find({}, {"_id": 1, "label": 1, "email": 1, "rollNumber": 1, "Contact": 1})
       
        registered_users = []
        for user in users:
            registered_users.append({
                "id": str(user["_id"]),  # Convert ObjectId to string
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
    """
    Endpoint to receive and save final attendance data using person IDs.
    :param data: JSON data containing attendance information with IDs.
    """
    try:
        section = data.get("section")
        attendance = data.get("attendance", [])
       
        if not section or not attendance:
            raise HTTPException(status_code=400, detail="Section or attendance data is missing.")
       
        # Retrieve the corresponding collection for the section
        collection_name = f"Embeddings_{section}"
        collection = face_recognition.db[collection_name]
       
        attendance_results = []
       
        for entry in attendance:
            person_id = entry.get("id")
            present = entry.get("present")
           
            if not person_id:
                continue
               
            # Find the person by ID in the specific section
            try:
                from bson import ObjectId
                person = collection.find_one({"_id": ObjectId(person_id)})
            except:
                person = None
               
            if person:
                # Send attendance notification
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
 
        # You might want to save the attendance results to a separate collection
        save_attendance_to_db(section, attendance_results)
       
        return {
            "message": "Attendance submitted successfully!",
            "results": attendance_results
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")
   
 
@app.get("/get_sections/")
async def get_sections():
    """
    Fetch all distinct sections from the database.
    """
    try:
        # Query all collections starting with 'Embeddings_'
        collection_names = face_recognition.db.list_collection_names()
        sections = [name.replace("Embeddings_", "") for name in collection_names if name.startswith("Embeddings_")]
        return {"sections": sections}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")
 
 

# -----------------------
# NEW: Attendance management / analytics routes
# -----------------------

from typing import Optional
from fastapi import HTTPException
from fastapi import Query

@app.get("/attendance/sessions")
async def get_attendance_sessions(
    section: Optional[str] = None,
    limit: int = 50,
    skip: int = 0,
    date_from: Optional[str] = Query(None, description="Filter sessions from this date (inclusive), format YYYY-MM-DD"),
    date_to: Optional[str] = Query(None, description="Filter sessions up to this date (inclusive), format YYYY-MM-DD")
):
    """
    Get attendance sessions.
    - If `section` provided, read from collection Attendance_<section>.
    - Otherwise, aggregate from all collections starting with 'Attendance_'.
    Supports `limit`, `skip`, and optional date filtering.
    """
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

        # Build date filter if needed
        date_filter = {}
        if date_from:
            date_filter["$gte"] = date_from
        if date_to:
            date_filter["$lte"] = date_to

        sessions = []

        if section:
            coll_name = f"Attendance_{section}"
            if coll_name not in face_recognition.db.list_collection_names():
                return {"sessions": []}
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
            # collect from all Attendance_ collections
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
            # sort by date desc, then skip/limit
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
    """
    Get attendance statistics (time-series) for a section within date range.
    """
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












@app.post("/register", response_model=Token)
def register(user_data: UserCreate):
    # Check if user already exists
    existing_user = users_collection.find_one({"email": user_data.email})
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered"
        )
    
    # Hash password and create user
    hashed_password = get_password_hash(user_data.password)
    user_dict = {
        "email": user_data.email,
        "password": hashed_password,
        "created_at": datetime.utcnow()
    }
    
    result = users_collection.insert_one(user_dict)
    
    # Create access token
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
    # Find user
    user = users_collection.find_one({"email": user_data.email})
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password"
        )
    
    # Verify password
    if not verify_password(user_data.password, user["password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password"
        )
    
    # Create access token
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
    """
    Verify if the provided JWT token is still valid.
    Returns user information if token is valid.
    """
    return {
        "valid": True,
        "user": current_user,
        "message": "Token is valid"
    }

@app.get("/")
def root():
    return {"message": "Auth API is running"}

























if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000)
 