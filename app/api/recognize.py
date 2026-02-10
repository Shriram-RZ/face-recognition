"""
Face recognition API endpoints
Handles face recognition in uploaded images
"""
from fastapi import APIRouter, UploadFile, File, HTTPException, Body
from typing import Optional
from datetime import datetime
from pydantic import BaseModel

from app.models.schemas import RecognizeResponse, FaceRecognitionResult, BoundingBox, ErrorResponse
from app.core.face_detector import get_detector
from app.core.face_embedder import get_embedder
from app.core.matcher import get_matcher
from app.utils.image_utils import validate_image_file, read_image_file, base64_to_image
from app.utils.logger import logger
from app.config import settings


router = APIRouter(prefix="/recognize", tags=["Recognition"])


class RecognizeBase64Request(BaseModel):
    """Request model for base64 image recognition"""
    base64_image: str


@router.post(
    "",
    response_model=RecognizeResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="Recognize faces in an image",
    description="Detect and identify all faces in an uploaded image. "
                "Returns bounding boxes, names, and confidence scores for each detected face."
)
async def recognize_faces(
    image: Optional[UploadFile] = File(None, description="Image file (JPEG/PNG)"),
) -> RecognizeResponse:
    """
    Recognize faces in an uploaded image
    
    Args:
        image: Uploaded image file
    
    Returns:
        Recognition response with detected faces and identifications
    """
    try:
        if not image:
            raise HTTPException(status_code=400, detail="Image file is required")
        
        logger.info(f"Processing recognition request for image: {image.filename}")
        
        # Validate and read image
        await validate_image_file(image, settings.max_file_size)
        pil_image = await read_image_file(image)
        
        # Get components
        detector = get_detector()
        embedder = get_embedder()
        matcher = get_matcher()
        
        # Detect faces
        face_crops, face_info = detector.detect_faces(pil_image)
        
        if not face_crops:
            logger.info("No faces detected in image")
            return RecognizeResponse(
                success=True,
                timestamp=datetime.now().isoformat(),
                faces_detected=0,
                results=[],
                message="No faces detected in the image"
            )
        
        # Generate embeddings for all detected faces
        embeddings = embedder.generate_embeddings(face_crops)
        
        # Identify each face
        identifications = matcher.identify_faces(embeddings)
        
        # Build results
        results = []
        for (name, confidence), info in zip(identifications, face_info):
            result = FaceRecognitionResult(
                name=name,
                confidence=round(confidence, 3),
                bounding_box=BoundingBox(**info['bounding_box'])
            )
            results.append(result)
        
        logger.info(f"Recognized {len(results)} face(s)")
        
        return RecognizeResponse(
            success=True,
            timestamp=datetime.now().isoformat(),
            faces_detected=len(results),
            results=results
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Recognition failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Recognition failed: {str(e)}")


@router.post(
    "/base64",
    response_model=RecognizeResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="Recognize faces from base64 image",
    description="Detect and identify faces in a base64 encoded image. "
                "Useful for real-time webcam/CCTV frame processing."
)
async def recognize_faces_base64(
    request: RecognizeBase64Request = Body(..., description="Base64 encoded image")
) -> RecognizeResponse:
    """
    Recognize faces in a base64 encoded image
    
    Args:
        request: Request containing base64 image
    
    Returns:
        Recognition response with detected faces and identifications
    """
    try:
        logger.info("Processing base64 recognition request")
        
        # Convert base64 to PIL Image
        pil_image = base64_to_image(request.base64_image)
        
        # Get components
        detector = get_detector()
        embedder = get_embedder()
        matcher = get_matcher()
        
        # Detect faces
        face_crops, face_info = detector.detect_faces(pil_image)
        
        if not face_crops:
            logger.info("No faces detected in base64 image")
            return RecognizeResponse(
                success=True,
                timestamp=datetime.now().isoformat(),
                faces_detected=0,
                results=[],
                message="No faces detected in the image"
            )
        
        # Generate embeddings
        embeddings = embedder.generate_embeddings(face_crops)
        
        # Identify faces
        identifications = matcher.identify_faces(embeddings)
        
        # Build results
        results = []
        for (name, confidence), info in zip(identifications, face_info):
            result = FaceRecognitionResult(
                name=name,
                confidence=round(confidence, 3),
                bounding_box=BoundingBox(**info['bounding_box'])
            )
            results.append(result)
        
        logger.info(f"Recognized {len(results)} face(s) from base64 image")
        
        return RecognizeResponse(
            success=True,
            timestamp=datetime.now().isoformat(),
            faces_detected=len(results),
            results=results
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Base64 recognition failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Recognition failed: {str(e)}")
