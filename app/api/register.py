"""
Face registration API endpoints
Handles registration of new persons with their face images
"""
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from typing import List
from datetime import datetime

from app.models.schemas import RegisterResponse, ErrorResponse
from app.core.face_detector import get_detector
from app.core.face_embedder import get_embedder
from app.utils.storage import get_storage
from app.utils.image_utils import validate_image_file, read_image_file, base64_to_image
from app.utils.logger import logger
from app.config import settings


router = APIRouter(prefix="/register", tags=["Registration"])


@router.post(
    "",
    response_model=RegisterResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="Register a new person",
    description="Register a new person by uploading multiple face images. "
                "The system will detect faces, generate embeddings, and store them for future recognition."
)
async def register_person(
    name: str = Form(..., description="Person name to register"),
    images: List[UploadFile] = File(..., description="Face images (JPEG/PNG)")
) -> RegisterResponse:
    """
    Register a new person with face images
    
    Args:
        name: Person name
        images: List of uploaded image files
    
    Returns:
        Registration response with success status and count
    """
    try:
        # Validate name
        name = name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="Name cannot be empty")
        
        # Validate number of images
        if len(images) < settings.min_images_per_registration:
            raise HTTPException(
                status_code=400,
                detail=f"At least {settings.min_images_per_registration} image(s) required"
            )
        
        if len(images) > settings.max_images_per_registration:
            raise HTTPException(
                status_code=400,
                detail=f"Maximum {settings.max_images_per_registration} images allowed"
            )
        
        logger.info(f"Registering person '{name}' with {len(images)} images")
        
        # Get components
        detector = get_detector()
        embedder = get_embedder()
        storage = get_storage()
        
        all_embeddings = []
        processed_count = 0
        
        # Process each image
        for idx, image_file in enumerate(images):
            try:
                # Validate image
                await validate_image_file(image_file, settings.max_file_size)
                
                # Read image
                image = await read_image_file(image_file)
                
                # Detect faces
                face_crops, face_info = detector.detect_faces(image)
                
                if not face_crops:
                    logger.warning(f"No face detected in image {idx + 1}")
                    continue
                
                # Use only the first detected face
                face_crop = face_crops[0]
                
                # Generate embedding
                embedding = embedder.generate_embedding(face_crop)
                all_embeddings.append(embedding)
                processed_count += 1
                
                logger.debug(f"Processed image {idx + 1}/{len(images)}")
            
            except HTTPException:
                raise
            except Exception as e:
                logger.warning(f"Failed to process image {idx + 1}: {str(e)}")
                continue
        
        # Check if we got any valid embeddings
        if not all_embeddings:
            raise HTTPException(
                status_code=400,
                detail="No valid faces detected in any of the uploaded images"
            )
        
        # Store embeddings
        total_count = storage.add_person(name, all_embeddings)
        
        logger.info(f"Successfully registered '{name}' with {len(all_embeddings)} faces")
        
        return RegisterResponse(
            success=True,
            person_name=name,
            faces_registered=len(all_embeddings),
            message=f"Successfully registered {len(all_embeddings)} face(s) for {name}. "
                    f"Total faces in database: {total_count}"
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Registration failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Registration failed: {str(e)}")
