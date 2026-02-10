"""
Image processing utilities
Handles image validation, conversion, and preprocessing
"""
import base64
import io
from typing import Optional, Tuple
from PIL import Image
import numpy as np
from fastapi import UploadFile, HTTPException

from app.utils.logger import logger


async def validate_image_file(file: UploadFile, max_size: int = 10 * 1024 * 1024) -> None:
    """
    Validate uploaded image file
    
    Args:
        file: Uploaded file
        max_size: Maximum file size in bytes
    
    Raises:
        HTTPException: If validation fails
    """
    # Check file extension
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")
    
    file_ext = file.filename.lower().split('.')[-1]
    if f".{file_ext}" not in {".jpg", ".jpeg", ".png"}:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file format. Allowed formats: JPG, JPEG, PNG"
        )
    
    # Check file size
    file.file.seek(0, 2)  # Seek to end
    file_size = file.file.tell()
    file.file.seek(0)  # Reset to beginning
    
    if file_size > max_size:
        raise HTTPException(
            status_code=400,
            detail=f"File size exceeds maximum allowed size of {max_size / (1024*1024):.1f}MB"
        )
    
    logger.debug(f"Validated image file: {file.filename} ({file_size} bytes)")


async def read_image_file(file: UploadFile) -> Image.Image:
    """
    Read uploaded file and convert to PIL Image
    
    Args:
        file: Uploaded file
    
    Returns:
        PIL Image object
    
    Raises:
        HTTPException: If image cannot be read
    """
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        logger.debug(f"Read image: {image.size}, mode: {image.mode}")
        return image
    
    except Exception as e:
        logger.error(f"Failed to read image: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Invalid image file: {str(e)}")
    
    finally:
        await file.seek(0)


def base64_to_image(base64_string: str) -> Image.Image:
    """
    Convert base64 string to PIL Image
    
    Args:
        base64_string: Base64 encoded image string
    
    Returns:
        PIL Image object
    
    Raises:
        HTTPException: If conversion fails
    """
    try:
        # Remove data URL prefix if present
        if ',' in base64_string:
            base64_string = base64_string.split(',')[1]
        
        image_data = base64.b64decode(base64_string)
        image = Image.open(io.BytesIO(image_data))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        logger.debug(f"Converted base64 to image: {image.size}")
        return image
    
    except Exception as e:
        logger.error(f"Failed to decode base64 image: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {str(e)}")


def image_to_base64(image: Image.Image, format: str = "JPEG") -> str:
    """
    Convert PIL Image to base64 string
    
    Args:
        image: PIL Image object
        format: Output format (JPEG, PNG)
    
    Returns:
        Base64 encoded string
    """
    buffered = io.BytesIO()
    image.save(buffered, format=format)
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return img_str


def resize_image(image: Image.Image, max_size: Tuple[int, int] = (1024, 1024)) -> Image.Image:
    """
    Resize image while maintaining aspect ratio
    
    Args:
        image: PIL Image object
        max_size: Maximum width and height
    
    Returns:
        Resized PIL Image
    """
    image.thumbnail(max_size, Image.Resampling.LANCZOS)
    logger.debug(f"Resized image to: {image.size}")
    return image


def numpy_to_pil(array: np.ndarray) -> Image.Image:
    """
    Convert numpy array to PIL Image
    
    Args:
        array: Numpy array (H, W, C)
    
    Returns:
        PIL Image object
    """
    # Ensure uint8 format
    if array.dtype != np.uint8:
        array = (array * 255).astype(np.uint8)
    
    return Image.fromarray(array)


def pil_to_numpy(image: Image.Image) -> np.ndarray:
    """
    Convert PIL Image to numpy array
    
    Args:
        image: PIL Image object
    
    Returns:
        Numpy array (H, W, C)
    """
    return np.array(image)
