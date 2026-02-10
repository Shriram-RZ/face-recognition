"""
Pydantic models for request/response schemas
"""
from pydantic import BaseModel, Field, validator
from typing import List, Optional
from datetime import datetime


class BoundingBox(BaseModel):
    """Bounding box coordinates"""
    x1: int = Field(..., description="Top-left x coordinate")
    y1: int = Field(..., description="Top-left y coordinate")
    x2: int = Field(..., description="Bottom-right x coordinate")
    y2: int = Field(..., description="Bottom-right y coordinate")


class FaceRecognitionResult(BaseModel):
    """Single face recognition result"""
    name: str = Field(..., description="Identified person name or 'Unknown'")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score (0-1)")
    bounding_box: BoundingBox = Field(..., description="Face bounding box coordinates")


class RecognizeResponse(BaseModel):
    """Response for face recognition"""
    success: bool = Field(..., description="Whether the operation was successful")
    timestamp: str = Field(..., description="ISO format timestamp")
    faces_detected: int = Field(..., ge=0, description="Number of faces detected")
    results: List[FaceRecognitionResult] = Field(..., description="Recognition results for each face")
    message: Optional[str] = Field(None, description="Additional message")


class RegisterRequest(BaseModel):
    """Request for face registration (for base64 images)"""
    name: str = Field(..., min_length=1, max_length=100, description="Person name")
    base64_images: Optional[List[str]] = Field(None, description="List of base64 encoded images")
    
    @validator('name')
    def validate_name(cls, v):
        """Validate person name"""
        # Remove extra whitespace
        v = ' '.join(v.split())
        
        # Check for valid characters
        if not v.replace(' ', '').replace('-', '').replace('_', '').isalnum():
            raise ValueError("Name can only contain letters, numbers, spaces, hyphens, and underscores")
        
        return v


class RegisterResponse(BaseModel):
    """Response for face registration"""
    success: bool = Field(..., description="Whether the operation was successful")
    person_name: str = Field(..., description="Registered person name")
    faces_registered: int = Field(..., ge=0, description="Number of faces successfully registered")
    message: str = Field(..., description="Status message")


class PersonInfo(BaseModel):
    """Information about a registered person"""
    name: str = Field(..., description="Person name")
    image_count: int = Field(..., ge=0, description="Number of registered images")
    registered_at: str = Field(..., description="Registration timestamp")
    updated_at: str = Field(..., description="Last update timestamp")


class PersonsResponse(BaseModel):
    """Response for listing all persons"""
    success: bool = Field(..., description="Whether the operation was successful")
    total_persons: int = Field(..., ge=0, description="Total number of registered persons")
    persons: List[PersonInfo] = Field(..., description="List of registered persons")


class DeleteResponse(BaseModel):
    """Response for person deletion"""
    success: bool = Field(..., description="Whether the operation was successful")
    person_name: str = Field(..., description="Deleted person name")
    message: str = Field(..., description="Status message")


class HealthResponse(BaseModel):
    """Response for health check"""
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    models_loaded: bool = Field(..., description="Whether models are loaded")
    total_persons: int = Field(..., ge=0, description="Total registered persons")
    timestamp: str = Field(..., description="Current timestamp")


class ErrorResponse(BaseModel):
    """Error response"""
    success: bool = Field(default=False, description="Always false for errors")
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
