"""
Management API endpoints
Handles listing, deletion, and health check operations
"""
from fastapi import APIRouter, HTTPException, Path
from datetime import datetime

from app.models.schemas import PersonsResponse, DeleteResponse, HealthResponse, ErrorResponse
from app.utils.storage import get_storage
from app.utils.logger import logger
from app.config import settings


router = APIRouter(tags=["Management"])


@router.get(
    "/persons",
    response_model=PersonsResponse,
    responses={500: {"model": ErrorResponse}},
    summary="List all registered persons",
    description="Get a list of all registered persons with their image counts and registration timestamps."
)
async def list_persons() -> PersonsResponse:
    """
    List all registered persons
    
    Returns:
        List of persons with metadata
    """
    try:
        storage = get_storage()
        persons = storage.get_all_persons()
        total = storage.get_total_count()
        
        logger.info(f"Retrieved {total} registered persons")
        
        return PersonsResponse(
            success=True,
            total_persons=total,
            persons=persons
        )
    
    except Exception as e:
        logger.error(f"Failed to list persons: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to list persons: {str(e)}")


@router.delete(
    "/person/{name}",
    response_model=DeleteResponse,
    responses={404: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="Delete a registered person",
    description="Delete a person and all their associated face embeddings from the database."
)
async def delete_person(
    name: str = Path(..., description="Name of person to delete")
) -> DeleteResponse:
    """
    Delete a person and their embeddings
    
    Args:
        name: Person name to delete
    
    Returns:
        Deletion confirmation
    """
    try:
        storage = get_storage()
        
        # Check if person exists
        if not storage.person_exists(name):
            raise HTTPException(status_code=404, detail=f"Person '{name}' not found")
        
        # Delete person
        success = storage.delete_person(name)
        
        if success:
            logger.info(f"Deleted person '{name}'")
            return DeleteResponse(
                success=True,
                person_name=name,
                message=f"Successfully deleted '{name}' and all associated embeddings"
            )
        else:
            raise HTTPException(status_code=500, detail="Failed to delete person")
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete person: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to delete person: {str(e)}")


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Check the health status of the API and verify that models are loaded."
)
async def health_check() -> HealthResponse:
    """
    Health check endpoint
    
    Returns:
        Service health status
    """
    try:
        # Check if models are loaded
        from app.core.face_detector import detector
        from app.core.face_embedder import embedder
        from app.core.matcher import matcher
        
        models_loaded = all([detector is not None, embedder is not None, matcher is not None])
        
        # Get total persons
        storage = get_storage()
        total_persons = storage.get_total_count()
        
        return HealthResponse(
            status="healthy" if models_loaded else "unhealthy",
            version=settings.app_version,
            models_loaded=models_loaded,
            total_persons=total_persons,
            timestamp=datetime.now().isoformat()
        )
    
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return HealthResponse(
            status="unhealthy",
            version=settings.app_version,
            models_loaded=False,
            total_persons=0,
            timestamp=datetime.now().isoformat()
        )
