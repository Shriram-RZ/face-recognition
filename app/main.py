"""
Main FastAPI application
Entry point for the Face Recognition API
"""
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import time

from app.config import settings
from app.utils.logger import logger, setup_logger
from app.utils.storage import initialize_storage
from app.core.face_detector import initialize_detector
from app.core.face_embedder import initialize_embedder
from app.core.matcher import initialize_matcher
from app.api import register, recognize, manage


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup and shutdown events
    """
    # Startup
    logger.info("=" * 60)
    logger.info(f"Starting {settings.app_name} v{settings.app_version}")
    logger.info("=" * 60)
    
    try:
        # Initialize logger with settings
        setup_logger(
            name="face_recognition",
            level=settings.log_level,
            log_file=settings.log_file
        )
        
        # Initialize storage
        logger.info("Initializing embedding storage...")
        initialize_storage()
        
        # Initialize models
        logger.info("Loading face detection model (MTCNN)...")
        initialize_detector()
        
        logger.info("Loading face embedding model (FaceNet)...")
        initialize_embedder()
        
        logger.info("Initializing face matcher...")
        initialize_matcher()
        
        logger.info("✓ All models loaded successfully")
        logger.info(f"✓ API ready at http://{settings.host}:{settings.port}")
        logger.info("=" * 60)
    
    except Exception as e:
        logger.error(f"Failed to initialize application: {str(e)}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down application...")


# Create FastAPI application
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Production-ready FastAPI backend for real-time face recognition using deep learning",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)


# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all incoming requests"""
    start_time = time.time()
    
    # Log request
    logger.info(f"→ {request.method} {request.url.path}")
    
    # Process request
    response = await call_next(request)
    
    # Log response
    duration = time.time() - start_time
    logger.info(f"← {request.method} {request.url.path} - {response.status_code} ({duration:.3f}s)")
    
    return response


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Handle uncaught exceptions"""
    logger.error(f"Unhandled exception: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "Internal server error",
            "detail": str(exc) if settings.debug else "An unexpected error occurred"
        }
    )


# Include routers
app.include_router(register.router, prefix="/api")
app.include_router(recognize.router, prefix="/api")
app.include_router(manage.router, prefix="/api")


# Root endpoint
@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information"""
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "status": "running",
        "docs": "/docs",
        "health": "/api/health"
    }


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower()
    )
