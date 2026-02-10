"""
Configuration management for Face Recognition API
Handles environment variables and application settings
"""
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, field_validator
from typing import Optional
import os


class Settings(BaseSettings):
    """Application settings with environment variable support"""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        env_parse_none_str="null"
    )
    
    # API Settings
    app_name: str = "Face Recognition API"
    app_version: str = "1.0.0"
    debug: bool = Field(default=False)
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)
    
    # CORS Settings
    cors_origins: str = Field(
        default="http://localhost:3000,http://localhost:8000"
    )
    
    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins"""
        return [origin.strip() for origin in self.cors_origins.split(',') if origin.strip()]
    
    # File Upload Settings
    max_file_size: int = Field(default=10 * 1024 * 1024)  # 10MB
    allowed_extensions: set[str] = {".jpg", ".jpeg", ".png"}
    max_images_per_registration: int = Field(default=30)
    min_images_per_registration: int = Field(default=1)
    
    # Face Recognition Settings
    similarity_threshold: float = Field(default=0.6)
    face_detection_confidence: float = Field(default=0.9)
    embedding_dimension: int = 512
    
    # Model Settings
    device: str = Field(default="cpu")  # "cpu" or "cuda"
    pretrained_model: str = Field(default="vggface2")  # "vggface2" or "casia-webface"
    
    # Storage Settings
    embeddings_dir: str = Field(default="embeddings")
    embeddings_file: str = Field(default="face_embeddings.pkl")
    dataset_dir: str = Field(default="dataset")
    
    # Logging Settings
    log_level: str = Field(default="INFO")
    log_file: Optional[str] = Field(default=None)
    
    # Cache Settings
    enable_cache: bool = Field(default=True)
    cache_size: int = Field(default=1000)

    
    def get_embeddings_path(self) -> str:
        """Get full path to embeddings file"""
        os.makedirs(self.embeddings_dir, exist_ok=True)
        return os.path.join(self.embeddings_dir, self.embeddings_file)


# Global settings instance
settings = Settings()
