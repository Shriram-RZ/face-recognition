"""
Face embedding generation using FaceNet
Generates 512-dimensional embeddings for face recognition
"""
from typing import List, Optional
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1

from app.utils.logger import logger
from app.config import settings


class FaceEmbedder:
    """Face embedding generation using FaceNet"""
    
    def __init__(self):
        """Initialize FaceNet model"""
        self.device = torch.device(settings.device)
        
        # Load pretrained InceptionResnetV1 model
        self.model = InceptionResnetV1(
            pretrained=settings.pretrained_model,
            classify=False,  # We want embeddings, not classification
            device=self.device
        ).eval()
        
        logger.info(f"Initialized FaceNet ({settings.pretrained_model}) on {self.device}")
    
    def generate_embedding(self, face_crop: np.ndarray) -> np.ndarray:
        """
        Generate embedding for a single face
        
        Args:
            face_crop: Face image as numpy array (160x160x3)
        
        Returns:
            Face embedding as numpy array (512,)
        """
        try:
            # Preprocess face (returns 3D tensor: 3x160x160)
            face_tensor = self._preprocess_face(face_crop)
            
            # Add batch dimension (1x3x160x160)
            face_tensor = face_tensor.unsqueeze(0).to(self.device)
            
            # Generate embedding
            with torch.no_grad():
                embedding = self.model(face_tensor)
            
            # Convert to numpy and normalize
            embedding = embedding.cpu().numpy().flatten()
            embedding = embedding / np.linalg.norm(embedding)  # L2 normalization
            
            logger.debug(f"Generated embedding with shape {embedding.shape}")
            return embedding
        
        except Exception as e:
            logger.error(f"Failed to generate embedding: {str(e)}")
            raise
    
    def generate_embeddings(self, face_crops: List[np.ndarray]) -> List[np.ndarray]:
        """
        Generate embeddings for multiple faces (batch processing)
        
        Args:
            face_crops: List of face images as numpy arrays
        
        Returns:
            List of face embeddings
        """
        try:
            if not face_crops:
                return []
            
            # Preprocess all faces (list of 3D tensors)
            face_tensors_list = [self._preprocess_face(face) for face in face_crops]
            
            # Stack into batch (Bx3x160x160)
            face_tensors = torch.stack(face_tensors_list).to(self.device)
            
            # Generate embeddings in batch
            with torch.no_grad():
                embeddings = self.model(face_tensors)
            
            # Convert to numpy and normalize
            embeddings = embeddings.cpu().numpy()
            embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
            
            logger.info(f"Generated {len(embeddings)} embeddings")
            return [emb for emb in embeddings]
        
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {str(e)}")
            raise
    
    def _preprocess_face(self, face_crop: np.ndarray) -> torch.Tensor:
        """
        Preprocess face crop for FaceNet model
        
        Args:
            face_crop: Face image as numpy array (160x160x3)
        
        Returns:
            Preprocessed face tensor (channels, height, width)
        """
        # Convert to float and normalize to [-1, 1]
        face = face_crop.astype(np.float32)
        face = (face - 127.5) / 128.0
        
        # Convert to tensor and change from HWC to CHW format
        face_tensor = torch.from_numpy(face).permute(2, 0, 1)
        
        return face_tensor
    
    def compare_embeddings(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Compare two embeddings using cosine similarity
        
        Args:
            emb1: First embedding
            emb2: Second embedding
        
        Returns:
            Cosine similarity score (0-1, higher is more similar)
        """
        # Cosine similarity (embeddings are already normalized)
        similarity = np.dot(emb1, emb2)
        return float(similarity)


# Global embedder instance (initialized in main.py)
embedder: Optional[FaceEmbedder] = None


def get_embedder() -> FaceEmbedder:
    """Get global embedder instance"""
    if embedder is None:
        raise RuntimeError("Embedder not initialized. Call initialize_embedder() first.")
    return embedder


def initialize_embedder() -> FaceEmbedder:
    """Initialize global embedder instance"""
    global embedder
    embedder = FaceEmbedder()
    return embedder
