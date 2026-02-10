"""
Face detection using MTCNN
Detects faces in images and returns bounding boxes and face crops
"""
from typing import List, Tuple, Optional
import numpy as np
from PIL import Image
from facenet_pytorch import MTCNN
import torch

from app.utils.logger import logger
from app.config import settings


class FaceDetector:
    """Face detection using MTCNN"""
    
    def __init__(self):
        """Initialize MTCNN face detector"""
        self.device = torch.device(settings.device)
        
        # Initialize MTCNN with optimized parameters
        self.mtcnn = MTCNN(
            image_size=160,  # Standard size for FaceNet
            margin=20,       # Margin around detected face
            min_face_size=20,  # Minimum face size to detect
            thresholds=[0.6, 0.7, 0.7],  # Detection thresholds
            factor=0.709,    # Scale factor for image pyramid
            post_process=True,  # Post-process detected faces
            device=self.device,
            keep_all=True    # Keep all detected faces
        )
        
        logger.info(f"Initialized MTCNN face detector on {self.device}")
    
    def detect_faces(
        self,
        image: Image.Image,
        return_prob: bool = True
    ) -> Tuple[Optional[List[np.ndarray]], Optional[List[dict]]]:
        """
        Detect faces in an image
        
        Args:
            image: PIL Image object
            return_prob: Whether to return detection probabilities
        
        Returns:
            Tuple of (face_crops, face_info)
            - face_crops: List of face images as numpy arrays (160x160x3)
            - face_info: List of dicts with bounding boxes and probabilities
        """
        try:
            # Detect faces and get bounding boxes
            boxes, probs = self.mtcnn.detect(image)
            
            if boxes is None or len(boxes) == 0:
                logger.debug("No faces detected in image")
                return None, None
            
            # Filter by confidence threshold
            valid_indices = [
                i for i, prob in enumerate(probs)
                if prob >= settings.face_detection_confidence
            ]
            
            if not valid_indices:
                logger.debug(f"No faces above confidence threshold {settings.face_detection_confidence}")
                return None, None
            
            boxes = boxes[valid_indices]
            probs = probs[valid_indices]
            
            # Extract and align faces
            face_crops = []
            face_info = []
            
            for box, prob in zip(boxes, probs):
                # Get aligned face crop
                face_crop = self._extract_face(image, box)
                
                if face_crop is not None:
                    face_crops.append(face_crop)
                    
                    # Store face information
                    info = {
                        'bounding_box': {
                            'x1': int(box[0]),
                            'y1': int(box[1]),
                            'x2': int(box[2]),
                            'y2': int(box[3])
                        },
                        'confidence': float(prob)
                    }
                    face_info.append(info)
            
            logger.info(f"Detected {len(face_crops)} faces with confidence >= {settings.face_detection_confidence}")
            return face_crops, face_info
        
        except Exception as e:
            logger.error(f"Face detection failed: {str(e)}")
            raise
    
    def _extract_face(self, image: Image.Image, box: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract and align face from image using bounding box
        
        Args:
            image: PIL Image object
            box: Bounding box [x1, y1, x2, y2]
        
        Returns:
            Face crop as numpy array (160x160x3) or None
        """
        try:
            # Ensure box coordinates are within image bounds
            img_width, img_height = image.size
            x1 = max(0, int(box[0]))
            y1 = max(0, int(box[1]))
            x2 = min(img_width, int(box[2]))
            y2 = min(img_height, int(box[3]))
            
            # Crop face
            face = image.crop((x1, y1, x2, y2))
            
            # Resize to standard size
            face = face.resize((160, 160), Image.Resampling.LANCZOS)
            
            # Convert to numpy array
            face_array = np.array(face)
            
            return face_array
        
        except Exception as e:
            logger.error(f"Failed to extract face: {str(e)}")
            return None
    
    def detect_single_face(self, image: Image.Image) -> Tuple[Optional[np.ndarray], Optional[dict]]:
        """
        Detect single face in image (returns first detected face)
        
        Args:
            image: PIL Image object
        
        Returns:
            Tuple of (face_crop, face_info) or (None, None)
        """
        face_crops, face_info = self.detect_faces(image)
        
        if face_crops and len(face_crops) > 0:
            return face_crops[0], face_info[0]
        
        return None, None


# Global detector instance (initialized in main.py)
detector: Optional[FaceDetector] = None


def get_detector() -> FaceDetector:
    """Get global detector instance"""
    if detector is None:
        raise RuntimeError("Detector not initialized. Call initialize_detector() first.")
    return detector


def initialize_detector() -> FaceDetector:
    """Initialize global detector instance"""
    global detector
    detector = FaceDetector()
    return detector
