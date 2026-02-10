"""
Face matching and identification
Matches face embeddings against stored database
"""
from typing import List, Dict, Optional, Tuple
import numpy as np

from app.utils.logger import logger
from app.utils.storage import get_storage
from app.config import settings


class FaceMatcher:
    """Face matching using cosine similarity"""
    
    def __init__(self):
        """Initialize face matcher"""
        self.threshold = settings.similarity_threshold
        logger.info(f"Initialized FaceMatcher with threshold {self.threshold}")
    
    def identify_face(self, embedding: np.ndarray) -> Tuple[str, float]:
        """
        Identify a face by matching against stored embeddings
        
        Args:
            embedding: Face embedding to identify
        
        Returns:
            Tuple of (name, confidence_score)
            Returns ("Unknown", score) if no match above threshold
        """
        try:
            storage = get_storage()
            all_embeddings = storage.get_all_embeddings()
            
            if not all_embeddings:
                logger.debug("No stored embeddings to match against")
                return "Unknown", 0.0
            
            best_match_name = "Unknown"
            best_match_score = 0.0
            
            # Compare against all stored embeddings
            for person_name, person_embeddings in all_embeddings.items():
                for stored_embedding in person_embeddings:
                    # Calculate cosine similarity
                    similarity = self._cosine_similarity(embedding, stored_embedding)
                    
                    # Update best match
                    if similarity > best_match_score:
                        best_match_score = similarity
                        best_match_name = person_name
            
            # Check if best match exceeds threshold
            if best_match_score < self.threshold:
                logger.debug(f"Best match score {best_match_score:.3f} below threshold {self.threshold}")
                return "Unknown", best_match_score
            
            logger.info(f"Identified as '{best_match_name}' with confidence {best_match_score:.3f}")
            return best_match_name, best_match_score
        
        except Exception as e:
            logger.error(f"Face identification failed: {str(e)}")
            return "Unknown", 0.0
    
    def identify_faces(self, embeddings: List[np.ndarray]) -> List[Tuple[str, float]]:
        """
        Identify multiple faces
        
        Args:
            embeddings: List of face embeddings
        
        Returns:
            List of (name, confidence_score) tuples
        """
        results = []
        for embedding in embeddings:
            name, score = self.identify_face(embedding)
            results.append((name, score))
        
        return results
    
    def _cosine_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two embeddings
        
        Args:
            emb1: First embedding (normalized)
            emb2: Second embedding (normalized)
        
        Returns:
            Cosine similarity score (0-1)
        """
        # Since embeddings are L2 normalized, dot product = cosine similarity
        similarity = np.dot(emb1, emb2)
        return float(np.clip(similarity, 0.0, 1.0))
    
    def get_top_matches(
        self,
        embedding: np.ndarray,
        top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Get top K matches for a face embedding
        
        Args:
            embedding: Face embedding
            top_k: Number of top matches to return
        
        Returns:
            List of (name, score) tuples sorted by score
        """
        try:
            storage = get_storage()
            all_embeddings = storage.get_all_embeddings()
            
            if not all_embeddings:
                return []
            
            matches = []
            
            # Calculate similarity with all stored embeddings
            for person_name, person_embeddings in all_embeddings.items():
                # Get best score for this person
                best_score = max(
                    self._cosine_similarity(embedding, stored_emb)
                    for stored_emb in person_embeddings
                )
                matches.append((person_name, best_score))
            
            # Sort by score and return top K
            matches.sort(key=lambda x: x[1], reverse=True)
            return matches[:top_k]
        
        except Exception as e:
            logger.error(f"Failed to get top matches: {str(e)}")
            return []
    
    def verify_face(
        self,
        embedding: np.ndarray,
        claimed_name: str
    ) -> Tuple[bool, float]:
        """
        Verify if a face belongs to a claimed identity
        
        Args:
            embedding: Face embedding to verify
            claimed_name: Claimed person name
        
        Returns:
            Tuple of (is_verified, confidence_score)
        """
        try:
            storage = get_storage()
            person_data = storage.get_person(claimed_name)
            
            if not person_data:
                logger.warning(f"Person '{claimed_name}' not found in database")
                return False, 0.0
            
            # Get stored embeddings for claimed person
            stored_embeddings = [
                np.array(emb) for emb in person_data['embeddings']
            ]
            
            # Calculate best match score
            best_score = max(
                self._cosine_similarity(embedding, stored_emb)
                for stored_emb in stored_embeddings
            )
            
            is_verified = best_score >= self.threshold
            logger.info(f"Verification for '{claimed_name}': {is_verified} (score: {best_score:.3f})")
            
            return is_verified, best_score
        
        except Exception as e:
            logger.error(f"Face verification failed: {str(e)}")
            return False, 0.0


# Global matcher instance (initialized in main.py)
matcher: Optional[FaceMatcher] = None


def get_matcher() -> FaceMatcher:
    """Get global matcher instance"""
    if matcher is None:
        raise RuntimeError("Matcher not initialized. Call initialize_matcher() first.")
    return matcher


def initialize_matcher() -> FaceMatcher:
    """Initialize global matcher instance"""
    global matcher
    matcher = FaceMatcher()
    return matcher
