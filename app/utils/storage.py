"""
Embedding storage and management
Handles persistence and caching of face embeddings
"""
import pickle
import os
from typing import Dict, List, Optional
from datetime import datetime
import threading
import numpy as np
from collections import OrderedDict

from app.utils.logger import logger
from app.config import settings


class EmbeddingStorage:
    """Thread-safe embedding storage with in-memory caching"""
    
    def __init__(self, storage_path: str):
        """
        Initialize storage
        
        Args:
            storage_path: Path to pickle file for persistence
        """
        self.storage_path = storage_path
        self.lock = threading.Lock()
        self._cache: OrderedDict[str, Dict] = OrderedDict()
        self._load_embeddings()
    
    def _load_embeddings(self) -> None:
        """Load embeddings from disk into cache"""
        with self.lock:
            if os.path.exists(self.storage_path):
                try:
                    with open(self.storage_path, 'rb') as f:
                        data = pickle.load(f)
                        self._cache = OrderedDict(data)
                    logger.info(f"Loaded {len(self._cache)} persons from {self.storage_path}")
                except Exception as e:
                    logger.error(f"Failed to load embeddings: {str(e)}")
                    self._cache = OrderedDict()
            else:
                logger.info("No existing embeddings file found, starting fresh")
                self._cache = OrderedDict()
    
    def _save_embeddings(self) -> None:
        """Save embeddings from cache to disk"""
        try:
            # Create backup if file exists
            if os.path.exists(self.storage_path):
                backup_path = f"{self.storage_path}.backup"
                os.replace(self.storage_path, backup_path)
            
            # Save to disk
            with open(self.storage_path, 'wb') as f:
                pickle.dump(dict(self._cache), f, protocol=pickle.HIGHEST_PROTOCOL)
            
            logger.info(f"Saved {len(self._cache)} persons to {self.storage_path}")
        
        except Exception as e:
            logger.error(f"Failed to save embeddings: {str(e)}")
            raise
    
    def add_person(self, name: str, embeddings: List[np.ndarray]) -> int:
        """
        Add or update person with their face embeddings
        
        Args:
            name: Person's name
            embeddings: List of face embeddings (numpy arrays)
        
        Returns:
            Number of embeddings stored
        """
        with self.lock:
            # Convert embeddings to list for JSON serialization
            embedding_list = [emb.tolist() for emb in embeddings]
            
            person_data = {
                'name': name,
                'embeddings': embedding_list,
                'count': len(embedding_list),
                'registered_at': datetime.now().isoformat(),
                'updated_at': datetime.now().isoformat()
            }
            
            # Update or add person
            if name in self._cache:
                # Append new embeddings to existing ones
                existing_embeddings = self._cache[name]['embeddings']
                person_data['embeddings'] = existing_embeddings + embedding_list
                person_data['count'] = len(person_data['embeddings'])
                person_data['registered_at'] = self._cache[name]['registered_at']
                logger.info(f"Updated person '{name}' with {len(embedding_list)} new embeddings")
            else:
                logger.info(f"Added new person '{name}' with {len(embedding_list)} embeddings")
            
            self._cache[name] = person_data
            
            # Enforce cache size limit
            if settings.enable_cache and len(self._cache) > settings.cache_size:
                self._cache.popitem(last=False)  # Remove oldest item
            
            self._save_embeddings()
            return person_data['count']
    
    def get_person(self, name: str) -> Optional[Dict]:
        """
        Get person data by name
        
        Args:
            name: Person's name
        
        Returns:
            Person data dict or None if not found
        """
        with self.lock:
            return self._cache.get(name)
    
    def get_all_persons(self) -> List[Dict]:
        """
        Get all registered persons
        
        Returns:
            List of person data dicts
        """
        with self.lock:
            return [
                {
                    'name': person_data['name'],
                    'image_count': person_data['count'],
                    'registered_at': person_data['registered_at'],
                    'updated_at': person_data.get('updated_at', person_data['registered_at'])
                }
                for person_data in self._cache.values()
            ]
    
    def get_all_embeddings(self) -> Dict[str, List[np.ndarray]]:
        """
        Get all embeddings for matching
        
        Returns:
            Dict mapping person names to their embeddings
        """
        with self.lock:
            return {
                name: [np.array(emb) for emb in person_data['embeddings']]
                for name, person_data in self._cache.items()
            }
    
    def delete_person(self, name: str) -> bool:
        """
        Delete person and their embeddings
        
        Args:
            name: Person's name
        
        Returns:
            True if deleted, False if not found
        """
        with self.lock:
            if name in self._cache:
                del self._cache[name]
                self._save_embeddings()
                logger.info(f"Deleted person '{name}'")
                return True
            else:
                logger.warning(f"Person '{name}' not found for deletion")
                return False
    
    def person_exists(self, name: str) -> bool:
        """
        Check if person exists
        
        Args:
            name: Person's name
        
        Returns:
            True if person exists
        """
        with self.lock:
            return name in self._cache
    
    def get_total_count(self) -> int:
        """Get total number of registered persons"""
        with self.lock:
            return len(self._cache)
    
    def clear_all(self) -> None:
        """Clear all embeddings (use with caution)"""
        with self.lock:
            self._cache.clear()
            self._save_embeddings()
            logger.warning("Cleared all embeddings")


# Global storage instance (initialized in main.py)
storage: Optional[EmbeddingStorage] = None


def get_storage() -> EmbeddingStorage:
    """Get global storage instance"""
    if storage is None:
        raise RuntimeError("Storage not initialized. Call initialize_storage() first.")
    return storage


def initialize_storage() -> EmbeddingStorage:
    """Initialize global storage instance"""
    global storage
    storage_path = settings.get_embeddings_path()
    storage = EmbeddingStorage(storage_path)
    logger.info(f"Initialized embedding storage at {storage_path}")
    return storage
