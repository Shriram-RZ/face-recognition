import sys
import os
import numpy as np
from PIL import Image
import torch

# Add project root to path
sys.path.append(os.getcwd())

# Mock invalid environment variables to prevent pydantic validation error during import
os.environ["CORS_ORIGINS"] = "http://localhost:3000"

try:
    from app.core.face_detector import FaceDetector
    from app.core.face_embedder import FaceEmbedder
    from app.core.matcher import FaceMatcher
    
    def test_pipeline():
        print("="*50)
        print("VERIFYING FACE RECOGNITION PIPELINE")
        print("="*50)
        
        # 1. Initialize Models
        print("\n[1] Initializing models...")
        try:
            detector = FaceDetector()
            embedder = FaceEmbedder()
            matcher = FaceMatcher()
            print("✅ Models initialized successfully")
        except Exception as e:
            print(f"❌ Model initialization failed: {e}")
            return
            
        # 2. Create Dummy Data
        print("\n[2] Creating dummy image data...")
        # Create a blank image 
        img = Image.new('RGB', (500, 500), color='white')
        # Create a dummy face crop (random noise)
        dummy_face = np.random.randint(0, 255, (160, 160, 3), dtype=np.uint8)
        
        # 3. Test Detection (might not detect face in noise, but should run)
        print("\n[3] Testing face detection...")
        try:
            face_crops, _ = detector.detect_faces(img)
            print("✅ Detection ran successfully (finding no faces is expected for blank image)")
        except Exception as e:
            print(f"❌ Detection failed: {e}")
            return

        # 4. Test Embedding (Critical: verify tensor dimensions)
        print("\n[4] Testing embedding generation...")
        try:
            # Test single embedding
            print("   - Testing single face embedding...")
            emb_single = embedder.generate_embedding(dummy_face)
            print(f"     Shape: {emb_single.shape}")
            if emb_single.shape != (512,):
                print(f"❌ Invalid single embedding shape: {emb_single.shape}")
                return
            
            # Test batch embedding
            print("   - Testing batch face embedding (batch=3)...")
            batch_faces = [dummy_face, dummy_face, dummy_face]
            emb_batch = embedder.generate_embeddings(batch_faces)
            print(f"     Generated {len(emb_batch)} embeddings")
            if len(emb_batch) != 3 or emb_batch[0].shape != (512,):
                print(f"❌ Invalid batch embedding results")
                return
                
            print("✅ Embedding generation successful")
        except Exception as e:
            print(f"❌ Embedding validation failed: {e}")
            import traceback
            traceback.print_exc()
            return

        # 5. Test Matching
        print("\n[5] Testing matching logic...")
        try:
            # Match identical embeddings (should be 1.0)
            score = matcher._cosine_similarity(emb_single, emb_single)
            print(f"   - Self-similarity score: {score:.4f}")
            if score < 0.99:
                print("❌ Self-similarity too low")
                return
            print("✅ Matching logic verified")
        except Exception as e:
            print(f"❌ Matching failed: {e}")
            return

        print("\n" + "="*50)
        print("✅ ALL CHECKS PASSED")
        print("="*50)

    if __name__ == "__main__":
        test_pipeline()

except ImportError as e:
    print(f"Import Error: {e}")
    print("Make sure you are running this from the project root")
