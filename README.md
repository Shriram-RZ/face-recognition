# Face Recognition API

A **production-ready FastAPI backend** for **real-time face recognition** using deep learning. This system uses MTCNN for face detection and FaceNet for generating face embeddings, enabling accurate identification with cosine similarity matching.

---

## 🚀 Features

- ✅ **Real-time face recognition** with high accuracy
- ✅ **Multi-face detection** in single images
- ✅ **RESTful API** with comprehensive endpoints
- ✅ **Async operations** for optimal performance
- ✅ **Thread-safe embedding storage** with automatic persistence
- ✅ **Base64 image support** for webcam/CCTV integration
- ✅ **Configurable similarity threshold** for identification
- ✅ **CORS support** for web applications
- ✅ **Comprehensive logging** and error handling
- ✅ **Auto-generated API documentation** (Swagger/ReDoc)

---

## 🏗️ Architecture

### Technology Stack

- **Framework**: FastAPI (Python 3.10+)
- **Face Detection**: MTCNN (Multi-task Cascaded Convolutional Networks)
- **Face Embeddings**: FaceNet (InceptionResnetV1, pretrained on VGGFace2)
- **Similarity Matching**: Cosine similarity with configurable threshold
- **Storage**: Pickle-based persistence with in-memory caching
- **Server**: Uvicorn (ASGI)

### Project Structure

```
face-recognition/
├── app/
│   ├── main.py                 # FastAPI application entry point
│   ├── config.py               # Configuration management
│   ├── api/
│   │   ├── register.py         # Registration endpoints
│   │   ├── recognize.py        # Recognition endpoints
│   │   └── manage.py           # Management endpoints
│   ├── core/
│   │   ├── face_detector.py    # MTCNN face detection
│   │   ├── face_embedder.py    # FaceNet embedding generation
│   │   └── matcher.py          # Cosine similarity matching
│   ├── models/
│   │   └── schemas.py          # Pydantic models
│   └── utils/
│       ├── storage.py          # Embedding persistence
│       ├── image_utils.py      # Image processing
│       └── logger.py           # Logging configuration
├── embeddings/                  # Stored embeddings (auto-created)
├── dataset/                     # Sample dataset directory
├── requirements.txt
├── .env.example
└── README.md
```

---

## 📦 Installation

### Prerequisites

- Python 3.10 or higher
- pip package manager
- (Optional) CUDA-capable GPU for faster processing

### Setup Steps

1. **Clone or navigate to the project directory**:
   ```bash
   cd d:/college-projects/face-recognition
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**:
   - Windows:
     ```bash
     venv\Scripts\activate
     ```
   - Linux/Mac:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

5. **Configure environment variables**:
   ```bash
   copy .env.example .env
   ```
   Edit `.env` to customize settings (optional).

6. **Run the server**:
   ```bash
   uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   ```

7. **Access the API**:
   - API: http://localhost:8000
   - Swagger Docs: http://localhost:8000/docs
   - ReDoc: http://localhost:8000/redoc

---

## 🔧 Configuration

Edit the `.env` file to customize settings:

| Variable | Default | Description |
|----------|---------|-------------|
| `DEBUG` | `False` | Enable debug mode |
| `HOST` | `0.0.0.0` | Server host |
| `PORT` | `8000` | Server port |
| `SIMILARITY_THRESHOLD` | `0.6` | Minimum similarity for identification (0-1) |
| `FACE_DETECTION_CONFIDENCE` | `0.9` | Minimum face detection confidence (0-1) |
| `DEVICE` | `cpu` | Device for model inference (`cpu` or `cuda`) |
| `MAX_FILE_SIZE` | `10485760` | Maximum upload file size (bytes) |
| `MAX_IMAGES_PER_REGISTRATION` | `30` | Maximum images per registration |
| `LOG_LEVEL` | `INFO` | Logging level |

---

## 📡 API Endpoints

### 1. Register Person

**POST** `/api/register`

Register a new person with face images.

**Request** (multipart/form-data):
- `name` (string): Person's name
- `images` (files): 1-30 face images (JPEG/PNG)

**Example (cURL)**:
```bash
curl -X POST "http://localhost:8000/api/register" \
  -F "name=John Doe" \
  -F "images=@photo1.jpg" \
  -F "images=@photo2.jpg" \
  -F "images=@photo3.jpg"
```

**Response**:
```json
{
  "success": true,
  "person_name": "John Doe",
  "faces_registered": 3,
  "message": "Successfully registered 3 face(s) for John Doe. Total faces in database: 3"
}
```

---

### 2. Recognize Faces

**POST** `/api/recognize`

Identify faces in an uploaded image.

**Request** (multipart/form-data):
- `image` (file): Image file (JPEG/PNG)

**Example (cURL)**:
```bash
curl -X POST "http://localhost:8000/api/recognize" \
  -F "image=@test_image.jpg"
```

**Response**:
```json
{
  "success": true,
  "timestamp": "2026-02-08T08:16:39+05:30",
  "faces_detected": 2,
  "results": [
    {
      "name": "John Doe",
      "confidence": 0.87,
      "bounding_box": {
        "x1": 120,
        "y1": 80,
        "x2": 280,
        "y2": 240
      }
    },
    {
      "name": "Unknown",
      "confidence": 0.42,
      "bounding_box": {
        "x1": 350,
        "y1": 100,
        "x2": 510,
        "y2": 260
      }
    }
  ]
}
```

---

### 3. Recognize Faces (Base64)

**POST** `/api/recognize/base64`

Identify faces in a base64-encoded image (ideal for webcam/CCTV).

**Request** (JSON):
```json
{
  "base64_image": "data:image/jpeg;base64,/9j/4AAQSkZJRg..."
}
```

**Example (cURL)**:
```bash
curl -X POST "http://localhost:8000/api/recognize/base64" \
  -H "Content-Type: application/json" \
  -d '{"base64_image": "data:image/jpeg;base64,/9j/4AAQ..."}'
```

**Response**: Same as `/api/recognize`

---

### 4. List All Persons

**GET** `/api/persons`

Get all registered persons.

**Example (cURL)**:
```bash
curl -X GET "http://localhost:8000/api/persons"
```

**Response**:
```json
{
  "success": true,
  "total_persons": 2,
  "persons": [
    {
      "name": "John Doe",
      "image_count": 15,
      "registered_at": "2026-02-08T08:00:00+05:30",
      "updated_at": "2026-02-08T08:10:00+05:30"
    },
    {
      "name": "Jane Smith",
      "image_count": 12,
      "registered_at": "2026-02-08T08:05:00+05:30",
      "updated_at": "2026-02-08T08:05:00+05:30"
    }
  ]
}
```

---

### 5. Delete Person

**DELETE** `/api/person/{name}`

Delete a person and their embeddings.

**Example (cURL)**:
```bash
curl -X DELETE "http://localhost:8000/api/person/John%20Doe"
```

**Response**:
```json
{
  "success": true,
  "person_name": "John Doe",
  "message": "Successfully deleted 'John Doe' and all associated embeddings"
}
```

---

### 6. Health Check

**GET** `/api/health`

Check API health and model status.

**Example (cURL)**:
```bash
curl -X GET "http://localhost:8000/api/health"
```

**Response**:
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "models_loaded": true,
  "total_persons": 2,
  "timestamp": "2026-02-08T08:16:39+05:30"
}
```

---

## 🧪 Testing with Postman

1. Import the API into Postman using the OpenAPI spec: http://localhost:8000/openapi.json
2. Create a new collection and add requests for each endpoint
3. For file uploads, use the "form-data" body type
4. For base64 recognition, use the "raw" body type with JSON

---

## 🎯 Usage Examples

### Python Example (Registration)

```python
import requests

url = "http://localhost:8000/api/register"
files = [
    ('images', open('photo1.jpg', 'rb')),
    ('images', open('photo2.jpg', 'rb')),
    ('images', open('photo3.jpg', 'rb'))
]
data = {'name': 'John Doe'}

response = requests.post(url, files=files, data=data)
print(response.json())
```

### Python Example (Recognition)

```python
import requests

url = "http://localhost:8000/api/recognize"
files = {'image': open('test.jpg', 'rb')}

response = requests.post(url, files=files)
result = response.json()

for face in result['results']:
    print(f"Name: {face['name']}, Confidence: {face['confidence']}")
```

### JavaScript Example (Base64 Recognition)

```javascript
const imageBase64 = "data:image/jpeg;base64,/9j/4AAQ...";

fetch('http://localhost:8000/api/recognize/base64', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ base64_image: imageBase64 })
})
.then(res => res.json())
.then(data => {
  data.results.forEach(face => {
    console.log(`${face.name}: ${face.confidence}`);
  });
});
```

---

## 🚀 Production Deployment

### Performance Optimization

1. **Use GPU acceleration**:
   - Set `DEVICE=cuda` in `.env`
   - Ensure CUDA and cuDNN are installed

2. **Adjust worker processes**:
   ```bash
   uvicorn app.main:app --workers 4 --host 0.0.0.0 --port 8000
   ```

3. **Use a reverse proxy** (Nginx):
   ```nginx
   server {
       listen 80;
       server_name your-domain.com;
       
       location / {
           proxy_pass http://127.0.0.1:8000;
           proxy_set_header Host $host;
           proxy_set_header X-Real-IP $remote_addr;
       }
   }
   ```

### Docker Deployment

Create a `Dockerfile`:

```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run:
```bash
docker build -t face-recognition-api .
docker run -p 8000:8000 -v $(pwd)/embeddings:/app/embeddings face-recognition-api
```

### Security Considerations

1. **Enable HTTPS** in production
2. **Add authentication** (JWT tokens, API keys)
3. **Rate limiting** to prevent abuse
4. **Input sanitization** (already implemented)
5. **Regular backups** of embeddings directory
6. **Monitor logs** for suspicious activity

---

## 📊 Dataset Structure

Organize your dataset as follows:

```
dataset/
├── person1_name/
│   ├── img1.jpg
│   ├── img2.jpg
│   └── img3.jpg
├── person2_name/
│   ├── img1.jpg
│   └── img2.jpg
└── person3_name/
    ├── img1.jpg
    ├── img2.jpg
    └── img3.jpg
```

**Best Practices**:
- Use 5-30 images per person
- Include various angles and lighting conditions
- Ensure clear, front-facing photos
- Avoid sunglasses or face coverings
- Use high-resolution images (minimum 640x480)

---

## 🐛 Troubleshooting

### Models not loading
- Ensure internet connection for first-time model download
- Check `DEVICE` setting matches your hardware
- Verify PyTorch installation: `python -c "import torch; print(torch.__version__)"`

### Low recognition accuracy
- Increase `SIMILARITY_THRESHOLD` (e.g., 0.7)
- Register more images per person
- Ensure good quality registration images
- Check `FACE_DETECTION_CONFIDENCE` setting

### Out of memory errors
- Reduce batch size (process images one at a time)
- Use CPU instead of GPU for small deployments
- Reduce `CACHE_SIZE` in settings

---

## 📝 License

This project is provided as-is for educational and commercial use. Ensure compliance with biometric data regulations in your jurisdiction.

---

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Database integration (PostgreSQL, MongoDB)
- Authentication and authorization
- Face liveness detection
- Age and gender estimation
- Emotion recognition
- Performance benchmarking

---

## 📧 Support

For issues or questions:
1. Check the API documentation at `/docs`
2. Review the logs for error details
3. Verify configuration in `.env`
4. Test with the health endpoint `/api/health`

---

**Built with ❤️ using FastAPI, MTCNN, and FaceNet**
