# Face Recognition System

A professional face recognition and authorization system built with Flask and OpenCV.

## Features

- **Face Detection**: Detect faces in uploaded images using OpenCV Haar Cascade
- **Live Camera Verification**: Real-time face scanning through webcam
- **Face Authorization System**: Compare reference photos with live camera feed
- **Face Comparison**: Compare two photos to determine if they show the same person
- **Secure HTTPS Support**: SSL certificate included for secure camera access

## Quick Start

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate SSL Certificate** (for camera access):
   ```bash
   python generate_ssl.py
   ```

3. **Start the Server**:
   ```bash
   # For HTTPS (recommended for camera access)
   $env:USE_HTTPS="true"; python app.py
   
   # Or for HTTP
   python app.py
   ```

4. **Access the System**:
   - **Face Scanner**: `https://localhost:5000/faces`
   - **Authorization System**: `https://localhost:5000/authorization`
   - **Main Page**: `https://localhost:5000/`

## Usage

### Face Scanner
1. Upload an image to detect faces
2. Use live camera for real-time detection
3. Compare two photos to see if they match

### Authorization System
1. Upload a reference photo of authorized person
2. Click "Analyze Face" to process reference
3. Start camera for live verification
4. Click "Verify Face" to authorize/deny access

## Security Notes

- The system uses a self-signed SSL certificate
- Browser will show security warning - click "Advanced" → "Proceed to localhost"
- Connection is encrypted despite the warning
- Perfectly safe for local development use

## File Structure

```
chat/
├── app.py                    # Main Flask application
├── simple_face_detector.py   # Face detection using OpenCV
├── face_recognition_tool.py  # Advanced face recognition tools
├── generate_ssl.py          # SSL certificate generator
├── server.crt               # SSL certificate
├── server.key               # SSL private key
├── requirements.txt         # Python dependencies
├── templates/
│   ├── index.html           # Main page
│   ├── face_scanner.html    # Face scanner interface
│   └── face_authorization.html # Authorization system
└── uploads/                 # Temporary upload directory
```

## Dependencies

- **Flask**: Web framework
- **OpenCV**: Computer vision and face detection
- **Ollama**: AI analysis (optional)
- **Cryptography**: SSL certificate generation

## Troubleshooting

### Camera Access Issues
- Use HTTPS (`https://localhost:5000`)
- Accept browser security warning
- Ensure camera permissions are granted

### Face Detection Issues
- Ensure good lighting conditions
- Face should be clearly visible
- Try different angles if detection fails

### SSL Certificate Issues
- Regenerate certificate: `python generate_ssl.py`
- Certificate valid for 365 days
- Works for localhost and 127.0.0.1

## API Endpoints

- `POST /api/detect_face` - Detect faces in uploaded image
- `POST /api/compare_faces` - Compare two faces

## License

This project is for educational and development purposes.
