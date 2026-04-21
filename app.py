import os
from typing import Any, Dict, List, Optional
import json
import base64
from werkzeug.utils import secure_filename

import ollama
from flask import Flask, jsonify, render_template, request, session

app = Flask(__name__, template_folder="templates", static_folder="static")

# Use environment variables so you don't need to edit code.
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-change-me")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:0.5b")

# Configure upload settings
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp'}
MAX_FILE_SIZE = 5 * 1024 * 1024  # 5MB

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

def _effective_ollama_host() -> str:
    host = (os.environ.get("OLLAMA_HOST") or "").strip()
    if not host:
        return "http://127.0.0.1:11434"
    
    # A common misconfiguration is setting OLLAMA_HOST to the website.
    lowered = host.lower()
    if "ollama.com" in lowered or "api.ollama" in lowered:
        print(f"Warning: OLLAMA_HOST '{host}' appears to be the public Ollama website.")
        print("Falling back to local Ollama server at http://127.0.0.1:11434")
        print("To fix this, either:")
        print("  1. Unset the OLLAMA_HOST environment variable, or")
        print("  2. Set OLLAMA_HOST=http://127.0.0.1:11434")
        return "http://127.0.0.1:11434"
    return host


OLLAMA_HOST = _effective_ollama_host()
print(f"DEBUG: Using Ollama host: {OLLAMA_HOST}")

def _get_ollama_client():
    """Get Ollama client with proper host configuration"""
    import ollama
    return ollama.Client(host=OLLAMA_HOST)

def _get_history() -> List[Dict[str, str]]:
    history = session.get("history")
    if not isinstance(history, list):
        history = []
    cleaned: List[Dict[str, str]] = []
    for item in history:
        if (
            isinstance(item, dict)
            and isinstance(item.get("role"), str)
            and isinstance(item.get("content"), str)
        ):
            cleaned.append({"role": item["role"], "content": item["content"]})
    return cleaned


def _set_history(history: List[Dict[str, str]]) -> None:
    session["history"] = history


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def save_uploaded_file(file):
    """Save uploaded file and return path"""
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        # Add timestamp to avoid conflicts
        import time
        timestamp = str(int(time.time()))
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        return filepath
    return None

@app.route('/')
def index():
    """Main page - face recognition system"""
    return render_template('index.html')

@app.post("/api/detect_face")
def detect_face():
    """Detect face in uploaded image and return face location"""
    try:
        # Check if image is uploaded as file (FormData)
        if 'image' in request.files:
            image_file = request.files['image']
            if image_file.filename == '':
                return jsonify({"success": False, "error": "No image file provided"}), 400
            
            # Save uploaded file temporarily
            temp_path = os.path.join(app.config['UPLOAD_FOLDER'], "temp_uploaded_face.jpg")
            image_file.save(temp_path)
            
        else:
            # Fallback to JSON base64 data (for camera captures)
            data = request.get_json(silent=True) or {}
            image_data = data.get("image_data", "")
            
            if not image_data:
                return jsonify({"success": False, "error": "No image data provided"}), 400
            
            # Convert base64 to image
            import base64
            from io import BytesIO
            
            # Remove data URL prefix
            if image_data.startswith("data:image/"):
                image_data = image_data.split(",")[1]
            
            # Decode base64
            image_bytes = base64.b64decode(image_data)
            
            # Save temporary image
            temp_path = os.path.join(app.config['UPLOAD_FOLDER'], "temp_camera_face.jpg")
            with open(temp_path, "wb") as f:
                f.write(image_bytes)
        
        # Use face detection to detect faces
        try:
            from simple_face_detector import simple_face_detector
            faces = simple_face_detector.detect_faces(temp_path)
            
            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            return jsonify({
                "success": True,
                "faces": faces,
                "message": f"Detected {len(faces)} face(s) in image"
            })
            
        except ImportError:
            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)
            return jsonify({
                "success": False,
                "error": "Face detection libraries not available"
            }), 500
        except Exception as e:
            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            return jsonify({
                "success": False,
                "error": f"Face detection failed: {str(e)}"
            }), 500
            
    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Request processing failed: {str(e)}"
        }), 500


@app.post("/api/compare_faces")
def compare_faces():
    """Compare two faces from uploaded images"""
    try:
        # Handle multipart form data
        message = request.form.get("message", "Compare these faces")
        model: str = request.form.get("model", DEFAULT_MODEL)
        
        # Get uploaded photos
        photo1_file = request.files.get('photo1')
        photo2_file = request.files.get('photo2')
        
        if not photo1_file or not photo2_file:
            return jsonify({"error": "Two photos required for face comparison"}), 400
        
        # Save uploaded photos
        photo1_path = save_uploaded_file(photo1_file)
        photo2_path = save_uploaded_file(photo2_file)
        
        if not photo1_path or not photo2_path:
            return jsonify({"error": "Failed to process uploaded images"}), 400
        
        # Use simple face detector to compare faces
        try:
            from simple_face_detector import simple_face_detector
            tool_result = simple_face_detector.compare_faces_simple(photo1_path, photo2_path)
        except ImportError:
            tool_result = {"success": False, "error": "Face detection not available"}
        
        # Get AI analysis
        base_system_prompt = f"""You are a face recognition assistant. Compare the two uploaded faces and determine if they are the same person.

Face comparison results:
{json.dumps(tool_result, indent=2)}

IMPORTANT ANALYSIS GUIDELINES:
1. Look at the similarity score (higher is better, above 0.7 is good match)
2. Check confidence level (higher is better, above medium is good)
3. Consider face size and position in comparison
4. Be more lenient - small variations in lighting/angle should still match

Based on these results, provide:
1. CLEAR ANSWER: "Same person" or "Different person"
2. CONFIDENCE LEVEL: High/Medium/Low based on similarity and confidence
3. EXPLANATION: Why you reached this conclusion
4. DEBUG INFO: Similarity scores and tolerance used

Face Recognition Tolerance: 0.7 (70% similarity threshold)
Similarity > 0.7 = Same person
Similarity < 0.7 = Different person"""
        
        messages = [
            {"role": "system", "content": base_system_prompt},
            {"role": "user", "content": message}
        ]
        
        # Call Ollama
        try:
            client = _get_ollama_client()
            resp = client.chat(model=model, messages=messages)
            assistant_content = resp.get("message", {}).get("content", "")
            
            if not isinstance(assistant_content, str) or not assistant_content.strip():
                assistant_content = "Face comparison completed, but analysis failed."
        except Exception as e:
            assistant_content = f"Face comparison error: {str(e)}"
        
        # Determine if same person based on tool result
        same_person = False
        if tool_result.get("success"):
            same_person = tool_result.get("same_person", False)
        
        return jsonify({
            "success": True,
            "reply": assistant_content,
            "same_person": same_person,
            "tool_result": tool_result,
            "confidence": tool_result.get("confidence", 0) if tool_result.get("success") else 0
        })
        
    except Exception as e:
        return jsonify({"error": f"Face comparison failed: {str(e)}"}), 500


@app.route('/faces')
def face_scanner():
    """Face scanner page"""
    return render_template('face_scanner.html')

@app.route('/authorization')
def face_authorization():
    """Face authorization system page"""
    return render_template('face_authorization.html')


if __name__ == "__main__":
    # Use localhost instead of 127.0.0.1 for better camera access
    import os
    
    # Check if we should use HTTPS
    use_https = os.environ.get("USE_HTTPS", "false").lower() == "true"
    
    print("Face Recognition System Starting...")
    print("Features: Face detection, Face comparison, Live authorization")
    print("Camera access: Enabled with HTTPS")
    
    if use_https:
        # Try to use HTTPS with SSL
        try:
            import ssl
            ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_context.load_cert_chain('server.crt', 'server.key')
            
            print("Starting HTTPS server for camera access...")
            print("Open: https://localhost:5000")
            print("Accept browser security warning if shown")
            
            app.run(
                host="localhost",  # Use localhost instead of 127.0.0.1
                port=int(os.environ.get("PORT", "5000")), 
                debug=True,
                ssl_context=ssl_context
            )
        except Exception as e:
            print(f"SSL setup failed: {e}")
            print("Falling back to HTTP with localhost...")
            print("Open: http://localhost:5000")
            app.run(
                host="localhost",  # Use localhost instead of 127.0.0.1
                port=int(os.environ.get("PORT", "5000")), 
                debug=True
            )
    else:
        print("Starting HTTP server with localhost (better for camera access)...")
        print("Open: http://localhost:5000")
        print("If camera still fails, try: https://localhost:5000 with SSL")
        
        app.run(
            host="localhost",  # Use localhost instead of 127.0.0.1
            port=int(os.environ.get("PORT", "5000")), 
            debug=True
        )
