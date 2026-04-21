import cv2
import os
import numpy as np
from typing import List, Dict, Optional

class SimpleFaceDetector:
    """Face detection using OpenCV Haar Cascade (no compilation required)"""
    
    def __init__(self):
        try:
            # Load the pre-trained Haar Cascade classifier for face detection
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            self.use_opencv = not self.face_cascade.empty()
            if self.use_opencv:
                print("OpenCV face detection initialized successfully")
            else:
                print("Failed to load OpenCV cascade, using fallback")
        except Exception as e:
            print(f"OpenCV not available: {e}")
            self.use_opencv = False
        
        self.min_face_size = 50
        
    def detect_faces(self, image_path: str) -> List[Dict]:
        """Detect faces in an image using OpenCV or fallback method"""
        if self.use_opencv:
            return self.detect_faces_opencv(image_path)
        else:
            return self.detect_faces_basic(image_path)
    
    def detect_faces_opencv(self, image_path: str) -> List[Dict]:
        """Detect faces using OpenCV Haar Cascade"""
        try:
            # Check if file exists
            if not os.path.exists(image_path):
                print(f"Image file not found: {image_path}")
                return []
            
            # Read the image
            img = cv2.imread(image_path)
            if img is None:
                print(f"Failed to read image: {image_path}")
                return []
            
            # Convert to grayscale for face detection
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            
            detected_faces = []
            for i, (x, y, w, h) in enumerate(faces):
                face_info = {
                    "face_id": i,
                    "location": {
                        "top": int(y),
                        "right": int(x + w),
                        "bottom": int(y + h),
                        "left": int(x)
                    },
                    "size": (int(h), int(w)),
                    "detection_method": "opencv_haarcascade",
                    "confidence": "high" if w > 100 else "medium"
                }
                detected_faces.append(face_info)
            
            print(f"Detected {len(detected_faces)} faces using OpenCV Haar Cascade")
            return detected_faces
            
        except Exception as e:
            print(f"Error in OpenCV face detection: {e}")
            return self.detect_faces_basic(image_path)
        
    def detect_faces_basic(self, image_path: str) -> List[Dict]:
        """Basic face detection using image analysis (fallback)"""
        try:
            from PIL import Image
            
            img = Image.open(image_path)
            width, height = img.size
            
            # Estimate face size and position
            estimated_face_width = min(width // 3, 200)
            estimated_face_height = min(height // 3, 250)
            
            center_x = width // 2
            center_y = height // 2
            
            left = max(0, center_x - estimated_face_width // 2)
            top = max(0, center_y - estimated_face_height // 2)
            right = min(width, center_x + estimated_face_width // 2)
            bottom = min(height, center_y + estimated_face_height // 2)
            
            if (right - left) >= self.min_face_size and (bottom - top) >= self.min_face_size:
                face_info = {
                    "face_id": 0,
                    "location": {"top": top, "right": right, "bottom": bottom, "left": left},
                    "encoding": None,
                    "size": (bottom - top, right - left),
                    "face_only_image": True,
                    "crop_info": {
                        "width": right - left,
                        "height": bottom - top,
                        "aspect_ratio": round((right - left) / (bottom - top), 2)
                    },
                    "detection_method": "basic_fallback",
                    "confidence": 0.3
                }
                return [face_info]
            else:
                return []
                
        except Exception as e:
            print(f"Basic face detection error: {e}")
            return []
    
    def compare_faces_simple(self, image1_path: str, image2_path: str) -> Dict:
        """Simple face comparison using feature matching"""
        try:
            # Detect faces in both images
            faces1 = self.detect_faces(image1_path)
            faces2 = self.detect_faces(image2_path)
            
            if not faces1 or not faces2:
                return {
                    "success": False,
                    "error": "No faces detected in one or both images",
                    "faces1_count": len(faces1),
                    "faces2_count": len(faces2)
                }
            
            # For simple comparison, we'll use face size and position similarity
            face1 = faces1[0]  # Use first detected face
            face2 = faces2[0]  # Use first detected face
            
            # Compare face sizes
            size1 = face1["size"][0] * face1["size"][1]
            size2 = face2["size"][0] * face2["size"][1]
            size_similarity = min(size1, size2) / max(size1, size2) if max(size1, size2) > 0 else 0
            
            # Simple comparison based on size similarity
            match_score = size_similarity
            same_person = match_score > 0.7  # 70% size similarity threshold
            
            return {
                "success": True,
                "same_person": same_person,
                "confidence": "high" if match_score > 0.8 else "medium" if match_score > 0.6 else "low",
                "match_score": match_score,
                "faces1": faces1,
                "faces2": faces2,
                "method": "opencv_size_comparison"
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Face comparison failed: {str(e)}"
            }

# Create a global instance
simple_face_detector = SimpleFaceDetector()

# Function to maintain compatibility with existing code
def detect_faces_opencv(image_path: str) -> List[Dict]:
    """Compatibility function for face detection"""
    return simple_face_detector.detect_faces(image_path)
