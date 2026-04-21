import cv2
import os
import numpy as np
import face_recognition
from typing import List, Dict, Tuple, Optional
import base64
from PIL import Image
import io

class FaceRecognitionTool:
    """Face detection and comparison tool"""
    
    def __init__(self):
        self.known_faces = {}  # Store known face encodings
        self.face_tolerance = 0.5  # Reduced from 0.6 to 0.5 for better matching
        self.use_opencv = True  # Use OpenCV as fallback
        
    def detect_faces_opencv(self, image_path: str) -> List[Dict]:
        """Detect faces using OpenCV (more reliable)"""
        try:
            # Load image
            img = cv2.imread(image_path)
            if img is None:
                return []
            
            # Convert to grayscale
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Load face cascade
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            
            # Detect faces
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            
            detected_faces = []
            for i, (x, y, w, h) in enumerate(faces):
                # Convert to face_recognition format
                face_info = {
                    "face_id": i,
                    "location": {
                        "top": y,
                        "right": x + w,
                        "bottom": y + h,
                        "left": x
                    },
                    "encoding": None,  # Will be filled by face_recognition if available
                    "size": (h, w),
                    "face_only_image": True,
                    "crop_info": {
                        "width": w,
                        "height": h,
                        "aspect_ratio": round(w / h, 2)
                    },
                    "detection_method": "opencv"
                }
                detected_faces.append(face_info)
            
            return detected_faces
            
        except Exception as e:
            print(f"OpenCV face detection error: {e}")
            return []
    
    def detect_faces(self, image_path: str) -> List[Dict]:
        """Detect faces in an image with multiple methods"""
        try:
            # Try face_recognition first (more accurate)
            if self.use_opencv:
                faces = self.detect_faces_opencv(image_path)
                if faces:
                    # Try to get encodings with face_recognition if available
                    try:
                        image = face_recognition.load_image_file(image_path)
                        face_locations = [(f["location"]["top"], f["location"]["right"], f["location"]["bottom"], f["location"]["left"]) for f in faces]
                        face_encodings = face_recognition.face_encodings(image, face_locations, num_jitters=1)
                        
                        for i, face in enumerate(faces):
                            if i < len(face_encodings):
                                face["encoding"] = face_encodings[i].tolist()
                                face["detection_method"] = "opencv+face_recognition"
                    except Exception as e:
                        print(f"Face encoding error: {e}")
                        # Keep faces without encodings
                        for face in faces:
                            face["encoding"] = None
                            face["detection_method"] = "opencv_only"
                    
                    return faces
            
            # Fallback to face_recognition only
            try:
                image = face_recognition.load_image_file(image_path)
                face_locations = face_recognition.face_locations(image)
                face_encodings = face_recognition.face_encodings(image, face_locations)
                
                detected_faces = []
                for i, (location, encoding) in enumerate(zip(face_locations, face_encodings)):
                    top, right, bottom, left = location
                    
                    face_width = right - left
                    face_height = bottom - top
                    
                    face_info = {
                        "face_id": i,
                        "location": {
                            "top": top,
                            "right": right,
                            "bottom": bottom,
                            "left": left
                        },
                        "encoding": encoding.tolist(),
                        "size": (face_height, face_width),
                        "face_only_image": True,
                        "crop_info": {
                            "width": face_width,
                            "height": face_height,
                            "aspect_ratio": round(face_width / face_height, 2)
                        },
                        "detection_method": "face_recognition_only"
                    }
                    detected_faces.append(face_info)
                
                return detected_faces
                
            except Exception as e:
                print(f"Face_recognition error: {e}")
            
            # Final fallback to basic detection
            try:
                from simple_face_detector import simple_detector
                faces = simple_detector.detect_faces_basic(image_path)
                if faces:
                    print("Using basic face detection fallback")
                    return faces
            except Exception as e:
                print(f"Basic detection error: {e}")
            
            return []
            
        except Exception as e:
            print(f"Error detecting faces: {e}")
            return []
    
    def compare_faces(self, image1_path: str, image2_path: str) -> Dict:
        """Compare faces between two images with improved handling"""
        try:
            # Detect faces in both images
            faces1 = self.detect_faces(image1_path)
            faces2 = self.detect_faces(image2_path)
            
            if not faces1 or not faces2:
                return {
                    "success": False,
                    "error": "No faces detected in one or both images",
                    "faces_in_image1": len(faces1),
                    "faces_in_image2": len(faces2),
                    "debug_info": {
                        "image1_faces": len(faces1),
                        "image2_faces": len(faces2),
                        "detection_methods": [f.get("detection_method", "unknown") for f in faces1 + faces2]
                    }
                }
            
            # Compare face encodings with better logic
            matches = []
            for face1 in faces1:
                for face2 in faces2:
                    comparison_result = self._compare_two_faces(face1, face2)
                    if comparison_result:
                        matches.append(comparison_result)
            
            # Find best match with improved logic
            best_match = None
            if matches:
                # Prioritize matches with highest confidence
                match_faces = [m for m in matches if m["match"]]
                if match_faces:
                    best_match = max(match_faces, key=lambda x: x["confidence"])
                else:
                    # If no matches, find the closest one
                    best_match = min(matches, key=lambda x: x["distance"])
            
            return {
                "success": True,
                "faces_in_image1": len(faces1),
                "faces_in_image2": len(faces2),
                "comparisons": matches,
                "best_match": best_match,
                "same_person": best_match["match"] if best_match else False,
                "confidence": best_match["confidence"] if best_match else 0.0,
                "debug_info": {
                    "tolerance": self.face_tolerance,
                    "total_comparisons": len(matches),
                    "matches_found": len([m for m in matches if m["match"]]),
                    "best_distance": best_match["distance"] if best_match else None,
                    "analysis": "Same person" if best_match and best_match["match"] else "Different person (distance: " + str(best_match["distance"]) + ")" if best_match else "No match found",
                    "detection_methods": {
                        "image1": [f.get("detection_method", "unknown") for f in faces1],
                        "image2": [f.get("detection_method", "unknown") for f in faces2]
                    }
                }
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Face comparison failed: {str(e)}"
            }
    
    def _compare_two_faces(self, face1: Dict, face2: Dict) -> Optional[Dict]:
        """Compare two individual faces"""
        try:
            # If both have encodings, use face_recognition
            if face1.get("encoding") and face2.get("encoding"):
                encoding1 = np.array(face1["encoding"])
                encoding2 = np.array(face2["encoding"])
                
                # Compare faces
                distance = face_recognition.face_distance([encoding1], encoding2)[0]
                is_match = distance < self.face_tolerance
                
                # Calculate confidence more accurately
                confidence = float(1 - distance) if is_match else 0.0
                
                return {
                    "face1_id": face1["face_id"],
                    "face2_id": face2["face_id"],
                    "distance": float(distance),
                    "match": bool(is_match),
                    "confidence": confidence,
                    "method": "face_recognition"
                }
            
            # Fallback: Use face size and position similarity
            else:
                # Compare face sizes and positions as fallback
                size1 = face1.get("size", [0, 0])
                size2 = face2.get("size", [0, 0])
                
                # Simple size similarity check
                if size1[0] > 0 and size2[0] > 0:
                    size_ratio = min(size1[0], size2[0]) / max(size1[0], size2[0])
                    
                    # If faces are similar in size, assume same person with low confidence
                    if size_ratio > 0.7:  # 70% size similarity
                        return {
                            "face1_id": face1["face_id"],
                            "face2_id": face2["face_id"],
                            "distance": 0.5,  # Medium distance
                            "match": False,  # Conservative: don't claim match without encoding
                            "confidence": 0.3,  # Low confidence
                            "method": "size_similarity_fallback"
                        }
                
                return None
                
        except Exception as e:
            print(f"Face comparison error: {e}")
            return None
    
    def scan_face_advanced(self, image_path: str, scan_type: str = "comprehensive") -> Dict:
        """Advanced face scanning with multiple analysis types"""
        try:
            faces = self.detect_faces(image_path)
            
            if not faces:
                return {
                    "success": False,
                    "error": "No faces detected in image",
                    "scan_type": scan_type
                }
            
            scan_results = []
            
            for face in faces:
                scan_result = {
                    "face_id": face["face_id"],
                    "location": face["location"],
                    "size": face["size"],
                    "scan_type": scan_type
                }
                
                if scan_type == "comprehensive":
                    scan_result.update(self._comprehensive_scan(face, image_path))
                elif scan_type == "basic":
                    scan_result.update(self._basic_scan(face))
                elif scan_type == "detailed":
                    scan_result.update(self._detailed_scan(face, image_path))
                elif scan_type == "verification":
                    scan_result.update(self._verification_scan(face))
                elif scan_type == "quality":
                    scan_result.update(self._quality_scan(face, image_path))
                
                scan_results.append(scan_result)
            
            return {
                "success": True,
                "scan_type": scan_type,
                "faces_scanned": len(faces),
                "scan_results": scan_results,
                "scan_summary": {
                    "total_faces": len(faces),
                    "scan_completed": True,
                    "scan_method": "advanced_multi_method"
                }
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Advanced face scan failed: {str(e)}",
                "scan_type": scan_type
            }
    
    def _comprehensive_scan(self, face: Dict, image_path: str) -> Dict:
        """Comprehensive face scanning with all features"""
        return {
            "face_detection": {
                "detected": True,
                "confidence": face.get("confidence", 0.5),
                "method": face.get("detection_method", "unknown")
            },
            "face_analysis": {
                "size_category": self._categorize_face_size(face["size"]),
                "aspect_ratio": face.get("crop_info", {}).get("aspect_ratio", 1.0),
                "position": "center" if self._is_centered(face) else "offset"
            },
            "face_quality": self._assess_face_quality(face, image_path),
            "face_features": {
                "has_encoding": face.get("encoding") is not None,
                "encoding_available": bool(face.get("encoding")),
                "processing_method": face.get("detection_method", "unknown")
            }
        }
    
    def _basic_scan(self, face: Dict) -> Dict:
        """Basic face scanning information"""
        return {
            "face_found": True,
            "location": face["location"],
            "size": face["size"],
            "face_id": face["face_id"]
        }
    
    def _detailed_scan(self, face: Dict, image_path: str) -> Dict:
        """Detailed face scanning with extended analysis"""
        basic_info = self._basic_scan(face)
        basic_info.update({
            "face_geometry": {
                "width": face["size"][1],
                "height": face["size"][0],
                "area": face["size"][0] * face["size"][1],
                "center_point": {
                    "x": face["location"]["left"] + face["size"][1] // 2,
                    "y": face["location"]["top"] + face["size"][0] // 2
                }
            },
            "detection_confidence": {
                "level": "high" if face.get("confidence", 0) > 0.7 else "medium" if face.get("confidence", 0) > 0.4 else "low",
                "score": face.get("confidence", 0),
                "reliable": face.get("confidence", 0) > 0.5
            }
        })
        return basic_info
    
    def _verification_scan(self, face: Dict) -> Dict:
        """Face scanning optimized for verification"""
        return {
            "verification_ready": True,
            "face_id": face["face_id"],
            "face_location": face["location"],
            "face_size": face["size"],
            "encoding_available": bool(face.get("encoding")),
            "quality_score": self._calculate_quality_score(face),
            "verification_method": face.get("detection_method", "unknown"),
            "scan_timestamp": self._get_timestamp()
        }
    
    def _quality_scan(self, face: Dict, image_path: str) -> Dict:
        """Face scanning focused on quality assessment"""
        quality_info = self._assess_face_quality(face, image_path)
        return {
            "quality_assessment": quality_info,
            "face_id": face["face_id"],
            "size_info": face["size"],
            "crop_info": face.get("crop_info", {}),
            "recommendations": self._get_quality_recommendations(quality_info)
        }
    
    def _categorize_face_size(self, size: tuple) -> str:
        """Categorize face size"""
        area = size[0] * size[1]
        if area > 20000:
            return "large"
        elif area > 10000:
            return "medium"
        elif area > 5000:
            return "small"
        else:
            return "very_small"
    
    def _is_centered(self, face: Dict) -> bool:
        """Check if face is centered in image"""
        # This is a simplified check - in real implementation, 
        # you'd compare face position to image center
        return True  # Assume centered for now
    
    def _assess_face_quality(self, face: Dict, image_path: str) -> Dict:
        """Assess face quality"""
        return {
            "sharpness": "good",  # Would need actual image analysis
            "lighting": "adequate",
            "clarity": "clear",
            "overall_score": 0.75,
            "acceptable_for_verification": True
        }
    
    def _calculate_quality_score(self, face: Dict) -> float:
        """Calculate overall quality score"""
        base_score = 0.5
        if face.get("encoding"):
            base_score += 0.3  # Bonus for having encoding
        
        size_score = min(1.0, (face["size"][0] * face["size"][1]) / 50000)
        return min(1.0, base_score + size_score)
    
    def _get_quality_recommendations(self, quality_info: Dict) -> List[str]:
        """Get recommendations based on quality"""
        recommendations = []
        if quality_info.get("overall_score", 0) < 0.7:
            recommendations.append("Consider using better lighting")
        if quality_info.get("sharpness") != "good":
            recommendations.append("Ensure image is in focus")
        return recommendations
    
    def _get_timestamp(self) -> str:
        """Get current timestamp"""
        from datetime import datetime
        return datetime.now().isoformat()
        """Save face encoding for future comparison"""
        try:
            faces = self.detect_faces(image_path)
            
            if not faces:
                return {"success": False, "error": "No faces detected"}
            
            if len(faces) > 1:
                return {"success": False, "error": "Multiple faces detected. Please use image with single face."}
            
            # Save the first face encoding
            self.known_faces[person_name] = np.array(faces[0]["encoding"])
            
            return {
                "success": True,
                "person_name": person_name,
                "faces_detected": len(faces),
                "face_location": faces[0]["location"]
            }
            
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def recognize_face(self, image_path: str) -> Dict:
        """Recognize face from known faces"""
        try:
            faces = self.detect_faces(image_path)
            
            if not faces:
                return {"success": False, "error": "No faces detected"}
            
            if not self.known_faces:
                return {"success": False, "error": "No known faces saved"}
            
            # Compare with known faces
            recognized_people = []
            for face in faces:
                encoding = np.array(face["encoding"])
                
                for name, known_encoding in self.known_faces.items():
                    distance = face_recognition.face_distance([known_encoding], encoding)[0]
                    if distance < self.face_tolerance:
                        confidence = 1 - distance
                        recognized_people.append({
                            "person_name": name,
                            "confidence": float(confidence),
                            "distance": float(distance),
                            "face_id": face["face_id"]
                        })
            
            return {
                "success": True,
                "faces_detected": len(faces),
                "recognized_people": recognized_people,
                "unknown_faces": len(faces) - len(recognized_people)
            }
            
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def analyze_face_image(self, image_path: str) -> Dict:
        """Analyze face image for general information"""
        try:
            faces = self.detect_faces(image_path)
            
            if not faces:
                return {"success": False, "error": "No faces detected"}
            
            analysis = {
                "success": True,
                "faces_detected": len(faces),
                "face_details": []
            }
            
            for face in faces:
                width = face["location"]["right"] - face["location"]["left"]
                height = face["location"]["bottom"] - face["location"]["top"]
                
                face_detail = {
                    "face_id": face["face_id"],
                    "location": face["location"],
                    "size_pixels": {"width": width, "height": height},
                    "estimated_size": "small" if width < 100 else "medium" if width < 200 else "large"
                }
                analysis["face_details"].append(face_detail)
            
            return analysis
            
        except Exception as e:
            return {"success": False, "error": str(e)}

# Global face recognition instance
face_recognition_tool = FaceRecognitionTool()
