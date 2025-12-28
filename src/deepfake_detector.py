import cv2
import dlib
import numpy as np
from scipy.spatial import distance as dist
import time

class DeepfakeDetector:
    def __init__(self):
        self.shape_predictor = "models/shape_predictor_68_face_landmarks.dat"
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(self.shape_predictor)
        self.face_recognizer = dlib.face_recognition_model_v1("models/dlib_face_recognition_resnet_model_v1.dat")
        self.EYE_AR_THRESH = 0.25
        self.EYE_AR_CONSEC_FRAMES = 3
        self.FACE_MATCH_THRESHOLD = 0.6 # Lower threshold means more strict matching

    def _calculate_ear(self, eye):
        A = dist.euclidean(eye[1], eye[5])
        B = dist.euclidean(eye[2], eye[4])
        C = dist.euclidean(eye[0], eye[3])
        ear = (A + B) / (2.0 * C)
        return ear

    def _get_face_embedding(self, image_path):
        image = cv2.imread(image_path)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        rects = self.detector(gray, 0)
        
        if len(rects) > 0:
            shape = self.predictor(gray, rects[0])
            face_chip = dlib.get_face_chip(image, shape)
            return np.array(self.face_recognizer.compute_face_descriptor(face_chip))
        return None

    def _verify_face(self, profile_picture_path, video_path):
        profile_image_embedding = self._get_face_embedding(profile_picture_path)
        if profile_image_embedding is None:
            return False, "No face found in profile picture."

        vs = cv2.VideoCapture(video_path)
        
        face_matches = 0
        total_frames_with_faces = 0

        while True:
            grabbed, frame = vs.read()
            if not grabbed:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rects = self.detector(gray, 0)

            if len(rects) > 0:
                total_frames_with_faces += 1
                for rect in rects:
                    shape = self.predictor(gray, rect)
                    face_chip = dlib.get_face_chip(frame, shape)
                    face_embedding = np.array(self.face_recognizer.compute_face_descriptor(face_chip))
                    
                    # Compare faces
                    face_distance = np.linalg.norm(profile_image_embedding - face_embedding)
                    
                    if face_distance < self.FACE_MATCH_THRESHOLD:
                        face_matches += 1
                        break # Only need one match per frame

        vs.release()

        if total_frames_with_faces == 0:
            return False, "No faces found in video for verification."
        
        # Consider it a match if a significant percentage of frames contain a matching face
        match_percentage = (face_matches / total_frames_with_faces) * 100
        return match_percentage > 50, f"Match percentage: {match_percentage:.2f}%"

    def detect(self, profile_picture_path, video_path):
        start_time = time.time()
        
        vs = cv2.VideoCapture(video_path)
        total_blinks = 0
        consecutive_frames = 0
        (lStart, lEnd) = (42, 48)
        (rStart, rEnd) = (36, 42)
        
        rotation_vectors = []

        model_points = np.array([
            (0.0, 0.0, 0.0),             # Nose tip
            (0.0, -330.0, -65.0),        # Chin
            (-225.0, 170.0, -135.0),     # Left eye left corner
            (225.0, 170.0, -135.0),      # Right eye right corne
            (-150.0, -150.0, -125.0),    # Left Mouth corner
            (150.0, -150.0, -125.0)      # Right mouth corner
        ])
        
        # Face verification is done separately as it needs profile picture
        face_match, face_match_details = self._verify_face(profile_picture_path, video_path)

        # Reset video capture for deepfake analysis
        vs.set(cv2.CAP_PROP_POS_FRAMES, 0)

        while True:
            grabbed, frame = vs.read()
            if not grabbed:
                break
            
            size = frame.shape
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rects = self.detector(gray, 0)

            if len(rects) > 0:
                rect = rects[0]
                shape = self.predictor(gray, rect)
                shape_np = np.array([(shape.part(i).x, shape.part(i).y) for i in range(68)])

                # Blinking analysis
                leftEye = shape_np[lStart:lEnd]
                rightEye = shape_np[rStart:rEnd]
                leftEAR = self._calculate_ear(leftEye)
                rightEAR = self._calculate_ear(rightEye)
                ear = (leftEAR + rightEAR) / 2.0
                if ear < self.EYE_AR_THRESH:
                    consecutive_frames += 1
                else:
                    if consecutive_frames >= self.EYE_AR_CONSEC_FRAMES:
                        total_blinks += 1
                    consecutive_frames = 0
                
                # Head pose analysis
                image_points = np.array([
                    (shape.part(30).x, shape.part(30).y),
                    (shape.part(8).x, shape.part(8).y),
                    (shape.part(36).x, shape.part(36).y),
                    (shape.part(45).x, shape.part(45).y),
                    (shape.part(48).x, shape.part(48).y),
                    (shape.part(54).x, shape.part(54).y)
                ], dtype="double")
                focal_length = size[1]
                center = (size[1]/2, size[0]/2)
                camera_matrix = np.array(
                    [[focal_length, 0, center[0]],
                     [0, focal_length, center[1]],
                     [0, 0, 1]], dtype = "double"
                )
                dist_coeffs = np.zeros((4,1))
                (success, rotation_vector, translation_vector) = cv2.solvePnP(model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
                rotation_vectors.append(rotation_vector)

        vs.release()

        blink_analysis_result = total_blinks == 0
        
        head_pose_analysis_result = False
        if len(rotation_vectors) > 1:
            rotation_deltas = np.diff(np.array(rotation_vectors), axis=0)
            delta_magnitudes = np.linalg.norm(rotation_deltas, axis=1)
            head_pose_analysis_result = np.mean(delta_magnitudes) > 10

        gaze_analysis_result = False

        end_time = time.time()
        processing_time = end_time - start_time

        result = {
            "blink_analysis": blink_analysis_result,
            "head_pose_analysis": head_pose_analysis_result,
            "gaze_analysis": gaze_analysis_result,
            "face_match": face_match,
            "face_match_details": face_match_details,
            "deepfake": blink_analysis_result or head_pose_analysis_result,
            "processing_time": processing_time
        }
        return result
