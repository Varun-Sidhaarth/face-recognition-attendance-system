import cv2
import numpy as np
import os
from datetime import datetime
import pandas as pd

class FaceRecognitionSystem:
    def __init__(self):
        self.known_face_encodings = []
        self.known_face_names = []
        self.attendance_file = 'attendance.csv'
        
        # Load face detection model
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Create attendance file if it doesn't exist
        if not os.path.exists(self.attendance_file):
            df = pd.DataFrame(columns=['Name', 'Date', 'Time'])
            df.to_csv(self.attendance_file, index=False)
    
    def load_known_faces(self, faces_dir='known_faces'):
        """Load known faces from the faces directory"""
        if not os.path.exists(faces_dir):
            os.makedirs(faces_dir)
            print(f"Created directory: {faces_dir}")
            print("Please add face images to the 'known_faces' directory")
            return
        
        for filename in os.listdir(faces_dir):
            if filename.endswith(('.jpg', '.jpeg', '.png')):
                # Load image file
                image_path = os.path.join(faces_dir, filename)
                image = cv2.imread(image_path)
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                
                # Detect face
                faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
                if len(faces) > 0:
                    x, y, w, h = faces[0]
                    face_roi = gray[y:y+h, x:x+w]
                    face_roi = cv2.resize(face_roi, (100, 100))
                    self.known_face_encodings.append(face_roi)
                    # Use filename without extension as person's name
                    name = os.path.splitext(filename)[0]
                    self.known_face_names.append(name)
    
    def compare_faces(self, face1, face2):
        """Compare two face images using template matching"""
        face1 = cv2.resize(face1, (100, 100))
        face2 = cv2.resize(face2, (100, 100))
        result = cv2.matchTemplate(face1, face2, cv2.TM_CCOEFF_NORMED)
        return result[0][0]
    
    def mark_attendance(self, name):
        """Mark attendance for a recognized person"""
        now = datetime.now()
        date_string = now.strftime('%Y-%m-%d')
        time_string = now.strftime('%H:%M:%S')
        
        # Check if attendance already marked for today
        df = pd.read_csv(self.attendance_file)
        today_attendance = df[(df['Name'] == name) & (df['Date'] == date_string)]
        
        if today_attendance.empty:
            new_attendance = pd.DataFrame({
                'Name': [name],
                'Date': [date_string],
                'Time': [time_string]
            })
            df = pd.concat([df, new_attendance], ignore_index=True)
            df.to_csv(self.attendance_file, index=False)
            print(f"Marked attendance for {name}")
    
    def start_recognition(self):
        """Start the face recognition system"""
        # Initialize video capture
        video_capture = cv2.VideoCapture(0)
        
        if not video_capture.isOpened():
            print("Error: Could not open video capture device")
            return
        
        print("Face recognition system started. Press 'q' to quit.")
        
        while True:
            # Capture frame-by-frame
            ret, frame = video_capture.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            
            # Process each face found in the frame
            for (x, y, w, h) in faces:
                face_roi = gray[y:y+h, x:x+w]
                
                # Compare with known faces
                best_match = -1
                best_match_name = "Unknown"
                
                for i, known_face in enumerate(self.known_face_encodings):
                    similarity = self.compare_faces(face_roi, known_face)
                    if similarity > 0.6 and similarity > best_match:  # Threshold for recognition
                        best_match = similarity
                        best_match_name = self.known_face_names[i]
                
                if best_match_name != "Unknown":
                    self.mark_attendance(best_match_name)
                
                # Draw rectangle around face
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                
                # Draw name label
                cv2.rectangle(frame, (x, y-35), (x+w, y), (0, 255, 0), cv2.FILLED)
                font = cv2.FONT_HERSHEY_DUPLEX
                cv2.putText(frame, best_match_name, (x+6, y-6), font, 0.6, (255, 255, 255), 1)
            
            # Display the resulting frame
            cv2.imshow('Face Recognition System', frame)
            
            # Break loop on 'q' press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Clean up
        video_capture.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    face_system = FaceRecognitionSystem()
    face_system.load_known_faces()
    face_system.start_recognition() 