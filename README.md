# Face Recognition Attendance System

This system uses face recognition to automatically mark attendance of people. It captures video from your webcam, recognizes faces, and maintains an attendance record in a CSV file.

## Features

- Real-time face detection and recognition
- Automatic attendance marking
- Attendance records stored in CSV format
- Support for multiple known faces
- Simple and easy to use interface

## Requirements

- Python 3.7 or higher
- Webcam
- Required Python packages (listed in requirements.txt)

## Installation

1. Clone this repository or download the files
2. Install the required packages:
   ```
   pip install -r requirements.txt
   ```

## Usage

1. Create a directory named `known_faces` in the project folder
2. Add photos of people you want to recognize to the `known_faces` directory
   - Name the files as `person_name.jpg` (e.g., `john_doe.jpg`)
   - Use clear, front-facing photos for best results
   - Supported formats: JPG, JPEG, PNG

3. Run the face recognition system:
   ```
   python face_recognition_system.py
   ```

4. The system will:
   - Open your webcam
   - Detect faces in real-time
   - Recognize known faces
   - Mark attendance automatically
   - Display names on the video feed

5. Press 'q' to quit the application

## Attendance Records

- Attendance is stored in `attendance.csv`
- Each entry contains:
  - Name of the person
  - Date
  - Time of attendance
- Duplicate entries for the same person on the same day are prevented

## Notes

- Make sure you have good lighting for better face recognition
- Keep the camera steady and at a reasonable distance
- The system works best with clear, front-facing photos in the `known_faces` directory 