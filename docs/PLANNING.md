# Implementation Plan

## 1. Project Management

This project will be managed using the `docs/TODO.md` file as a live checklist. After each step of the implementation is completed, the corresponding item in `docs/TODO.md` will be marked as done. This will ensure that we have a clear and up-to-date record of the project's progress.

## 2. Architecture

The program will be a command-line application with a modular architecture. The core logic will be separated into different modules to ensure maintainability and adherence to the 150-lines-per-file rule.

*   **`main.py`:** The entry point of the application. It will be responsible for:
    *   Parsing command-line arguments (the path to the input profile picture and video).
    *   Instantiating the `DeepfakeDetector` class.
    *   Calling the `detect()` method to perform the deepfake and face verification.
    *   Printing the result to the console in a clear and readable format.
    *   Generating a JSON output file for each processed video in the `output` directory.

*   **`src/deepfake_detector.py`:** This module will contain the `DeepfakeDetector` class, which will encapsulate all the logic for deepfake detection and face verification.
    *   The `__init__()` method will load the necessary models (e.g., dlib's shape predictor and face recognition model).
    *   The `detect()` method will take a profile picture path and a video path as input and return a dictionary containing the detection results, face verification result, and processing time.

*   **`evaluation.py`:** A separate script to evaluate the performance of the `DeepfakeDetector` on the provided dataset. It will not be part of the main application but will be used to generate the analysis for the `README.md`.

## 3. Detailed Implementation Steps

### 3.1. `src/deepfake_detector.py`

The `DeepfakeDetector` class will have the following methods:

*   **`_calculate_ear(eye)`:** A helper function to calculate the Eye Aspect Ratio (EAR).
*   **`_analyze_eye_blinking(video_path)`:** This method will implement the eye-blinking detection logic. It will return a score or a boolean.
*   **`_analyze_head_pose(video_path)`:** This method will implement the head-pose analysis logic. It will return a score or a boolean.
*   **`_verify_face(profile_picture_path, video_path)`:** This method will compare the face in the profile picture with the faces in the video frames. It will return a boolean indicating if the person is the same.
*   **`detect(profile_picture_path, video_path)`:** The main method that orchestrates the detection and verification process by calling the analysis methods and combining their results. This method will also measure the processing time.

### 3.2. Data Flow

1.  The user provides a profile picture path and a video path to `main.py`.
2.  `main.py` instantiates `DeepfakeDetector`.
3.  `main.py` calls the `detect()` method of the `DeepfakeDetector` instance.
4.  The `detect()` method calls the private analysis methods (`_analyze_eye_blinking`, `_analyze_head_pose`, `_verify_face`).
5.  Each analysis method will process the video frame by frame or the profile picture.
6.  The `detect()` method combines the results from the analysis methods into a final decision.
7.  The `detect()` method returns a dictionary with the results and processing time to `main.py`.
8.  `main.py` prints the results to the console.
9.  `main.py` generates a JSON output file containing the analysis results in the `output` directory.

## 4. Error Handling

The program will include error handling for the following scenarios:

*   **File Not Found:** If the input video or profile picture file does not exist.
*   **Invalid File Format:** If the input file is not a valid video or image format.
*   **Face Not Detected:** If a face cannot be detected in the video or profile picture, the program will gracefully handle this and indicate it in the output.

## 5. Combining the Results

The final decision for deepfake detection will be based on a simple heuristic (e.g., if at least one of the two methods flags the video as a deepfake, the program will classify it as a deepfake). The face verification will be a separate boolean result. The exact heuristic will be fine-tuned during the implementation and evaluation phase.

## 6. Runtime Analysis

The `DeepfakeDetector.detect()` method will measure the time taken to process each video. This will be included in the returned results. The `evaluation.py` script will then calculate and report the average processing time for real and deepfake videos.

## 7. Output File Generation

For each video processed by `main.py`, a JSON file will be generated in a new `output` directory at the project root. The file path will maintain the subdirectory structure of the original videos (e.g., `output/Deepfake/video.json`). This JSON file will contain the detailed analysis results, including the `blink_analysis`, `head_pose_analysis`, `gaze_analysis` (which is always false now), the `face_verification` result, the overall `deepfake` decision, and the processing time.
