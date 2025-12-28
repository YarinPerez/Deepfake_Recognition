# Product Requirements Document (PRD): Deepfake Recognition

## 1. Introduction

This document outlines the requirements for a program that can determine if a video is a deepfake and if the person in the video matches a given profile picture. The program will act as a user verification system.

## 2. Features

*   **Face Verification:** The program will compare the face in a profile picture with the face in a video to determine if they belong to the same person.
*   **Deepfake Detection:** The program will analyze a video to determine if it is a deepfake.
*   **Command-Line Interface (CLI):** The program will be accessible through a CLI that accepts a profile picture image and a video as input.
*   **Output:** The program will output a clear message indicating:
    *   Whether the person in the video matches the profile picture.
    *   Whether the video is a deepfake.

## 3. Data

The program will use the provided dataset located in the `inputs/DeepFake_dataset` directory. This dataset includes:

*   Profile pictures (`pfp` directory).
*   Real videos (`RealVideo` directory).
*   Deepfake videos (`Deepfake` directory).
*   A `dataset.csv` file that maps the relationships between the images and videos.

## 4. Machine Learning Models

### 4.1. Face Verification

For face verification, we will use the **`face_recognition`** library, which is built on top of `dlib`.

*   **Reasoning:** The `face_recognition` library provides a simple and highly accurate API for tasks such as automatically finding faces, locating facial features, and recognizing faces. It simplifies the process of comparing a face in a static image (profile picture) with faces detected in video frames.

### 4.2. Deepfake Detection

For deepfake detection, we will implement a custom solution using **`OpenCV`** and **`dlib`**.

*   **Reasoning:** The field of deepfake detection is rapidly evolving, and there is no single pre-trained model that is both reliable and easy to integrate for this project's scope. Therefore, we will adopt a computer vision-based approach that analyzes specific facial behaviors. This approach offers transparency and avoids reliance on black-box models that may have unpredictable performance.

Our custom deepfake detection will focus on the following:

*   **Eye-Blinking Analysis:** Deepfakes often exhibit unnatural or absent eye-blinking patterns. We will use `dlib`'s facial landmark detection to track the eyes and analyze the frequency and duration of blinks.
*   **Head-Pose Estimation:** Inconsistencies in head movement can be an indicator of a deepfake. We will use `OpenCV` to estimate the head pose throughout the video and look for any unnatural or jerky movements.


## 5. Non-Functional Requirements

*   **Python Environment:** The project will be developed in Python using a `uv` virtual environment.
*   **Dependencies:** All dependencies will be listed in a `requirements.txt` file.
*   **Code Quality:** The code will be modular, with each file not exceeding 150 lines. All Python files will be compiled into bytecode (`.pyc`) before execution.
*   **Documentation:** A comprehensive `README.md` will be provided, including instructions on how to set up and run the program, as well as an analysis of the results. Any outside source, especially for models or algorithms, should be listed in the `README.md`.

## 6. User Flow

1.  The user will run the program from the command line, providing a path to a profile picture and a path to a video.
2.  The program will load the necessary machine learning models.
3.  It will analyze the profile picture and the video.
4.  It will output the results of the face verification and deepfake detection.

## 7. Analysis and Results

The final `README.md` will include a detailed analysis of the program's performance on the provided dataset. This analysis will include:

*   **Performance Metrics:**
    *   **Confusion Matrix:** A table showing the number of True Positives, True Negatives, False Positives, and False Negatives.
    *   **Accuracy:** The overall percentage of correctly classified videos.
    *   **Precision:** The percentage of videos identified as deepfakes that were actually deepfakes.
    *   **Recall (Sensitivity):** The percentage of actual deepfake videos that were correctly identified.
    *   **F1-Score:** The harmonic mean of precision and recall.
    *   **Face Verification Rate:** The percentage of correctly verified faces.

*   **Visualizations:**
    *   **Confusion Matrix Plot:** A graphical representation of the confusion matrix for deepfake detection.
    *   **ROC Curve (Receiver Operating Characteristic):** A plot showing the trade-off between the true positive rate and the false positive rate for deepfake detection. The Area Under the Curve (AUC) will also be calculated.

*   **Runtime Analysis:**
    *   The average time it takes to process a video.

## 8. Out of Scope

*   Training new machine learning models from scratch.
*   A graphical user interface (GUI).
*   Real-time video processing.
*   Gaze Tracking (as a deepfake detection method, the information about the user looking right, left, up, and down will only be mentioned in the README as a context of the video, not as a detection method).
