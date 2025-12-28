# Deepfake Recognition

This program is a deepfake detection tool that analyzes a video to determine if it's a deepfake. It simulates a user verification scenario where the program acts as if it received a user verification video. It uses a combination of computer vision techniques to detect common artifacts found in deepfake videos, such as unnatural eye-blinking patterns and inconsistent head movements. The dataset videos contain users looking right, left, up, and down, which can serve as a contextual understanding of the video's purpose, though gaze tracking is not actively used as a deepfake detection method in this implementation.

## Project Structure

```
.
├── main.py
├── evaluation.py
├── requirements.txt
├── models/
│   ├── shape_predictor_68_face_landmarks.dat
│   └── dlib_face_recognition_resnet_model_v1.dat
├── src/
│   └── deepfake_detector.py
├── inputs/
│   └── DeepFake_dataset/
│       ├── Deepfake/
│       ├── RealVideo/
│       ├── pfp/
│       └── dataset.csv
├── output/
│   ├── Deepfake/
│   └── RealVideo/
└── docs/
    ├── PRD.md
    ├── PLANNING.md
    ├── TODO.md
    └── images/
        ├── confusion_matrix.png
        └── roc_curve.png
```

## Dataset Structure

The project utilizes a dataset located in the `inputs/DeepFake_dataset/` directory. This dataset is organized as follows:

```
inputs/
└── DeepFake_dataset/
    ├── Deepfake/         # Contains deepfake video files (.mp4, .mov)
    ├── RealVideo/        # Contains real video files (.mp4, .mov)
    ├── pfp/              # Contains profile picture image files (.jpg, .jpeg)
    └── dataset.csv       # A CSV file mapping IDs to image and video paths
```

### `dataset.csv`

The `dataset.csv` file contains the following columns:

*   **`id`**: A unique identifier for each person/entry.
*   **`image`**: The relative path to the profile picture (`.jpg` or `.jpeg`) for the corresponding `id` within the `pfp/` directory.
*   **`deepfake`**: The relative path to a deepfake video file (`.mp4` or `.mov`) of the person within the `Deepfake/` directory. (Note: Some entries might be empty if no deepfake video is available for that ID).
*   **`video`**: The relative path to a real video file (`.mp4` or `.mov`) of the person within the `RealVideo/` directory. (Note: Some entries might be empty if no real video is available for that ID).

---

## Self-Generated Deepfake Example

To illustrate the concept of deepfakes and the input this program might receive, here's an example of a deepfake video generated using Google Flow, alongside the original profile picture used to create it.

### Original Profile Picture

![Original Profile Picture](inputs/DeepFake_dataset/pfp/0.jpg)

### Generated Deepfake Video

<video src="inputs/DeepFake_dataset/Deepfake/0.mp4" controls muted autoplay loop></video>
(Note: This video is linked as a local file using an HTML `<video>` tag and may not render directly on all Markdown viewers, including GitHub's web interface. It is intended for local viewing after cloning the repository. Ensure your Markdown viewer supports HTML embedding.)
<br>
(For GitHub web interface viewing: [Generated Video on GitHub Assets](https://github.com/AI-RamatGan/Deepfake_Recognition/assets/156947094/e0a0684f-e2c7-4384-a82f-28782a20f922))

---

## Installation

1.  **Create a virtual environment:**
    ```bash
    python -m venv .venv
    ```

2.  **Activate the virtual environment:**
    *   On Windows:
        ```bash
        .venv\Scripts\activate
        ```
    *   On macOS and Linux:
        ```bash
        source .venv/bin/activate
        ```

3.  **Install the dependencies:**
    ```bash
    .venv/bin/uv pip install -r requirements.txt
    ```

4.  **Download the pre-trained dlib shape predictor model:**
    This model is essential for facial landmark detection. Download it using the following commands:
    ```bash
    mkdir models
    curl -L http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2 -o models/shape_predictor_68_face_landmarks.dat.bz2
    bzip2 -d models/shape_predictor_68_face_landmarks.dat.bz2
    ```

5.  **Download the pre-trained dlib face recognition model:**
    This model is essential for face verification. Download it using the following command:
    ```bash
    curl -L http://dlib.net/files/dlib_face_recognition_resnet_model_v1.dat.bz2 -o models/dlib_face_recognition_resnet_model_v1.dat.bz2
    bzip2 -d models/dlib_face_recognition_resnet_model_v1.dat.bz2
    ```

## Usage

To use the program, run the `main.py` script with the path to the profile picture and the video you want to analyze.

```bash
.venv/bin/python main.py /path/to/your/profile_picture.jpg /path/to/your/video.mp4
```

The program will output the results of the analysis to the console, indicating whether the video is likely a deepfake and if the face in the video matches the profile picture. Additionally, a detailed JSON output file containing the analysis results (including blink analysis, head pose analysis, gaze analysis, overall deepfake decision, face match, and processing time) will be generated in the `output` directory, maintaining the subdirectory structure of the input video.

## Evaluation

To evaluate the performance of the model on the entire dataset, you can run the `evaluation.py` script.

```bash
.venv/bin/python evaluation.py
```

This script will process all the videos in the dataset, calculate the performance metrics, and generate the analysis plots in the `docs/images` directory. The individual JSON output files will be generated in the `output` directory, maintaining the subdirectory structure of the original videos.

## Data Analysis

The program was evaluated on a dataset of real and deepfake videos. The following metrics were used to evaluate the performance of the model:

*   **Accuracy (Deepfake Detection):** 0.545
*   **Precision (Deepfake Detection):** 0.667
*   **Recall (Deepfake Detection):** 0.333
*   **F1-Score (Deepfake Detection):** 0.444
*   **Face Verification Rate:** 0.636

### Runtime Analysis

*   Average processing time for real videos: 55.02 seconds
*   Average processing time for deepfake videos: 27.38 seconds

### Confusion Matrix

![Confusion Matrix](docs/images/confusion_matrix.png)

### ROC Curve

![ROC Curve](docs/images/roc_curve.png)

## Results

The deepfake detection model shows a low recall and moderate precision, indicating that while it correctly identifies some deepfakes, it misses many and has a tendency to misclassify real videos. The face verification rate is 0.636, meaning it correctly identified the person in the video against the profile picture in about 63% of the cases.

These results are based on simple heuristics for deepfake detection and face matching. Further improvements could be made by fine-tuning the thresholds, incorporating more advanced features, or integrating more robust deep learning models.

## Outside Sources

*   **dlib:** [http://dlib.net/](http://dlib.net/)
*   **OpenCV:** [https://opencv.org/](https://opencv.org/)
*   **Scikit-learn:** [https://scikit-learn.org/](https://scikit-learn.org/)
*   **Pandas:** [https://pandas.pydata.org/](https://pandas.pydata.org/)
*   **Matplotlib:** [https://matplotlib.org/](https://matplotlib.org/)
*   **Kaggle Deepfake Videos Dataset:** [https://www.kaggle.com/datasets/unidpro/deepfake-videos-dataset](https://www.kaggle.com/datasets/unidpro/deepfake-videos-dataset)
