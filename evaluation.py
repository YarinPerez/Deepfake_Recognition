import pandas as pd
from src.deepfake_detector import DeepfakeDetector
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
import json # Import json module

def evaluate():
    df = pd.read_csv('inputs/DeepFake_dataset/dataset.csv')
    # Convert columns to string to handle missing values
    df['video'] = df['video'].astype(str)
    df['deepfake'] = df['deepfake'].astype(str)
    df['image'] = df['image'].astype(str) # New line for profile picture
    
    detector = DeepfakeDetector()
    results = []

    real_processing_times = []
    fake_processing_times = []
    face_match_results = [] # To store face matching results for evaluation

    for index, row in df.iterrows():
        profile_picture_path = os.path.join('inputs/DeepFake_dataset', row['image'])
        video_path_real = os.path.join('inputs/DeepFake_dataset', row['video'])
        video_path_fake = os.path.join('inputs/DeepFake_dataset', row['deepfake'])

        # Process real video
        if row['video'] != 'nan' and os.path.exists(video_path_real) and os.path.exists(profile_picture_path):
            print(f"Processing real video: {video_path_real}")
            result = detector.detect(profile_picture_path, video_path_real) # Pass profile_picture_path
            result['label'] = 0 # 0 for real deepfake
            result['expected_face_match'] = True # For real videos, we expect a face match
            results.append(result)
            real_processing_times.append(result['processing_time'])
            face_match_results.append({'expected': True, 'actual': result['face_match']})
            
            # Ensure boolean types are native Python booleans before saving to JSON
            result['blink_analysis'] = bool(result['blink_analysis'])
            result['head_pose_analysis'] = bool(result['head_pose_analysis'])
            result['deepfake'] = bool(result['deepfake'])

            # Save JSON output for real video
            relative_path = os.path.relpath(video_path_real, 'inputs/DeepFake_dataset')
            output_dir = os.path.join('output', os.path.dirname(relative_path))
            os.makedirs(output_dir, exist_ok=True)
            video_filename = os.path.basename(video_path_real)
            json_filename = os.path.splitext(video_filename)[0] + ".json"
            json_path = os.path.join(output_dir, json_filename)
            with open(json_path, 'w') as f:
                json.dump(result, f, indent=4)
            print(f"Detailed results saved to: {json_path}")
            print(result)

        # Process fake video
        if row['deepfake'] != 'nan' and os.path.exists(video_path_fake) and os.path.exists(profile_picture_path):
            print(f"Processing fake video: {video_path_fake}")
            result = detector.detect(profile_picture_path, video_path_fake) # Pass profile_picture_path
            result['label'] = 1 # 1 for fake deepfake
            result['expected_face_match'] = True # For fake videos, we still expect a face match to the profile if it's a deepfake of that person
            results.append(result)
            fake_processing_times.append(result['processing_time'])
            face_match_results.append({'expected': True, 'actual': result['face_match']}) # Assuming deepfake is of the same person
            
            # Ensure boolean types are native Python booleans before saving to JSON
            result['blink_analysis'] = bool(result['blink_analysis'])
            result['head_pose_analysis'] = bool(result['head_pose_analysis'])
            result['deepfake'] = bool(result['deepfake'])

            # Save JSON output for fake video
            relative_path = os.path.relpath(video_path_fake, 'inputs/DeepFake_dataset')
            output_dir = os.path.join('output', os.path.dirname(relative_path))
            os.makedirs(output_dir, exist_ok=True)
            video_filename = os.path.basename(video_path_fake)
            json_filename = os.path.splitext(video_filename)[0] + ".json"
            json_path = os.path.join(output_dir, json_filename)
            with open(json_path, 'w') as f:
                json.dump(result, f, indent=4)
            print(f"Detailed results saved to: {json_path}")
            print(result)

    results_df = pd.DataFrame(results)
    y_true = results_df['label']
    y_pred = results_df['deepfake'].astype(int)

    # Calculate metrics for Deepfake Detection
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    print(f"\n--- Deepfake Detection Metrics ---")
    print(f"Accuracy: {accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1-Score: {f1:.3f}")

    # Calculate Face Verification Rate
    correct_face_matches = sum([1 for res in face_match_results if res['expected'] == res['actual']])
    face_verification_rate = correct_face_matches / len(face_match_results) if face_match_results else 0
    print(f"Face Verification Rate: {face_verification_rate:.3f}")


    # Calculate and report average processing times
    print(f"\n--- Runtime Analysis ---")
    if real_processing_times:
        avg_real_time = sum(real_processing_times) / len(real_processing_times)
        print(f"Average processing time for real videos: {avg_real_time:.2f} seconds")
    if fake_processing_times:
        avg_fake_time = sum(fake_processing_times) / len(fake_processing_times)
        print(f"Average processing time for deepfake videos: {avg_fake_time:.2f} seconds")

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix for Deepfake Detection')
    plt.savefig('docs/images/confusion_matrix.png')

    # ROC Curve
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve for Deepfake Detection')
    plt.legend(loc="lower right")
    plt.savefig('docs/images/roc_curve.png')

if __name__ == "__main__":
    evaluate()
