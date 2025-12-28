import argparse
from src.deepfake_detector import DeepfakeDetector
import os
import json

def main():
    parser = argparse.ArgumentParser(description="Deepfake detection and face verification program.")
    parser.add_argument("profile_picture_path", help="Path to the profile picture.")
    parser.add_argument("video_path", help="Path to the video file.")
    args = parser.parse_args()

    detector = DeepfakeDetector()
    result = detector.detect(args.profile_picture_path, args.video_path)

    print(f"Deepfake detection and face verification results for {args.video_path}:")
    print(f"  Face verification: {'Match' if result['face_match'] else 'No match'}")
    print(f"  Blinking analysis: {'Blinks are abnormal' if result['blink_analysis'] else 'Blinks are normal'}")
    print(f"  Head pose analysis: {'Head pose is abnormal' if result['head_pose_analysis'] else 'Head pose is normal'}")
    print(f"  Overall deepfake result: {'Deepfake detected' if result['deepfake'] else 'No deepfake detected'}")
    print(f"  Processing time: {result['processing_time']:.2f} seconds")

    # Generate JSON output file in the output directory
    relative_path = os.path.relpath(args.video_path, 'inputs/DeepFake_dataset')
    output_dir = os.path.join('output', os.path.dirname(relative_path))
    os.makedirs(output_dir, exist_ok=True)
    video_filename = os.path.basename(args.video_path)
    json_filename = os.path.splitext(video_filename)[0] + ".json"
    json_path = os.path.join(output_dir, json_filename)

    with open(json_path, 'w') as f:
        json.dump(result, f, indent=4)
    print(f"Detailed results saved to: {json_path}")


if __name__ == "__main__":
    main()
