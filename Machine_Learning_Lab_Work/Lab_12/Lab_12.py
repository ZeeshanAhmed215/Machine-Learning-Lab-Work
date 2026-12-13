import time
import cv2
from ultralytics import YOLO


def main():
    # Load the lightweight YOLOv8 Nano model (downloads automatically on first run)
    model = YOLO("yolov8n.pt")

    # Open default webcam (change 0 to 1 if using an external USB camera)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not access the webcam.")
        return

    # Optional: set camera resolution for faster CPU inference
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Camera started. Press 'q' to quit, 's' to save a screenshot.")
    prev_time = time.time()
    shot_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame from camera.")
            break

        # Run YOLOv8 inference on the current frame (conf=0.5 filters weak detections)
        results = model(frame, stream=True, conf=0.5, verbose=False)

        # Draw bounding boxes, labels, and confidence scores on the frame
        annotated_frame = frame.copy()
        for r in results:
            annotated_frame = r.plot()

        # Calculate and display live FPS
        curr_time = time.time()
        fps = 1.0 / max(curr_time - prev_time, 1e-6)
        prev_time = curr_time

        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.1f}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
        )

        cv2.imshow("Lab 12 - YOLOv8 Real-Time Object Detection", annotated_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            shot_count += 1
            filename = f"lab12_detection_{shot_count}.jpg"
            cv2.imwrite(filename, annotated_frame)
            print(f"Saved snapshot: {filename}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()