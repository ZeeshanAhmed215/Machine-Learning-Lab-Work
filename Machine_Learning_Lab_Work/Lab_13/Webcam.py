from pathlib import Path
import time
import cv2
from ultralytics import YOLO


def main():
    base_dir = Path(__file__).resolve().parent
    weights_path = base_dir / "best.pt"

    if not weights_path.exists():
        print(f"Error: Could not find 'best.pt' at '{weights_path}'.")
        print("Place your downloaded best.pt inside the Lab_13 folder and run again.")
        return

    model = YOLO(str(weights_path))

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not access webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Webcam classification started. Press 'q' to quit.")
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # Run YOLOv8 classification inference
        results = model(frame, imgsz=224, verbose=False)
        probs = results[0].probs

        top1_idx = int(probs.top1)
        top1_conf = float(probs.top1conf)
        label = model.names[top1_idx]

        # Draw prediction and top-3 probabilities on screen
        cv2.putText(
            frame,
            f"Class: {label} ({top1_conf:.2f})",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 255, 0),
            2,
        )

        top5_indices = probs.top5[:3]
        top5_confs = probs.top5conf[:3]
        y_pos = 70
        for idx, conf in zip(top5_indices, top5_confs):
            cls_name = model.names[int(idx)]
            cv2.putText(
                frame,
                f"  {cls_name}: {float(conf):.2f}",
                (15, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )
            y_pos += 28

        curr_time = time.time()
        fps = 1.0 / max(curr_time - prev_time, 1e-6)
        prev_time = curr_time
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (480, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 0),
            2,
        )

        cv2.imshow("Lab 13 - YOLOv8 Hand Gesture Classification", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()