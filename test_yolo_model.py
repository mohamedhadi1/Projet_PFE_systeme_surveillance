import cv2

from detection_yolo import YOLODetector


def main():
    detector = YOLODetector()
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Could not open webcam with cv2.VideoCapture(0).")
        return

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Could not read frame from webcam.")
                break

            annotated_frame, detections, forbidden_detections = detector.process_frame(frame)

            if forbidden_detections:
                print("Forbidden detections:", forbidden_detections)

            cv2.imshow("YOLO object detection", annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
