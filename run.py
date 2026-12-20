import cv2
from ultralytics import YOLO

MODEL_PATH = "runs/detect/train/weights/best.engine"
CAMERA_ID = 0
CONF_THRESH = 0.70
IMG_SIZE = 640


def main():
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(CAMERA_ID)

    while True:
        success, frame = cap.read()
        if not success:
            continue

        results = model.predict(
            source=frame,
            conf=CONF_THRESH,
            imgsz=IMG_SIZE,
            device=0,
            verbose=False,
        )
        cv2.imshow("YOLO", results[0].plot())

        if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
