import cv2
import numpy as np


MIN_LEMON_AREA = 3000

YELLOW_LOWER = np.array([20, 100, 100])
YELLOW_UPPER = np.array([35, 255, 255])

BAD_SPOT_LOWER = np.array([0, 0, 0])
BAD_SPOT_UPPER = np.array([180, 255, 80])

KERNEL = np.ones((5, 5), np.uint8)


def classify_quality(bad_percentage):
    if bad_percentage > 75:
        return "25% Bad", (0, 0, 255)
    elif bad_percentage > 50:
        return "50% Bad", (0, 165, 255)
    elif bad_percentage > 25:
        return "75% Good", (0, 255, 255)
    return "100% Good", (0, 255, 0)


def detect_lemon(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, YELLOW_LOWER, YELLOW_UPPER)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def calculate_bad_percentage(roi):
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    bad_mask = cv2.inRange(hsv_roi, BAD_SPOT_LOWER, BAD_SPOT_UPPER)
    bad_mask = cv2.morphologyEx(bad_mask, cv2.MORPH_OPEN, KERNEL)
    bad_area = cv2.countNonZero(bad_mask)
    total_area = roi.shape[0] * roi.shape[1]
    return (bad_area / total_area) * 100


def main():
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        contours = detect_lemon(frame)

        if contours:
            lemon = max(contours, key=cv2.contourArea)
            if cv2.contourArea(lemon) > MIN_LEMON_AREA:
                x, y, w, h = cv2.boundingRect(lemon)
                roi = frame[y:y+h, x:x+w]

                bad_percentage = calculate_bad_percentage(roi)
                quality, color = classify_quality(bad_percentage)

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    frame,
                    f"Quality: {quality}",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2
                )

        cv2.imshow("Lemon Quality Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
