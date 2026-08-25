import cv2

from detector import VehicleDetector


VIDEO_PATH = "/home/nishinoya/Work/traffic/videos/traffic.mp4"
OUTPUT_PATH = "/home/nishinoya/Work/traffic/output/detected.mp4"


detector = VehicleDetector()


cap = cv2.VideoCapture(VIDEO_PATH)


if not cap.isOpened():

    print("Could not open video")

    exit()


width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)


fourcc = cv2.VideoWriter_fourcc(
    *"mp4v"
)

out = cv2.VideoWriter(
    OUTPUT_PATH,
    fourcc,
    fps,
    (width, height)
)


while True:

    ret, frame = cap.read()

    if not ret:
        break


    detections = detector.detect(frame)


    for detection in detections:

        x1, y1, x2, y2 = detection["bbox"]

        label = (
            f'{detection["class"]} '
            f'{detection["confidence"]:.2f}'
        )


        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )


        cv2.putText(
            frame,
            label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )


    out.write(frame)

    cv2.imshow(
        "Traffic AI",
        frame
    )


    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
out.release()

cv2.destroyAllWindows()

print("Detection completed.")