from ultralytics.models import YOLO
import cv2
import numpy as np

model = YOLO("./models/zone-detector.pt")


def processFrame(url: str):
    frame = cv2.imread(url)
    if frame is None:
        print("No frame found!")
        return
    fullmap = frame.copy()
    frame = cv2.resize(frame, (640,640))
    results = model.predict(frame, imgsz=640, conf=0.4, iou=0.4, verbose=False)
    cropped_frame = frame

    orb = cv2.ORB_create()
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    # fullmap = cv2.imread("./maps/erangel.jpg")
    if fullmap is None:
        print("Fullmap is not found!")
        return

    fullmap = cv2.resize(fullmap, (640,640))
    if results[0].boxes is not None and len(results[0].boxes) > 0:
        for _, box in enumerate(results[0].boxes):  # pyright: ignore
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detected_center = [(x1+x2)/2, (y1+y2)/2]
            conf = float(box.conf[0])
            cv2.rectangle(
                frame, (x1, y1), (x2, y2), (0, 255, 255), 2
            )
            cv2.putText(
                frame,
                f"Kill Feed {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )
            cropped_frame = frame[y1:y2, x1:x2]
            # cropped_frame = cv2.resize(frame, (1024,1024))
            # fullmap = cv2.resize(fullmap, (1024,1024))

            kp1, des1 = orb.detectAndCompute(cropped_frame, None)
            kp2, des2 = orb.detectAndCompute(fullmap, None)
            # print(kp1)

            matches = bf.match(des1, des2)
            src_pts = np.float32([
            kp1[m.queryIdx].pt for m in matches
            ]).reshape(-1,1,2)

            dst_pts = np.float32([
                kp2[m.trainIdx].pt for m in matches
            ]).reshape(-1,1,2)

            H, mask = cv2.findHomography(
                src_pts,
                dst_pts,
                cv2.RANSAC,
                5.0
            )

            zone_pt = np.array([[detected_center]], dtype=np.float32)

            actual = cv2.perspectiveTransform(zone_pt, H)
            print(f"Detected center {detected_center}")
            print(f"Actual center {actual[0][0]}")
            x_actual, y_actual = int(actual[0][0][0]), int(actual[0][0][1])
            cv2.circle(frame, (int(detected_center[0]), int(detected_center[1])), int((x2-x1)/2), (0, 255, 0), 2)
            cv2.circle(fullmap, (x_actual, y_actual), int((x2-x1)/2), (255, 0, 0), 2)
            # cv2.circle(fullmap, (x_actual, y_actual), int((x2-x1)/2), (0, 255, 0), 2)
            # cv2.imshow("Cropped Frame", cropped_frame)
            cv2.imshow("Frame", frame)
            cv2.imshow("Full Map", fullmap)
            if(cv2.waitKey(0) & 0xFF == ord("q")):
                return

    # cv2.imshow("Frame", cropped_frame)
    # if(cv2.waitKey(0) & 0xFF == ord("q")):
    #     return
processFrame("./frames/frame_1_14400.jpg")
