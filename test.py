from ultralytics import YOLO # pyright: ignore
import cv2
import re
from rapidfuzz import fuzz, process
import json
import easyocr
import matplotlib.pyplot as plt

model = YOLO("./models/Map-Area-Detector.pt")
player_model = YOLO("./models/Player-Detector.pt")
reader = easyocr.Reader(["en"], gpu=False)

offset = 50

# data = json.loads("./data.json")
data: dict[str, list[str]] = {}
with open("data.json", "r") as f:
    data = json.load(f)

playersDb = []
def preparePlayerDb():
    for team, players in data.items():
        playersDb.extend(players)

def predict(src: str):
    frame = cv2.imread(src)
    visited: dict[str, bool] = {}
    areas: dict[str, list[int]] = {}

    if frame is not None:
        display_frame = frame.copy()
        results = model.predict(frame)
        if results[0].boxes is not None and len(results[0].boxes) > 0:
            for _, box in enumerate(results[0].boxes):  # pyright: ignore
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                area = model.names[int(box.cls[0])]

                if visited.get(area, False) == False:
                    visited[area] = True
                    areas[area] = [x1, y1, x2, y2]
                    cv2.rectangle(
                        display_frame, (x1, y1), (x2, y2), (0, 255, 255), 2
                    )
                    cv2.putText(
                        display_frame,
                        f"{area} {conf:.2f}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2,
                    )

        # cv2.imshow("frame", display_frame)
        # if cv2.waitKey(0) & 0xFF == ord("q"):
        #     return areas
        return areas, display_frame
    else:
        print("frame is none")
        return areas, None



def normalize_player_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"[^A-Za-z0-9._\-\u2022$@# ]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def best_fuzzy_match(ocr_text, player_names_db):
    """
    Try fuzzy match both with and without spaces.
    Return the best match and its score.
    """
    if not ocr_text:
        return None, 0

    norm_text = normalize_player_text(ocr_text)
    no_space = norm_text.replace(" ", "")

    match_with_space = process.extractOne(
        norm_text, player_names_db, scorer=fuzz.WRatio
    )
    score_space = match_with_space[1] if match_with_space else 0

    match_no_space = process.extractOne(
        no_space, player_names_db, scorer=fuzz.WRatio
    )
    score_no_space = match_no_space[1] if match_no_space else 0

    if not match_with_space or not match_no_space:
        return None, 0

    if score_no_space > score_space:
        return match_no_space[0], score_no_space
    else:
        return match_with_space[0], score_space


def findCenter(x1, y1, x2, y2):
    x = int((x1 + x2) / 2)
    y = int((y1 + y2) / 2)

    return x, y - offset

def findArea(x, y, areas: dict[str, list[int]]):
    probable_regions = []
    for area, [x1, y1, x2, y2] in areas.items():
        if ( (x <= x2) and (x >= x1) and (y <= y2) and (y >= y1) ):
            probable_regions.append(area)

    return probable_regions

def detectPlayer(src: str):
    frame = cv2.imread(src)

    areas, display_frame = predict(src)


    if frame is not None:
        if display_frame is None:
            display_frame = frame.copy()
        results = player_model.predict(frame)
        if results[0].boxes is not None and len(results[0].boxes) > 0:
            for _, box in enumerate(results[0].boxes):  # pyright: ignore
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                player = player_model.names[int(box.cls[0])]

                # cv2.putText(
                #     display_frame,
                #     f"{player} {conf:.2f}",
                #     (x1, y1 - 10),
                #     cv2.FONT_HERSHEY_SIMPLEX,
                #     0.6,
                #     (0, 255, 255),
                #     2,
                # )

                bestMatches = []

                ocr_texts = reader.readtext(frame[y1:y2, x1:x2], detail=0)
                for raw_text in ocr_texts:
                    bestMatch = best_fuzzy_match(raw_text, playersDb)
                    bestMatches.append(bestMatch)

                x, y = findCenter(x1, y1, x2, y2)

                probable_areas = findArea(x, y, areas)

                cv2.circle(
                    display_frame, (x, y), 10, (0, 255, 255), 2
                )

                print(f"raw texts: {ocr_texts}, best-matches: {bestMatches}, probable_areas: {probable_areas}")

        # cv2.imwrite("output.jpg", display_frame)
        cv2.imshow("frame", display_frame)
        if cv2.waitKey(0) & 0xFF == ord("q"):
            return
    else:
        print("frame is none")

preparePlayerDb()
# predict("./frames/frame_1_64800.jpg")
detectPlayer("./frames/frame_1_10800.jpg")
