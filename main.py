import cv2
import os
import yt_dlp

from inference_sdk import InferenceHTTPClient

import math


FPS = 60

def get_video_source(url: str):
        """Handle both YouTube URLs and local video files with better error handling"""

        if os.path.exists(url) or not url.startswith(("http://", "https://")):
            if os.path.exists(url):
                print(f" Local video file detected: {url}")
                return url, "file"
            else:
                print(f" Local file not found: {url}")
                return None, None

        print(" YouTube URL detected, analyzing...")

        base_opts: yt_dlp._Params = {
            "quiet": True,
            "no_warnings": True,
            "http_headers": {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
            },
        }

        try:
            info_opts: yt_dlp._Params = base_opts.copy()
            info_opts["format"] = "best"

            with yt_dlp.YoutubeDL(info_opts) as ydl:
                info_dict = ydl.extract_info(url, download=False)

                is_live = info_dict.get("is_live", False)

                print(
                    f" Video type: {' LIVE STREAM' if is_live else ' VOD (recorded)'}"
                )

                if is_live:
                    stream_url = info_dict.get("url", None)
                    if stream_url is None:
                        print(" Could not retrieve live stream URL")
                        return None, None

                    print(" Testing live stream compatibility")
                    test_cap = cv2.VideoCapture(stream_url)
                    if test_cap.isOpened():
                        test_cap.release()
                        print(" Using direct streaming for live video")
                        return stream_url, "stream"
                    else:
                        test_cap.release()
                        print(" Live stream not compatible with OpenCV")
                        return None, None
                else:
                    print(" Attempting to get VOD stream")

                    try:
                        stream_url = info_dict.get("url", None)
                        print(f" Direct stream URL: {stream_url}...")
                        if stream_url:
                            print(" Testing direct VOD stream...")
                            test_cap = cv2.VideoCapture(stream_url)
                            if test_cap.isOpened():
                                fps = test_cap.get(cv2.CAP_PROP_FPS)
                                width = int(test_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                                height = int(test_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                                test_cap.release()

                                if fps > 0 and width > 0 and height > 0:
                                    FPS = math.ceil(fps)
                                    print(
                                        f" Direct VOD streaming works! {width}x{height} @ {math.ceil(fps)}FPS"
                                    )
                                    return stream_url, "stream"
                            else:
                                test_cap.release()
                    except Exception as e:
                        print(
                            " Direct streaming failed, trying download with various formats...",
                            e,
                        )
            return None, None
        except Exception as e:
            print(f" Error processing YouTube URL: {e}")
            return None, None

def stream_and_save_frames(
    id: int,
    video_url: str,
    save_dir: str = "frames",
    start_time: int = 7900,
    end_time: int = 9173,
    save_every: int = 120,
    max_frames: int | None = None
):
    """
    Stream video from a URL and save every `save_every` frame.

    :param video_url: Video stream URL (http / rtsp / file path)
    :param save_dir: Directory to save frames
    :param save_every: Save frame after these many frames
    :param max_frames: Optional limit on total frames processed
    """

    url, stream_type = get_video_source(url=video_url)
    if url is None:
        print("unable to fetch stream url")
        return

    os.makedirs(save_dir, exist_ok=True)

    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        raise RuntimeError("❌ Unable to open video stream")

    frame_count = 0
    saved_count = 0

    cap.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000)


    print("🎥 Streaming started...")

    while start_time + frame_count/FPS < end_time:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Stream ended or failed")
            break

        frame_count += 1

        # Save every Nth frame
        if frame_count % save_every == 0:
            filename = os.path.join(save_dir, f"frame_{id}_{frame_count}.jpg")
            cv2.imwrite(filename, frame)
            saved_count += 1
            print(f"✅ Saved {filename}")

        if max_frames and frame_count >= max_frames:
            break

        # cv2.imshow("frame", frame)
        # if cv2.waitKey(1) & 0xFF == ord("q"):
        #     break

    cap.release()
    print(f"🛑 Streaming stopped. Total frames saved: {saved_count}")



def detect():

    client = InferenceHTTPClient(
        api_url="https://serverless.roboflow.com",
        api_key="LYNV8tWsim0W9pY3YnrS"
    )

    # result = client._run_workflow(
    #     workspace_name="setu-it3tm",
    #     workflow_id="find-player-names",
    #     images={
    #         "image": "./frames/frame_1080.jpg"
    #     },
    # )
    result = client.infer("./frames/frame_1080.jpg", model_id="find-player-names-2")

    print(result)

# detect()

urls = [
        { "url": "https://youtu.be/fyRax3zT3fg", "start_time": 10189, "end_time": 11772, "id": 1 },
        { "url": "https://youtu.be/fyRax3zT3fg", "start_time": 12940, "end_time": 14355, "id": 2 },
        { "url": "https://youtu.be/71cGTDAQbJc", "start_time": 4944, "end_time": 6720, "id": 3 },
        { "url": "https://youtu.be/fyRax3zT3fg", "start_time": 7438, "end_time": 9159, "id": 4 },
        { "url": "https://youtu.be/fyRax3zT3fg", "start_time": 10138, "end_time": 11654, "id": 5 },
]

# for entry in urls:
#     stream_and_save_frames(id=entry["id"], video_url=entry["url"], start_time=entry["start_time"], save_every=60*FPS, end_time=entry["end_time"])
#

stream_and_save_frames(id=1, video_url="https://youtu.be/zKy-6al0tRY", start_time=2494, save_every=60*FPS, end_time=3998, save_dir="bmsd")
