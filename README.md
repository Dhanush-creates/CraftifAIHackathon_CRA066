[Screencast from 2026-08-08 15-38-57.webm](https://github.com/user-attachments/assets/cd1c819b-c197-427d-8172-2c5af6fd2acc)


```
+-------------------------------------------------------------------------+
|                        PROJECT AURORA ARCHITECTURE                      |
+-------------------------------------------------------------------------+

  +-------------------+      +-------------------+      +-----------------+
  |  Live Video Feed  | ---> |   Preprocessing   | ---> | Inference Engine|
  |   (720p @ 30fps)  |      | (CLAHE / Gamma)   |      |  (FP16 TensorRT)|
  +-------------------+      +-------------------+      +-----------------+
                                                                 |
                                                                 v
  +-------------------+      +-------------------+      +-----------------+
  | CLI Telemetry     | <--- | Telemetry Stream  | <--- |  Skeletal Key-  |
  | Dashboard Alert   |      |   (JSONL Format)  |      |  point Extraction|
  +-------------------+      +-------------------+      +-----------------+

```


# CraftifAIHackathon_CRA066: Aurora

## 1. What It Does
Aurora is an edge-inferenced Industrial Ergonomics & Hazardous Posture Telemetry Monitor. It processes live 720p@30fps webcam video through an FP16 TensorRT human pose estimation model to extract skeletal keypoints in real-time. It actively monitors joint vectors to prevent workplace musculoskeletal injuries.

## 2. Exact PipeGen Prompt Used
"Fetch from the PipeGen Benchmark Repositories: Pose_Estimation - single-model human pose estimation on images/video/webcam, draws skeletons and keypoints on the output frames. Add a brightness and contrast preprocessing step (CLAHE/gamma correction) before the pose inference model. Output to live display and stream per-frame keypoint results as JSONL."

## 3. What Was Built On Top
We built a real-time Python CLI telemetry dashboard (`cli_app.py`) that hooks into the PipeGen `keypoints.jsonl` output stream. It parses the nested dictionary to extract shoulder and hip vectors, calculates spinal inclination angles dynamically, and triggers color-coded terminal alerts when a hazardous lifting posture (bending at the waist instead of the knees) exceeds a 28.0° threshold.

## 4. Screenshots / Screen Recording
See the demo video link below for the full screen recording showing the PipeGen inference stream alongside the synchronized CLI telemetry dashboard.

## 5. Demo Video Link

https://drive.google.com/file/d/1XCsMUqrIckUxQFWm7S3KoEqxT6cYwDgB/view?usp=drive_link

https://drive.google.com/file/d/1XCsMUqrIckUxQFWm7S3KoEqxT6cYwDgB/view?usp=drive_link


<img width="1920" height="1080" alt="Screenshot from 2026-08-08 16-47-52" src="https://github.com/user-attachments/assets/4041c629-3227-4521-ab7e-d7ae44fce893" />



