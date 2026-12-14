| Model | mAP50 | mAP50-95 | F1 ST / OI | Count error ST / OI | False detections per empty trap ST / OI |
|--------------------------|--------|-----------|----------------|--------------|------------------|
| YOLOv8m, 640 px (previous model, local PEST PATROL tools, threshold 0.25) | 0.595 | 0.340 | 0.534 / 0.516 | 2.07 / 1.77 | 2.33 / 0.96 |
| YOLOv8s, whole image 1280 px (2024 recipe) | 0.632 | 0.404 | 0.666 / 0.457 | 0.90 / 1.56 | 1.10 / 0.14 |
| **YOLO26s, tiles (PEST PATROL v2)** | 0.856 | 0.553 | 0.818 / 0.800 | 0.46 / 0.67 | 0.33 / 0.29 |
