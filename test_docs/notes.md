# Project Notes

## VisDrone Detector

I trained a YOLOv8s model on the VisDrone dataset for small object detection.
The main challenge was that 60.5% of objects were under 32x32 pixels, so I
trained at imgsz=1280 instead of the default 640 to preserve detail.

I used the AdamW optimizer because the newer Muon optimizer had a bug in
the Ultralytics implementation that crashed training at epoch 1.

## Loss Function Choice

For my earlier diabetic retinopathy classification project using a custom CNN,
I used categorical crossentropy loss because it was a multi-class classification
problem with five severity grades, and the classes were reasonably balanced
after augmentation.
