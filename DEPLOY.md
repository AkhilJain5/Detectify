# Deploying the Object Detection System on Vercel

`detect.ipynb` reads the webcam with OpenCV (`cv2.VideoCapture(0)`) and shows a desktop window,
so it cannot run on a web server. The `public/` folder is a web version that runs the same
YOLOv7-tiny model inside the visitor's browser:

| Notebook (`detect.ipynb`)                          | Web version (`public/`)                              |
|----------------------------------------------------|------------------------------------------------------|
| `yolov7-tiny.cfg` + `.weights` via `cv2.dnn`       | Same network/weights converted to `models/yolov7-tiny.onnx`, run with ONNX Runtime Web |
| `blobFromImage(1/255, 416x416, swapRB)`            | Same preprocessing (`public/yolo.js`)                 |
| confidence > 0.5, `NMSBoxes(..., 0.4)`             | Same filtering and NMS (slider to change confidence)  |
| green boxes + "label xx.xx%"                       | Same drawing                                          |
| webcam or a video file path                        | Webcam, or open any image or video file               |

The converted model was checked against OpenCV: identical detections on test photos
(raw outputs differ by < 0.00002). Nothing is uploaded; Vercel only serves static files.

## Deploy

**From GitHub:** push this folder to a repository, then on vercel.com → **Add New → Project**
→ import it → **Deploy**. `vercel.json` publishes `public/` with no build step and sets the
headers that let the detector use several CPU threads.

**From a terminal:** `npm i -g vercel` then `vercel --prod` in this folder.

The camera only works over HTTPS (`*.vercel.app` is HTTPS) or on `localhost`.

## Test on your computer

```sh
cd public
python -m http.server 8000      # then open http://localhost:8000
```
(This simple server doesn't send the multi-threading headers, so it runs single-threaded and a bit slower.)

## Re-creating the ONNX model

`tools/darknet_to_onnx.py` rebuilds the network from the `.cfg`, loads the `.weights` and exports ONNX:

```sh
pip install torch onnx numpy
python tools/darknet_to_onnx.py yolov7-tiny.cfg yolov7-tiny.weights public/models/yolov7-tiny.onnx
```
