# Object Detection System

A real-time object detection application powered by **YOLOv7-tiny** and the **COCO dataset**. It detects objects from a webcam stream, an uploaded image, or a video file and displays labeled bounding boxes with confidence scores.

**Live Demo**: https://github.com/AkhilJain5/Detectify

The project includes:
- A browser-based application that runs object detection locally using **ONNX Runtime Web**.
- A Python/OpenCV notebook for running detection from a webcam.
- The YOLOv7-tiny model, its class labels, and the ONNX model used by the web application.

## Features

- Real-time object detection using a webcam.
- Detection from uploaded images and video files.
- Supports the 80 object categories in the COCO dataset.
- Bounding boxes, class labels, and confidence percentages.
- Adjustable minimum confidence threshold.
- Live list of detected object categories and their counts.
- Optional webcam mirroring.
- In-browser inference: images and video are processed on the user's device and are not uploaded to a server.

## Technology Stack

| Technology | Purpose |
|---|---|
| YOLOv7-tiny | Object detection model |
| OpenCV (DNN) | Runs the model in the Python notebook |
| Python | Notebook-based detection workflow |
| JavaScript, HTML, CSS | Browser application |
| ONNX | Model format used by the browser application |
| ONNX Runtime Web | Runs model inference in the browser |
| Vercel | Static hosting / deployment |

## Project Structure

```text
Object-Detection-System/
├── coco.names                 # COCO class labels
├── detect.ipynb               # Python/OpenCV webcam detection notebook
├── yolov7-tiny.cfg             # Darknet model configuration
├── yolov7-tiny.weights         # YOLOv7-tiny weights
├── public/
│   ├── index.html              # Web application page
│   ├── app.js                  # Model loading, input handling and rendering
│   ├── yolo.js                 # Image preprocessing and detection postprocessing
│   ├── style.css               # Application styles
│   ├── coco.names              # COCO class labels for the web app
│   ├── models/
│   │   └── yolov7-tiny.onnx    # ONNX model
│   └── vendor/
│       └── ort/                # ONNX Runtime Web files
├── tools/
│   └── darknet_to_onnx.py      # Converts Darknet model files to ONNX
├── vercel.json                 # Vercel configuration
└── DEPLOY.md                   # Additional deployment instructions
```

## Run the Web Application Locally

The browser application is a static site and does not require a Node.js build step.

1. Download or clone this repository.
2. Open a terminal in the project directory.
3. Start a local HTTP server:

   ```bash
   cd public
   python -m http.server 8000
   ```

4. Open [http://localhost:8000](http://localhost:8000) in your browser.
5. Wait for the model to load, then choose **Webcam** or **Open file**.

> **Note:** Camera access requires HTTPS or `localhost`. If prompted, allow camera access in your browser. The basic Python HTTP server may run the model with one CPU thread; the Vercel configuration enables the headers required for multi-threaded WebAssembly execution where supported.

## Use the Python Notebook

The notebook uses OpenCV's DNN module to load the Darknet configuration and weights, then captures frames from the webcam.

1. Install the required Python packages:

   ```bash
   pip install opencv-python matplotlib numpy jupyter
   ```

2. Make sure these files are in the notebook's working directory:
   - `detect.ipynb`
   - `yolov7-tiny.cfg`
   - `yolov7-tiny.weights`
   - `coco.names`

3. Open `detect.ipynb` in Jupyter Notebook or JupyterLab and run the cells.

The notebook uses `cv2.VideoCapture(0)` for the default webcam. Change the capture source in the notebook if you want to use a different camera index or a video file.

Press **q** in the OpenCV display window to stop webcam detection.

## Deploy to Vercel

The repository is configured for static deployment on Vercel.

1. Push the project folder to a Git repository.
2. In Vercel, select **Add New → Project** and import the repository.
3. Deploy the project.

The included `vercel.json` sets `public/` as the output directory and configures cross-origin isolation and camera permissions for the browser application.

You can also deploy from the project directory using the Vercel CLI:

```bash
npm install -g vercel
vercel --prod
```

For more deployment notes, see [`DEPLOY.md`](DEPLOY.md).

## Model Conversion (Optional)

The browser application already includes the ONNX model. If you need to regenerate it from the Darknet configuration and weights, install the conversion dependencies:

```bash
pip install torch onnx numpy
```

Then run:

```bash
python tools/darknet_to_onnx.py yolov7-tiny.cfg yolov7-tiny.weights public/models/yolov7-tiny.onnx
```

## Detection Pipeline

1. Capture a frame from the webcam or load an image/video.
2. Resize the frame to the model's **416 × 416** input size.
3. Convert pixel values to the RGB format and normalize them to the **0–1** range.
4. Run inference with YOLOv7-tiny.
5. Filter predictions using the selected confidence threshold (50% by default).
6. Apply non-maximum suppression with an IoU threshold of **0.4** to remove overlapping detections.
7. Draw green bounding boxes, class labels, and confidence scores on the source.

## Notes and Limitations

- Detection quality and speed depend on the input, device hardware, and browser.
- The web application runs inference in the browser using WebAssembly; performance can vary between devices.
- Webcam access depends on browser permissions and a secure context (HTTPS or localhost).
- The default confidence threshold is 50% and can be adjusted in the interface.
- The detector uses the COCO class labels included with the project.

## License

The repository does not specify a project-wide license. Check the licenses and usage terms for the model weights, ONNX Runtime Web files, and other third-party components before redistributing or using the project commercially.
