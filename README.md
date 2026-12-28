# Project Cypher

The start of a computer vision project with [YOLOv8](https://docs.ultralytics.com). So far it holds two small checks that the computer is ready for it; the project itself is not written yet.

| File | What it does |
|---|---|
| `app.py` | says whether PyTorch can use the NVIDIA graphics card, and which one it is |
| `backend/test_yolo.py` | loads a YOLO model, finds the objects in a picture and saves the result |
| `yolov8n.pt`, `bus.jpg` | the smallest YOLOv8 model and a test picture, both from Ultralytics |

## Try it

You need Python.

```sh
git clone https://github.com/rafeyshamim/Project-Cypher
cd Project-Cypher
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install ultralytics          # also installs PyTorch, a big download
python app.py
python backend/test_yolo.py --source bus.jpg
```

The picture with the boxes drawn in is saved under `results/`.

`requirements.txt` lists the exact versions of the first setup, with PyTorch for CUDA 12.1. Those builds come from PyTorch's own server:

```sh
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

YOLOv8 and its model file are by Ultralytics, under the AGPL-3.0 license.
