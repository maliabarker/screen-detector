Create and activate a Python virtual environment:
- `python3 -m venv venv` will create a virtual environment named `venv`
- `source venv/bin/activate` will then activate your environment

Install dependencies: 
- ```pip install -r requirements.txt```

To use YOLO-World:
- Navigate to [this site](https://docs.ultralytics.com/models/yolo-world/#available-models-supported-tasks-and-operating-modes) and download the YOLOv8s-worldv2 model.
- Save the model .pt file to a new directory (under the `screen-detectors` directory) called `models`
- In the `yolo_world_detect.py` file: 
    - Change the in filepath to your image
    - Change the out filepath to your image save directory
    - Change your queries accordingly
- To run: `python3 yolo_world_detect.py`

To use Owl-Vit:
- In the `owlvit_detect.py` file: 
    - Change the in filepath to your image
    - Change the out filepath to your image save directory
    - Change your queries accordingly
- To run: `python3 owlvit_detect.py`