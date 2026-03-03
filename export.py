import sys
from ultralytics import YOLO

# python export.py pt模型 opset版本 图片
# e.g. python export.py ./yolov8n.pt
# e.g. python export.py ./yolov8n.pt 12
# e.g. python export.py ./yolov8n.pt 12 ./bus.jpg

# 提取参数
model_path = sys.argv[1]
opset = int(sys.argv[2]) if len(sys.argv) >= 3 else None
image_path = sys.argv[3] if len(sys.argv) >= 4 else "./bus.jpg"

model = YOLO(model_path)

if opset:
    model.export(
        format="onnx",
        opset=opset, # ATC 对于高版本的 ONNX 支持性比较差，通常推荐 11/12 版本
    )
else:
    model.export(format="onnx")

onnx_model = YOLO(model_path.replace(".pt", ".onnx"))
results = onnx_model("./bus.jpg")