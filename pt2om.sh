#!/bin/bash
# 示例: ./pt2om.sh yolov8n
atc --framework=5 --input_shape="images:1,3,640,640" --soc_version=Ascend310P3 --model=./weights/$1.onnx --output=./weights/$1

# --input_shape 中的 images 节点，可以通过下面的代码查看
# import onnx
# print([node.name for node in onnx.load('./weights/yolov8n.onnx').graph.input])
