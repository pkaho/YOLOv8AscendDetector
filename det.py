import cv2
import numpy as np
from typing import List
from ais_bench.infer.interface import InferSession


CLASSES = []
with open("./config/classes.txt") as f:
    CLASSES = [line.strip() for line in f.readlines()]
COLORS = np.random.uniform(0, 255, size=(len(CLASSES), 3))


def draw_bounding_box(image, cls_id, score, x1, y1, x2, y2):
    label = f"{CLASSES[cls_id]} {score:.2f}"
    color = tuple(int(c) for c in COLORS[cls_id])

    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    label_w, label_h = label_size

    label_x = x1
    label_y = y1 - 10 if y1 - 10 > label_h else y1 + 10

    # 文字背景框
    cv2.rectangle(
        image,
        (label_x, label_y - label_h,),
        (label_x + label_w, label_y + label_h,),
        color,
        cv2.FILLED
    )
    # 文字
    cv2.putText(
        image,
        label,
        (label_x, label_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        1,
        cv2.LINE_AA
    )

def detector(session, original_image, conf=0.5, iou=0.5):
    # ── 预处理 ────────────────────────────────────────────────────────────
    height, width = original_image.shape[:2]
    # 变为正方形图像用于推理（保持原图比例，补黑边）
    length = max(height, width)
    image = np.zeros((length, length, 3), np.uint8)
    image[0:height, 0:width] = original_image
    # 缩放因子（推理尺寸 640x640 -> 正方形补边尺寸）
    scale = length / 640

    # 预处理图像：归一化+转RGB+调整尺寸
    blob = cv2.dnn.blobFromImage(image, scalefactor=1.0 / 255, size=(640,640), swapRB=True)

    # ── 推理 ──────────────────────────────────────────────────────────────
    outputs: List[np.ndarray] = session.infer(feeds=[blob], mode="static")
    det_output = outputs[0]

    # ── 后处理 ────────────────────────────────────────────────────────────
    # 输出转换维度：(1, 84, 8400) -> (8400, 84)，其中 84 是 x,y,w,h + 80 类
    det_output = det_output.transpose(0, 2, 1).squeeze(0)

    boxes = []
    scores = []
    class_ids = []
    for i in range(det_output.shape[0]):
        # 每个类别的得分，如果有修改类别数量，这里的 84 要修改成类别数量+4
        classes_scores = det_output[i, 4:84]

        # cv2.minMaxLoc 简化下面两个步骤
        # max_score = np.max(classes_scores)
        # max_class_idx = np.argmax(classes_scores)
        (min_score, max_score, min_class_loc, (x, max_class_idx)) = cv2.minMaxLoc(classes_scores)

        if max_score >= conf:
            # 反序列化，映射回检测图的大小
            cx, cy, w, h = det_output[i, 0], det_output[i, 1], det_output[i, 2], det_output[i, 3]
            x1 = (cx - w / 2) * scale
            y1 = (cy - h / 2) * scale
            w = w * scale
            h = h * scale

            boxes.append([x1, y1, w, h])
            scores.append(max_score)
            class_ids.append(max_class_idx)

    nms_boxes = cv2.dnn.NMSBoxes(boxes, scores, conf, iou, 0.5)

    # ── 绘制图像 ──────────────────────────────────────────────────────────
    for i in nms_boxes:
        box = boxes[i] # x1, y1, w, h

        draw_bounding_box(
            original_image,
            class_ids[i],
            scores[i],
            round(box[0]),
            round(box[1]),
            round(box[0] + box[2]),
            round(box[1] + box[3])
        )

    return original_image

if __name__ == "__main__":
    weight_path = "./yolov8n.om"
    session = InferSession(device_id=0, model_path=weight_path)

    image = cv2.imread("./bus.jpg")
    draw_image = detector(session, image)
    cv2.imshow("image", draw_image)
    cv2.waitKey(0)
