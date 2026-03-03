import cv2
import numpy as np
from typing import List
from ais_bench.infer.interface import InferSession


CLASSES = []
with open("./config/classes.txt") as f:
    CLASSES = [line.strip() for line in f.readlines()]
COLORS = np.random.uniform(0, 255, size=(len(CLASSES), 3))

MASK_THRESH = 0.5  # 掩码二值化阈值（过滤低置信度掩码像素）
MASK_MIN_AREA = 15 # 掩码小面积噪声过滤阈值（像素数），可根据需求调整


def mask_process(curr_coeff, proto_flat, box, height, width, length):
    x1, y1, x2, y2 = box

    # 核心: 矩阵乘法生成掩码展平值 (1,32) × (32,25600) = (1,25600)
    # - 矩阵乘法: 32维系数和32个原型通道加权组合
    # - 每个像素有 32 个通道值，系数决定每个通道的贡献
    # - mask_flat 是 25600 个像素的得分
    mask_flat = np.dot(curr_coeff, proto_flat)  # 点积=矩阵乘法，无需额外库

    # Sigmoid 归一化
    # 将值映射到0~1，区分背景(<0.5)/目标(>0.5)，这是掩码生成的概率输出
    mask_flat = 1 / (1 + np.exp(-mask_flat))

    # 恢复空间维度，并进行上采样
    # mark_160: 还原掩码空间分辨率：(1,25600) → (160,160)，此时是低分辨率掩码（特征图大小）
    #
    # 上采样到原始尺寸，用最近邻插值替代双线性，减少边缘数值误差（减少模糊，保持掩码锐利边界）
    # mask_640: 检测图片大小
    # mask: 输入图片预处理成正方形的图片尺寸（带黑边）
    mask_160 = mask_flat.reshape(160, 160)
    mask_640 = cv2.resize(mask_160, (640, 640), interpolation=cv2.INTER_NEAREST)
    mask = cv2.resize(mask_640, (length, length), interpolation=cv2.INTER_NEAREST)

    # 优化2：掩码二值化
    mask = (mask > MASK_THRESH).astype(np.uint8)

    # 核心修复1：按检测框裁剪掩码，框外像素直接置0（彻底消除框外掩码）
    mask_cropped = np.zeros_like(mask)  # 初始化全0掩码
    mask_cropped[y1:y2, x1:x2] = mask[y1:y2, x1:x2]  # 仅保留检测框内的掩码

    # 过滤框内小面积连通域(清除零散噪声)
    # cv2.connectedComponentsWithStats 查找连通域
    # args:
    #     image: 二值图像
    #     connectivity：连通性(4或8)，默认8连通
    #
    # return:
    #     num_labels：检测到的连通区域数量（包括背景）
    #     labels：与原图大小相同的标记图像，每个像素值表示其所属的区域标签（0=背景）
    #     stats：每个区域的统计信息（Nx5矩阵，N=标签数）
    #     centroids：每个区域的质心坐标
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_cropped, connectivity=8)
    # 保留面积大于阈值的连通域，其余置0
    mask_filtered = np.zeros_like(mask_cropped)
    for label in range(1, num_labels):  # 0是背景，从1开始
        if stats[label, cv2.CC_STAT_AREA] >= MASK_MIN_AREA:
            mask_filtered[labels == label] = 1

    # 裁剪掩码到原始图像尺寸（去掉补的黑边）
    mask_final = mask_filtered[0:height, 0:width]

    return mask_final

def draw_mask(image, mask, cls_id, alpha=0.5):
    color = tuple(int(c) for c in COLORS[cls_id])

    # 生成与原图同通道的掩码颜色层
    mask_color = np.zeros_like(image)
    mask_color[mask == 1] = color
    # 掩码与原图融合（半透明），保持原代码的融合逻辑
    image = cv2.addWeighted(mask_color, alpha, image, 1, 0)

    return image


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
    seg_proto = outputs[1]

    # ── 后处理 ────────────────────────────────────────────────────────────
    # 输出转换维度：(1, 116, 8400) -> (8400, 116)，其中 116 是 x,y,w,h + 80 类 + 32
    det_output = det_output.transpose(0, 2, 1).squeeze(0)
    seg_proto = seg_proto.squeeze(0) # (1, 32, 160, 160) -> (32, 160, 160)
    proto_flat = seg_proto.reshape(32, -1) # 展平空间维度 (32, 25600)

    boxes = []
    scores = []
    class_ids = []
    valid_coeffs = []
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

            mask_coefficients = det_output[i, -32:] # mask 系数
            valid_coeffs.append(mask_coefficients)

    nms_boxes = cv2.dnn.NMSBoxes(boxes, scores, conf, iou, 0.5)

    # ── 绘制图像 ──────────────────────────────────────────────────────────
    for i in nms_boxes:
        box = boxes[i] # x1, y1, w, h

        x1 = round(box[0])
        y1 = round(box[1])
        x2 = round(box[0] + box[2])
        y2 = round(box[1] + box[3])

        draw_bounding_box(original_image, class_ids[i], scores[i], x1, y1, x2, y2)

        # (1, 32) 适配矩阵乘法 [N, 32] x [32, 255600] = [N, 25600]
        curr_coeff = valid_coeffs[i].reshape(1, 32)
        mask_final = mask_process(curr_coeff, proto_flat, (x1, y1, x2, y2), height, width, length)
        original_image = draw_mask(original_image, mask_final, class_ids[i])

    return original_image

if __name__ == "__main__":
    weight_path = "./yolov8n.om"
    session = InferSession(device_id=0, model_path=weight_path)

    image = cv2.imread("./bus.jpg")
    draw_image = detector(session, image)
    cv2.imshow("image", draw_image)
    cv2.waitKey(0)
