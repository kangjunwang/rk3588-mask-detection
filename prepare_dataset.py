"""
将Kaggle口罩检测数据集（Pascal VOC XML格式）转换为YOLO格式，
并划分为训练集和验证集。
"""

import os
import xml.etree.ElementTree as ET
import shutil
import random

# ============ 配置 ============
SOURCE_DIR = r"D:\kangkang\mask_detection\public datasets\kaggle\archive"
OUTPUT_DIR = r"D:\kangkang\mask_detection\dataset"
TRAIN_RATIO = 0.8  # 80%训练, 20%验证
RANDOM_SEED = 42

# 类别映射: 类别名 -> YOLO类别ID
CLASS_MAP = {
    "with_mask": 0,
    "without_mask": 1,
    "mask_weared_incorrect": 2,
}


def parse_voc_xml(xml_path):
    """解析VOC XML标注文件，返回图片信息和标注列表"""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    filename = root.find("filename").text
    size = root.find("size")
    width = int(size.find("width").text)
    height = int(size.find("height").text)

    objects = []
    for obj in root.findall("object"):
        name = obj.find("name").text
        if name not in CLASS_MAP:
            print(f"  警告: 未知类别 '{name}'，跳过 (文件: {xml_path})")
            continue

        bbox = obj.find("bndbox")
        xmin = float(bbox.find("xmin").text)
        ymin = float(bbox.find("ymin").text)
        xmax = float(bbox.find("xmax").text)
        ymax = float(bbox.find("ymax").text)

        # 转换为YOLO格式: x_center, y_center, w, h (归一化)
        x_center = ((xmin + xmax) / 2.0) / width
        y_center = ((ymin + ymax) / 2.0) / height
        w = (xmax - xmin) / width
        h = (ymax - ymin) / height

        # 裁剪到[0, 1]范围
        x_center = max(0, min(1, x_center))
        y_center = max(0, min(1, y_center))
        w = max(0, min(1, w))
        h = max(0, min(1, h))

        objects.append({
            "class_id": CLASS_MAP[name],
            "x_center": x_center,
            "y_center": y_center,
            "width": w,
            "height": h,
        })

    return filename, objects


def main():
    random.seed(RANDOM_SEED)

    # 收集所有XML文件
    xml_files = sorted([f for f in os.listdir(SOURCE_DIR) if f.endswith(".xml")])
    print(f"找到 {len(xml_files)} 个标注文件")

    # 随机打乱并划分
    random.shuffle(xml_files)
    split_idx = int(len(xml_files) * TRAIN_RATIO)
    train_xmls = xml_files[:split_idx]
    val_xmls = xml_files[split_idx:]
    print(f"训练集: {len(train_xmls)} 张, 验证集: {len(val_xmls)} 张")

    # 创建输出目录
    for split in ["train", "val"]:
        os.makedirs(os.path.join(OUTPUT_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, "labels", split), exist_ok=True)

    # 统计
    class_counts = {name: 0 for name in CLASS_MAP}
    total_objects = 0

    for split_name, xml_list in [("train", train_xmls), ("val", val_xmls)]:
        for xml_file in xml_list:
            xml_path = os.path.join(SOURCE_DIR, xml_file)
            img_filename, objects = parse_voc_xml(xml_path)

            # 复制图片
            img_src = os.path.join(SOURCE_DIR, img_filename)
            img_dst = os.path.join(OUTPUT_DIR, "images", split_name, img_filename)
            if os.path.exists(img_src):
                shutil.copy2(img_src, img_dst)
            else:
                print(f"  警告: 图片不存在 {img_src}")
                continue

            # 写入YOLO格式标签文件
            label_filename = os.path.splitext(img_filename)[0] + ".txt"
            label_path = os.path.join(OUTPUT_DIR, "labels", split_name, label_filename)
            with open(label_path, "w") as f:
                for obj in objects:
                    f.write(f"{obj['class_id']} {obj['x_center']:.6f} {obj['y_center']:.6f} {obj['width']:.6f} {obj['height']:.6f}\n")
                    # 统计
                    for name, cid in CLASS_MAP.items():
                        if cid == obj["class_id"]:
                            class_counts[name] += 1
                    total_objects += 1

    print(f"\n转换完成! 共 {total_objects} 个目标")
    print("各类别数量:")
    for name, count in class_counts.items():
        print(f"  {name}: {count}")
    print(f"\n数据集已保存到: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
