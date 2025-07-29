# dior2coco.py
# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import os.path as osp
import xml.etree.ElementTree as ET
import os

import numpy as np
import json
from mmengine.fileio import list_from_file
from mmengine.utils import mkdir_or_exist, track_progress

# === DIOR 클래스 정의 ===
DIOR_CLASSES = [
    'airplane', 'airport', 'baseballfield', 'basketballcourt',
    'bridge', 'chimney', 'dam', 'Expressway-Service-area', 'Expressway-toll-station',
    'golffield', 'groundtrackfield', 'harbor', 'overpass', 'ship', 'stadium', 'storagetank',
    'tenniscourt', 'trainstation', 'vehicle', 'windmill'
]


def parse_xml(args, label_ids):
    xml_path, img_path = args
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find('size')
    w = float(size.find('width').text)
    h = float(size.find('height').text)
    bboxes = []
    labels = []
    bboxes_ignore = []
    labels_ignore = []
    for obj in root.findall('object'):
        name = obj.find('name').text
        if name not in label_ids:
            continue
        label = label_ids[name]
        difficult_tag = obj.find('difficult')
        difficult = int(difficult_tag.text) if difficult_tag is not None else 0
        bnd_box = obj.find('bndbox')
        bbox = [
            int(bnd_box.find('xmin').text),
            int(bnd_box.find('ymin').text),
            int(bnd_box.find('xmax').text),
            int(bnd_box.find('ymax').text)
        ]
        if difficult:
            bboxes_ignore.append(bbox)
            labels_ignore.append(label)
        else:
            bboxes.append(bbox)
            labels.append(label)
    if not bboxes:
        bboxes = np.zeros((0, 4))
        labels = np.zeros((0, ))
    else:
        bboxes = np.array(bboxes, ndmin=2) - 1
        labels = np.array(labels)
    if not bboxes_ignore:
        bboxes_ignore = np.zeros((0, 4))
        labels_ignore = np.zeros((0, ))
    else:
        bboxes_ignore = np.array(bboxes_ignore, ndmin=2) - 1
        labels_ignore = np.array(labels_ignore)
    annotation = {
        'filename': osp.basename(img_path),
        'width': w,
        'height': h,
        'ann': {
            'bboxes': bboxes.astype(np.float32),
            'labels': labels.astype(np.int64),
            'bboxes_ignore': bboxes_ignore.astype(np.float32),
            'labels_ignore': labels_ignore.astype(np.int64)
        }
    }
    return annotation


def convert_to_coco(annotations, class_names):
    coco = {
        'images': [],
        'type': 'instances',
        'categories': [],
        'annotations': []
    }
    image_set = set()
    image_id = 0
    annotation_id = 0

    for i, name in enumerate(class_names):
        coco['categories'].append({
            'id': i + 1,
            'name': name,
            'supercategory': 'none'
        })

    for ann in annotations:
        if ann['filename'] in image_set:
            continue
        image_set.add(ann['filename'])

        coco['images'].append({
            'file_name': ann['filename'],
            'height': ann['height'],
            'width': ann['width'],
            'id': image_id
        })

        for bbox, label in zip(ann['ann']['bboxes'], ann['ann']['labels']):
            x1, y1, x2, y2 = bbox.tolist()
            w = x2 - x1
            h = y2 - y1
            coco['annotations'].append({
                'id': annotation_id,
                'image_id': image_id,
                'category_id': int(label),
                'bbox': [x1, y1, w, h],
                'area': w * h,
                'iscrowd': 0,
                'segmentation': [[x1, y1, x1, y2, x2, y2, x2, y1]]
            })
            annotation_id += 1

        image_id += 1

    return coco


def main():
    parser = argparse.ArgumentParser(description='Convert VOC to COCO for DIOR')
    parser.add_argument('devkit_path', help='Root path to dataset')
    parser.add_argument('--out-path', type=str, required=True,
                        help='Output COCO json path')
    parser.add_argument('--img-root', type=str, default='JPEGImages')
    parser.add_argument('--ann-root', type=str, default='Annotations')
    parser.add_argument('--split-file', type=str, required=True,
                        help='Split file (e.g. train.txt)')
    args = parser.parse_args()

    class_names = DIOR_CLASSES
    label_ids = {name: i + 1 for i, name in enumerate(class_names)}

    mkdir_or_exist(osp.dirname(args.out_path))

    split_path = osp.join(args.devkit_path, 'ImageSets/Main', args.split_file)
    if not osp.isfile(split_path):
        print(f"[!] Split file not found: {split_path}")
        return

    image_ids = list_from_file(split_path)
    xml_paths = [osp.join(args.devkit_path, args.ann_root, f"{img_id}.xml") for img_id in image_ids]
    img_paths = [osp.join(args.img_root, f"{img_id}.jpg") for img_id in image_ids]

    annotations = track_progress(lambda p: parse_xml(p, label_ids), list(zip(xml_paths, img_paths)))
    coco_dict = convert_to_coco(annotations, class_names)

    with open(args.out_path, 'w') as f:
        json.dump(coco_dict, f, indent=2)

    print(f"[✓] Saved: {args.out_path}")


if __name__ == '__main__':
    main()
