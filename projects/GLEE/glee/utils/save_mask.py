#!/usr/bin/env python3
# Copyright (c) 2024 ByteDance. All Rights Reserved.
"""Labelme 标注导出辅助函数，移植自 vg-40 部署副本（GLEE-main-vg-40-verify）。

服务器上的 save_mask.py 还包含 pycococreator 依赖的多边形导出函数，
本地只用到 labelme 模板，因此仅内置无外部依赖的 get_json_template。
"""


def get_json_template(picname: str = "", height: int = 0, width: int = 0) -> dict:
    coco_output = {
        "version": "0.2.23",
        "imagePath": picname,
        "text": "",
        "flags": {},
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
        "shapes": [],
    }
    coco_output["shapes"].append(
        {
            "label": "label",
            "text": "text",
            "group_id": None,
            "shape_type": "polygon",
            "flags": {},
            "points": "[[x,y],[x,y]]",
        }
    )
    return coco_output
