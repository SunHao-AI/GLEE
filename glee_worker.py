#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ===============================================================================
# @File   : GLEE/glee_worker.py
# @Desc   : GLEE 推理 worker: 供 FastAPI-Hao 插件 (app/services/glee) 通过 sys.path
#           动态导入, 职责与 VLX-Seek 的 vlx_seek_worker.py 对齐——只做"模型加载 +
#           切片推理 + 框还原", 协议转换/labelme 落盘由 FastAPI-Hao 服务层负责.
#
#           用法 (独立冒烟):
#             python glee_worker.py --image demo.jpg \
#                 --config-file custom_config/Stage2_joint_training_CLIPteacher_EVA02L.yaml \
#                 --weights custom_config/model_0454999.pth
# ===============================================================================
"""GLEE 推理 worker.

设计要点:
- 重型依赖 (torch / detectron2 / PIL) 全部延迟到 GLEEWorker._load()/detect() 内部导入,
  使本模块在无 detectron2 的环境下仍可导入纯函数 (切片网格 / NMS) 做单元测试.
- 裁剪策略两种:
  ``quad`` (默认, 与服务端 big_online.py 的 split_into_four 一致): 2x2 四块;
  ``slice`` (本地 main.py 的 CropImage): 滑窗 slice_size/overlap.
  默认取 quad 是为了替换线上 GLEE 在线任务时结果口径不变; 需要更高小目标召回时切 slice.
- 输出为原始类别名 (模型 batch_name_list), 业务类别映射由调用方负责.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, Iterator, List, Sequence, Tuple

__all__ = [
    "GLEEInferConfig",
    "GLEEWorker",
    "iter_tiles",
    "nms_annotations",
    "quad_tiles",
    "xyxy_to_two_point",
]

Box = Tuple[float, float, float, float]


@dataclass
class GLEEInferConfig:
    """推理参数 (与 FastAPI-Hao 插件 argparse 参数一一对应)"""

    config_file: str
    weights: str
    device: str = "cuda"
    score_thresh: float = 0.4
    split_mode: str = "quad"
    slice_size: int = 1024
    overlap: int = 100
    nms_iou: float = 0.5
    # 线上 big_online.py 以 task='vg' 调 mapper: eval 分支据此取 self.category
    # (47 个业务类别) 作为 batch_name_list; 若改传 dataset_name='coco' 会切到
    # 80 类名单, 类别名整体错位。dataset_name 为空时不写入 mapper 入参。
    task: str = "vg"
    dataset_name: str | None = None
    # 线上推理无 autocast (big_dir.inference_context 仅切 eval + no_grad),
    # 默认关掉 AMP 以保持数值口径一致
    use_amp: bool = False


def quad_tiles(width: int, height: int) -> Iterator[Tuple[int, int, int, int]]:
    """2x2 四块裁剪 (与服务端 big_online.split_into_four 一致), 顺序 左上/右上/左下/右下"""
    mid_w, mid_h = width // 2, height // 2
    yield 0, 0, mid_w, mid_h
    yield mid_w, 0, width, mid_h
    yield 0, mid_h, mid_w, height
    yield mid_w, mid_h, width, height


def iter_tiles(
    width: int, height: int, slice_size: int, overlap: int
) -> Iterator[Tuple[int, int, int, int]]:
    """生成滑窗切片框 (x1, y1, x2, y2), 覆盖到图片右/下边界.

    slice_size <= 0 或图片任一边小于切片时返回整图一块, 避免无意义切片.
    """
    if slice_size <= 0 or width <= slice_size or height <= slice_size:
        yield 0, 0, width, height
        return

    stride = max(1, slice_size - max(0, overlap))

    def _starts(total: int) -> List[int]:
        starts = list(range(0, total - slice_size + 1, stride))
        if starts[-1] != total - slice_size:
            starts.append(total - slice_size)
        return starts

    for y1 in _starts(height):
        for x1 in _starts(width):
            yield x1, y1, x1 + slice_size, y1 + slice_size


def _box_iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def nms_annotations(annotations: Sequence[Dict], iou_threshold: float = 0.5) -> List[Dict]:
    """类无关 NMS (与服务端 big_online.py 的 nms_all_annotations 语义一致).

    输入项需含 ``score`` 与 ``points`` = [[x1, y1], [x2, y2]], 返回按分数降序的保留项.
    """
    items = []
    for ann in annotations:
        (x1, y1), (x2, y2) = ann["points"]
        box = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        items.append({"ann": ann, "box": box, "score": float(ann["score"])})
    items.sort(key=lambda it: it["score"], reverse=True)

    keep_idx: List[int] = []
    for i, item in enumerate(items):
        if all(_box_iou(item["box"], items[j]["box"]) <= iou_threshold for j in keep_idx):
            keep_idx.append(i)
    return [items[i]["ann"] for i in keep_idx]


def xyxy_to_two_point(box: Sequence[float], clamp_w: int, clamp_h: int) -> List[List[int]]:
    """xyxy → labelme rectangle 两点对角 (限制在图片范围内)"""
    x1 = int(min(max(0.0, box[0]), max(0, clamp_w - 1)))
    y1 = int(min(max(0.0, box[1]), max(0, clamp_h - 1)))
    x2 = int(min(max(0.0, box[2]), max(0, clamp_w - 1)))
    y2 = int(min(max(0.0, box[3]), max(0, clamp_h - 1)))
    return [[x1, y1], [x2, y2]]


class GLEEWorker:
    """GLEE 模型封装: 加载一次, 多次 detect()"""

    def __init__(self, cfg: GLEEInferConfig):
        self.cfg = cfg
        self.model = None
        self.mapper = None
        self._torch = None
        self._load()

    # ---------- 模型加载 ----------

    def _load(self) -> None:
        # 延迟导入: 本模块无 detectron2 时仍可导入纯函数
        import torch
        from detectron2.checkpoint import DetectionCheckpointer
        from detectron2.config import get_cfg
        from detectron2.engine import DefaultTrainer

        from projects.GLEE.glee.config import add_glee_config
        from projects.GLEE.glee.data.joint_image_dataset_LSJ_mapper import (
            Joint_Image_LSJDatasetMapper,
        )

        cfg = get_cfg()
        add_glee_config(cfg)
        # realpath 解析符号链接后再 merge: fvcore 的 _BASE_ 按配置所在目录解析,
        # custom_config/xxx.yaml 这类软链会让 "../Lite/..." 解到错误的父目录
        cfg.merge_from_file(os.path.realpath(self.cfg.config_file))
        cfg.merge_from_list(["MODEL.WEIGHTS", os.path.realpath(self.cfg.weights)])
        cfg.MODEL.DEVICE = self.cfg.device
        # GLEE.__init__ 读取 cfg.thresh_conf 做 query 级过滤, 须在 build_model 前注入
        cfg.thresh_conf = self.cfg.score_thresh
        cfg.freeze()

        model = DefaultTrainer.build_model(cfg)
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
            cfg.MODEL.WEIGHTS, resume=False
        )
        model.eval()

        self.model = model
        self.mapper = Joint_Image_LSJDatasetMapper(cfg, is_train=False)
        self._torch = torch

    # ---------- 推理 ----------

    def _infer_tile(
        self,
        tile,
        offset_x: int,
        offset_y: int,
        width: int,
        height: int,
        score_thresh: float,
    ) -> List[Dict]:
        torch = self._torch
        dataset_dict = {
            "file_name": tile,
            "task": self.cfg.task,
        }
        # dataset_name 仅在显式配置时写入: GLEE.get_task_name 优先按 dataset_name
        # 解析任务名, 空值写入会破坏线上 task='vg' 的类别口径
        if self.cfg.dataset_name:
            dataset_dict["dataset_name"] = self.cfg.dataset_name
        inputs = self.mapper(dataset_dict)
        use_amp = self.cfg.use_amp and torch.cuda.is_available()
        with torch.inference_mode(), torch.cuda.amp.autocast(enabled=use_amp):
            outputs = self.model([inputs])

        annotations: List[Dict] = []
        output = outputs[0]
        instances = output["instances"]
        if not instances.has("scores"):
            return annotations
        names = output.get("batch_name_list") or []
        boxes = instances.pred_boxes.tensor.cpu().numpy()
        classes = instances.pred_classes.cpu().numpy()
        scores = instances.scores.cpu().numpy()

        for box, cls, score in zip(boxes, classes, scores):
            if float(score) < score_thresh:
                continue
            cls = int(cls)
            if cls >= len(names):
                continue
            x1, y1, x2, y2 = (float(v) for v in box[:4])
            annotations.append(
                {
                    "label": str(names[cls]),
                    # 与 big_online.py 一致: 结果文件里 score 存字符串 (str(float(score)))
                    "score": str(float(score)),
                    "points": xyxy_to_two_point(
                        (x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y),
                        width,
                        height,
                    ),
                    "shape_type": "rectangle",
                }
            )
        return annotations

    def detect(
        self,
        image_path: str,
        *,
        score_thresh: float | None = None,
        split_mode: str | None = None,
        slice_size: int | None = None,
        overlap: int | None = None,
        nms_iou: float | None = None,
    ) -> Dict:
        """整图检测: 返回 {shapes, imageWidth, imageHeight, tileCount}.

        shapes 为原始类别名 (未做业务别名映射), 已按 score_thresh 过滤并做类无关 NMS.
        关键字参数可单次覆盖启动配置, 不修改 self.cfg (并发安全).
        """
        from PIL import Image

        score_thresh = self.cfg.score_thresh if score_thresh is None else score_thresh
        split_mode = self.cfg.split_mode if split_mode is None else split_mode
        slice_size = self.cfg.slice_size if slice_size is None else slice_size
        overlap = self.cfg.overlap if overlap is None else overlap
        nms_iou = self.cfg.nms_iou if nms_iou is None else nms_iou

        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        if split_mode == "quad":
            tiles = quad_tiles(width, height)
        elif split_mode == "slice":
            tiles = iter_tiles(width, height, slice_size, overlap)
        else:
            raise ValueError(f"未知 split_mode: {split_mode!r} (可选 quad/slice)")

        raw: List[Dict] = []
        tile_count = 0
        for x1, y1, x2, y2 in tiles:
            tile_count += 1
            tile = image.crop((x1, y1, x2, y2)) if (x2 - x1, y2 - y1) != (width, height) else image
            raw.extend(self._infer_tile(tile, x1, y1, width, height, score_thresh))

        shapes = nms_annotations(raw, nms_iou) if nms_iou > 0 else raw
        return {
            "shapes": shapes,
            "imageWidth": width,
            "imageHeight": height,
            "tileCount": tile_count,
        }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GLEE worker 冒烟入口")
    parser.add_argument("--image", required=True, help="图片路径")
    parser.add_argument("--config-file", required=True, help="GLEE yaml 配置")
    parser.add_argument("--weights", required=True, help="模型权重")
    parser.add_argument("--device", default="cuda", help="推理设备, 如 cuda / cuda:1 / cpu")
    parser.add_argument("--score-thresh", type=float, default=0.4)
    parser.add_argument(
        "--split-mode",
        default="quad",
        choices=("quad", "slice"),
        help="quad=2x2(线上口径), slice=滑窗",
    )
    parser.add_argument("--slice-size", type=int, default=1024)
    parser.add_argument("--overlap", type=int, default=100)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--output", default="", help="结果 JSON 输出路径, 空则打印摘要")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    worker = GLEEWorker(
        GLEEInferConfig(
            config_file=args.config_file,
            weights=args.weights,
            device=args.device,
            score_thresh=args.score_thresh,
            split_mode=args.split_mode,
            slice_size=args.slice_size,
            overlap=args.overlap,
            nms_iou=args.nms_iou,
        )
    )
    result = worker.detect(args.image)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"saved: {args.output} (shapes={len(result['shapes'])})")
    else:
        print(json.dumps({"tileCount": result["tileCount"], "shapes": len(result["shapes"])}))


if __name__ == "__main__":
    main()
