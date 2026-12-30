# -*- coding: utf-8 -*-
# @Author  : LG

import functools
import os
import traceback

import cv2  # 调整图像饱和度
import imgviz
import numpy as np
import orjson
import requests
import torch
from PIL import Image
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import QThread, pyqtSignal
from skimage.draw.draw import polygon

import ISAT.icons_rc
from ISAT.annotation import Annotation, Object
from ISAT.configs import (CHECKPOINT_PATH, CONFIG_FILE, ISAT_ROOT,
                          SOFTWARE_CONFIG_FILE, CONTOURMode, MAPMode, CONTOURMethod,
                          STATUSMode, ShapeType, load_config, save_config, polydp_epsilon_factor_dict)
from ISAT.segment_any.gpu_resource import GPUResource_Thread, osplatform
from ISAT.segment_any.segment_any import SegAny, SegAnyVideo
from ISAT.ui.MainWindow import Ui_MainWindow
from ISAT.utils.dicom import load_dcm_as_image
from ISAT.widgets.about_dialog import AboutDialog
from ISAT.widgets.annotation_data_tools import AnnotationDataToolsDialog
from ISAT.widgets.annos_dock_widget import AnnosDockWidget
from ISAT.widgets.auto_segment_dialog import AutoSegmentDialog
from ISAT.widgets.canvas import AnnotationScene, AnnotationView
from ISAT.widgets.category_dock_widget import CategoriesDockWidget
from ISAT.widgets.category_edit_dialog import CategoryEditDialog
from ISAT.widgets.category_setting_dialog import CategorySettingDialog
from ISAT.widgets.converter_dialog import ConverterDialog
from ISAT.widgets.obb_converter_dialog import OBBConverterDialog
from ISAT.widgets.files_dock_widget import FilesDockWidget
from ISAT.widgets.info_dock_widget import InfoDockWidget
from ISAT.widgets.text_prompt_dock_widget import TextPromptDockWidget
from ISAT.widgets.visuall_prompt_dock_widget import VisualPromptDockWidget
from ISAT.widgets.model_manager_dialog import ModelManagerDialog
from ISAT.widgets.plugin_manager import PluginManager
from ISAT.widgets.plugin_manager_dialog import PluginManagerDialog
from ISAT.widgets.polygon import OBB, Polygon, PromptPoint
from ISAT.widgets.process_exif_dialog import ProcessExifDialog
from ISAT.widgets.remote_sam_dialog import RemoteSamDialog
from ISAT.widgets.right_button_menu import RightButtonMenu
from ISAT.widgets.setting_dialog import SettingDialog
from ISAT.widgets.shortcut_dialog import ShortcutDialog
from ISAT.widgets.video_to_frames_dialog import Video2FramesDialog


# 选中 OBB 时的状态栏提示（拖动 = 移动，Alt + 拖动 = 旋转）
OBB_HINT_MESSAGE = "OBB: drag to move  ·  Alt + drag to rotate"
OBB_HINT_TIMEOUT_MS = 10000


class QtBoxStyleProgressBar(QtWidgets.QProgressBar):
    # copy from qtbox
    def __init__(self):
        super(QtBoxStyleProgressBar, self).__init__()
        self.setTextVisible(False)
        self.setStyleSheet(
            """
        QProgressBar {
            border: 2px solid #888783;
            border-radius: 5px;
        }

        QProgressBar::chunk {
            background-color: #74d65f;
            border-radius: 2px;
            width: 9px;
            margin: 0.5px;
        }
        """
        )


def calculate_area(points: list) -> float:
    """
    Calculate the area of an array of points.

    Arguments:
        points: Vertices of polygon. [(x1, y1), (x2, y2), ...]

    Returns:
        The area of the polygon.
    """
    area = 0
    num_points = len(points)
    for i in range(num_points):
        p1 = points[i]
        p2 = points[(i + 1) % num_points]
        d = p1[0] * p2[1] - p2[0] * p1[1]
        area += d
    return abs(area) / 2


class SegAnyThread(QThread):
    """
    Thread for encoder of the SAM model.

    Arguments:
        mainwindow (ISAT.widgets.mainwindow.MainWindow): Get attributes and functions from mainwindow.

    Attributes:
        tag (pyqtSignal): Signal.
        results_dict (dict): Dictionary of results. {image_index: {"feature": np.ndarray or tensor, ...}, ...}
        index: Current image index.
    """

    tag = pyqtSignal(int, int, str)

    def __init__(self, mainwindow):
        super(SegAnyThread, self).__init__()
        self.mainwindow = mainwindow
        self.results_dict = {}
        self.index = None

    @torch.no_grad()
    def sam_encoder(self, image: np.ndarray):
        """
        SAM encoder.

        Arguments:
            image : Image to be encoded.
        """
        if self.mainwindow.use_remote_sam:
            return self._sam_encoder_remote(image)
        return self._sam_encoder_local(image)

    def _sam_encoder_remote(self, image: np.ndarray):
        """Encode image via remote SAM server."""
        shape = ",".join(map(str, image.shape))
        dtype = image.dtype.name
        response = requests.post(
            url=f"http://{self.mainwindow.remote_sam_host}:{self.mainwindow.remote_sam_port}/api/encode",
            files={"file": ("", image.tobytes(), "application/octet-stream")},
            data={"dtype": dtype, "shape": shape},
        )

        if response.status_code != 200:
            raise RuntimeError(response.status_code)

        data = orjson.loads(response.content)
        features = data["features"]
        original_size = data["original_size"]
        input_size = data["input_size"]

        dtype = self.mainwindow.segany.model_dtype
        device = self.mainwindow.segany.device

        if self.mainwindow.segany.model_source == "sam_hq":
            features, interm_features = features
            features = torch.tensor(features, dtype=torch.float32, device=device)
            interm_features = [
                torch.tensor(interm_feature, dtype=dtype, device=device)
                for interm_feature in interm_features
            ]
            features = (features, interm_features)
        elif "sam2" in self.mainwindow.segany.model_source:
            image_embed = features["image_embed"]
            high_res_feats = features["high_res_feats"]
            image_embed = torch.tensor(image_embed, dtype=torch.float32, device=device)
            high_res_feats = [
                torch.tensor(high_res_feat, dtype=dtype, device=device)
                for high_res_feat in high_res_feats
            ]
            features["image_embed"] = image_embed
            features["high_res_feats"] = high_res_feats
        else:
            features = torch.tensor(features, dtype=torch.float32, device=device)
        return features, original_size, input_size

    def _sam_encoder_local(self, image: np.ndarray):
        """Encode image via local SAM model."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        with torch.inference_mode(), torch.autocast(
            self.mainwindow.segany.device,
            dtype=self.mainwindow.segany.model_dtype,
            enabled=torch.cuda.is_available(),
        ):
            model_type = self.mainwindow.segany.model_type
            if "sam2" in model_type:
                return self._sam_encoder_local_sam2(image)
            elif "sam3" in model_type:
                return self._sam_encoder_local_sam3(image)
            else:
                return self._sam_encoder_local_sam1(image)

    def _sam_encoder_local_sam2(self, image: np.ndarray):
        """Local encode for SAM2 models."""
        _orig_hw = tuple([image.shape[:2]])
        input_image = self.mainwindow.segany.predictor._transforms(image)
        input_image = input_image[None, ...].to(
            self.mainwindow.segany.predictor.device
        )
        backbone_out = self.mainwindow.segany.predictor.model.forward_image(
            input_image
        )
        _, vision_feats, _, _ = (
            self.mainwindow.segany.predictor.model._prepare_backbone_features(
                backbone_out
            )
        )
        if self.mainwindow.segany.predictor.model.directly_add_no_mem_embed:
            vision_feats[-1] = (
                vision_feats[-1]
                + self.mainwindow.segany.predictor.model.no_mem_embed
            )
        feats = [
            feat.permute(1, 2, 0).view(1, -1, *feat_size)
            for feat, feat_size in zip(
                vision_feats[::-1],
                self.mainwindow.segany.predictor._bb_feat_sizes[::-1],
            )
        ][::-1]
        _features = {
            "image_embed": feats[-1],
            "high_res_feats": tuple(feats[:-1]),
        }
        return _features, _orig_hw, _orig_hw

    def _sam_encoder_local_sam3(self, image: np.ndarray):
        """Local encode for SAM3 models."""
        _features, _orig_hw = self.mainwindow.segany.predictor.encode(image)
        return _features, _orig_hw, _orig_hw

    def _sam_encoder_local_sam1(self, image: np.ndarray):
        """Local encode for SAM1 models."""
        input_image = self.mainwindow.segany.predictor.transform.apply_image(image)
        input_image_torch = torch.as_tensor(
            input_image, device=self.mainwindow.segany.predictor.device
        )
        input_image_torch = input_image_torch.permute(2, 0, 1).contiguous()[
            None, :, :, :
        ]

        original_size = image.shape[:2]
        input_size = tuple(input_image_torch.shape[-2:])

        input_image = self.mainwindow.segany.predictor.model.preprocess(
            input_image_torch
        )
        features = self.mainwindow.segany.predictor.model.image_encoder(
            input_image
        )
        return features, original_size, input_size

    def run(self):
        if self.index is not None:

            # 需要缓存特征的图像索引，可以自行更改缓存策略
            indexs = []
            for i in range(-1, 2):
                cache_index = self.index + i
                if cache_index < 0 or cache_index >= len(self.mainwindow.files_list):
                    continue
                indexs.append(cache_index)

            # 先删除不需要的旧特征
            features_ks = list(self.results_dict.keys())
            for k in features_ks:
                if k not in indexs:
                    try:
                        del self.results_dict[k]
                        self.tag.emit(k, 0, "")  # 删除
                    except:
                        pass

            for index in indexs:
                if index not in self.results_dict:
                    self.tag.emit(index, 2, "")  # 进行

                    image_path = os.path.join(
                        self.mainwindow.image_root, self.mainwindow.files_list[index]
                    )

                    if image_path.lower().endswith(".dcm"):
                        image_data = np.array(
                            load_dcm_as_image(image_path).convert("RGB")
                        )
                    else:
                        image_data = np.array(Image.open(image_path).convert("RGB"))
                    try:
                        features, original_size, input_size = self.sam_encoder(
                            image_data
                        )
                    except Exception as e:
                        self.tag.emit(index, 3, "{}".format(e))  # error
                        continue

                    self.results_dict[index] = {}
                    self.results_dict[index]["features"] = features
                    self.results_dict[index]["original_size"] = original_size
                    self.results_dict[index]["input_size"] = input_size

                    self.tag.emit(index, 1, "")  # 完成

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                else:
                    self.tag.emit(index, 1, "")


class SegAnyVideoThread(QThread):
    """
    Thread for video segmentation of the SAM model.

    Arguments:
        mainwindow (ISAT.widgets.mainwindow.MainWindow): Get attributes and functions from mainwindow.

    Attributes:
        tag (pyqtSignal): Signal.
        start_frame_idx (int): The index of the start frame of the video.
        max_frame_num_to_track (int): The maximum number of frames to track.
    """

    tag = pyqtSignal(
        int, int, bool, bool, str
    )  # current, total, finished, is_error, message

    def __init__(self, mainwindow):
        super(SegAnyVideoThread, self).__init__()
        self.mainwindow = mainwindow
        self.start_frame_idx = 0
        self.max_frame_num_to_track = None

    def run(self):
        print("self.start_frame_idx: ", self.start_frame_idx)
        print("self.max_frame_num_to_track: ", self.max_frame_num_to_track)

        if self.max_frame_num_to_track is not None:
            total = self.max_frame_num_to_track
        else:
            total = len(self.mainwindow.files_list) - self.start_frame_idx + 1

        with torch.inference_mode(), torch.autocast(
            self.mainwindow.segany_video.device,
            dtype=self.mainwindow.segany_video.model_dtype,
            enabled=torch.cuda.is_available(),
        ):

            if not self.mainwindow.use_segment_anything_video:
                self.mainwindow.actionVideo_segment.setEnabled(False)
                self.mainwindow.actionVideo_segment_once.setEnabled(False)
                self.mainwindow.actionVideo_segment_five_times.setEnabled(False)
                return

            if self.mainwindow.segany_video.inference_state == {}:
                self.mainwindow.segany_video.init_state(
                    self.mainwindow.image_root, self.mainwindow.files_list
                )
            self.mainwindow.segany_video.reset_state()

            current_file = self.mainwindow.files_list[self.start_frame_idx]
            current_file_path = os.path.join(self.mainwindow.image_root, current_file)
            current_label_path = os.path.join(
                self.mainwindow.label_root,
                ".".join(current_file.split(".")[:-1]) + ".json",
            )
            current_label = Annotation(current_file_path, current_label_path)

            current_label.load_annotation()

            group_object_dict = {}

            for object in current_label.objects:
                group = int(object.group)
                segmentation = [(int(p[1]), int(p[0])) for p in object.segmentation]
                category = object.category
                is_crowd = object.iscrowd
                layer = object.layer
                note = object.note

                # fill mask
                mask = np.zeros(
                    shape=(current_label.height, current_label.width), dtype=np.uint8
                )
                xs = [x for x, y in segmentation]
                ys = [y for x, y in segmentation]
                rr, cc = polygon(xs, ys, mask.shape)
                mask[rr, cc] = 1

                if group not in group_object_dict:
                    group_object_dict[group] = {}
                    group_object_dict[group]["mask"] = mask
                    group_object_dict[group]["category"] = category
                    group_object_dict[group]["is_crowd"] = is_crowd
                    group_object_dict[group]["layer"] = layer
                    group_object_dict[group]["note"] = note
                else:
                    group_object_dict[group]["mask"] = (
                        group_object_dict[group]["mask"] + mask
                    )

            if len(group_object_dict) < 1:
                self.tag.emit(
                    0, total, True, True, "Please label objects before video segment."
                )
                return
            try:
                for group, object_dict in group_object_dict.items():
                    mask = object_dict["mask"]
                    self.mainwindow.segany_video.add_new_mask(
                        self.start_frame_idx, group, mask
                    )

                for index, (out_frame_idxs, out_obj_ids, out_mask_logits) in enumerate(
                    self.mainwindow.segany_video.predictor.propagate_in_video(
                        self.mainwindow.segany_video.inference_state,
                        start_frame_idx=self.start_frame_idx,
                        max_frame_num_to_track=self.max_frame_num_to_track,
                        reverse=False,
                    )
                ):
                    if index == 0:  # 忽略当前图片
                        continue
                    file = self.mainwindow.files_list[out_frame_idxs]
                    file_path = os.path.join(self.mainwindow.image_root, file)
                    label_path = os.path.join(
                        self.mainwindow.label_root,
                        ".".join(file.split(".")[:-1]) + ".json",
                    )
                    annotation = Annotation(file_path, label_path)

                    objects = []
                    for index_mask, out_obj_id in enumerate(out_obj_ids):

                        mask = out_mask_logits[index_mask]  # [1, h, w]
                        mask = mask > 0
                        mask = mask.cpu().numpy()

                        # mask to polygon
                        contours, hierarchy = self.mainwindow.mask_to_polygon(mask)

                        for contour in contours:
                            if len(contour) < 3:
                                continue

                            segmentation = []
                            xmin, ymin, xmax, ymax = (
                                annotation.width,
                                annotation.height,
                                0,
                                0,
                            )
                            for point in contour:
                                x, y = point[0]
                                x, y = float(x), float(y)
                                xmin = min(x, xmin)
                                ymin = min(x, ymin)
                                xmax = max(y, xmax)
                                ymax = max(y, ymax)

                                segmentation.append((x, y))

                            area = calculate_area(segmentation)
                            # bbox = (xmin, ymin, xmax, ymax)
                            bbox = None
                            obj = Object(
                                category=group_object_dict[out_obj_id]["category"],
                                group=out_obj_id,
                                segmentation=segmentation,
                                area=area,
                                layer=group_object_dict[out_obj_id]["layer"],
                                bbox=bbox,
                                iscrowd=group_object_dict[out_obj_id]["is_crowd"],
                                note=group_object_dict[out_obj_id]["note"],
                            )
                            objects.append(obj)

                    annotation.objects = objects
                    annotation.save_annotation()
                    self.tag.emit(index, total, False, False, "")

                self.tag.emit(index, total, True, False, "")

            except Exception as e:
                self.tag.emit(index, total, True, True, "{}".format(e))


class InitSegAnyThread(QThread):
    """
    Thread for init SAM model.

    Arguments:
        mainwindow (ISAT.widgets.mainwindow.MainWindow): Get attributes and functions from mainwindow.

    Attributes:
        tag (pyqtSignal): Signal.
        model_path: Checkpoint file path.
    """

    tag = pyqtSignal(bool, bool)

    def __init__(self, mainwindow):
        super(InitSegAnyThread, self).__init__()
        self.mainwindow = mainwindow
        self.model_path: str = None

    def run(self):
        sam_tag = False
        sam_video_tag = False
        if self.model_path is not None:
            # 在后台线程中释放旧模型资源，避免主线程阻塞
            # 先保存旧模型引用并立即置空 mainwindow 的引用，防止主线程访问已释放的模型
            old_segany = getattr(self.mainwindow, 'segany', None)
            if old_segany is not None:
                self.mainwindow.segany = None
            old_segany_video = getattr(self.mainwindow, 'segany_video', None)
            if old_segany_video is not None:
                self.mainwindow.segany_video = None

            # 释放旧模型资源（在后台线程执行，不阻塞 UI）
            # 视频模型的 inference_state 可能包含大量帧数据，释放较慢
            if old_segany is not None:
                try:
                    old_segany.release()
                except Exception:
                    pass
            if old_segany_video is not None:
                try:
                    old_segany_video.release()
                except Exception:
                    pass

            # 确保所有 CUDA 操作完成后再释放缓存，释放 GIL 给主线程
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

            try:
                self.mainwindow.segany = SegAny(
                    self.model_path, self.mainwindow.cfg["software"]["use_bfloat16"]
                )
                sam_tag = True
            except Exception as e:
                print("Init SAM Error: ", e)
                self.mainwindow.segany = None
                sam_tag = False
            if self.mainwindow.cfg["software"]["use_video_segmentation"] and ("sam2" in self.model_path or "sam3" in self.model_path):
                try:
                    self.mainwindow.segany_video = SegAnyVideo(
                        self.model_path, self.mainwindow.cfg["software"]["use_bfloat16"]
                    )
                    sam_video_tag = True
                except Exception as e:
                    print("Init SAM2 video Error: ", e)
                    sam_video_tag = False
            else:
                self.mainwindow.segany_video = None

        sam_video_tag = sam_tag and sam_video_tag
        self.tag.emit(sam_tag, sam_video_tag)


class CheckLatestVersionThread(QThread):
    """
    Thread for checking latest version.

    Arguments:
        mainwindow (ISAT.widgets.mainwindow.MainWindow): Get attributes and functions from mainwindow.

    Attributes:
        tag (pyqtSignal): Signal.
    """

    tag = pyqtSignal(bool, str)

    def __init__(self, mainwindow):
        super(CheckLatestVersionThread, self).__init__()
        self.mainwindow = mainwindow

    def run(self):
        try:
            import requests

            from ISAT import __version__

            response = requests.get(f"https://pypi.org/pypi/isat-sam/json", timeout=3)
            latest_version = response.json()["info"]["version"]
            self.tag.emit(__version__ == latest_version, latest_version)
        except Exception as e:
            self.tag.emit(True, "")


class MainWindow(QtWidgets.QMainWindow, Ui_MainWindow):
    """
    The main window of ISAT, also contains most of the core functions.

    Attributes:
        image_root (str): Image root.
        label_root (str): Label root.
        files_list (list): List of images names.
        current_index (int): Current index for current image in files_list.
        current_group (int): Recode the current group. Default is 1.
        config_file (str): Categories config file path. Default is ISAT/isat.yaml.
        software_config_file (str): Software config file path. Default is ISAT/software.yaml.
        saved (bool): The state of whether the annotations are written to disk.
        can_be_annotated (bool): The state of whether the annotation can be annotated. The png image with palette be used for VOC format, these can't be annotated.
        load_finished (bool): The state of whether the image load finished.
        polygons (list): List of polygons. These will be saved to disk as annotations.
        instance_cmap (np.ndarray): The color array. (N, 3), numpy.uint8
        map_mode (MAPMode): The map mode, means the current displayed state in the scene, which include 'LABEL', 'SEMANTIC' and 'INSTANCE'.
        current_label (Annotation): The current annotation.
        use_segment_anything (bool): The state of whether the SAM model can be used.
        use_segment_anything_video (bool): The state of whether the SAM model can be used to video segmentation.
        use_remote_sam (bool): The state of whether the remote sam is being used.
        group_select_mode (bool): The mode of group. Default is 'auto'.
    """

    # Color constants
    COLOR_DEFAULT = "#6F737A"
    COLOR_STATE_SUCCESS = "#00FF00"
    COLOR_STATE_DELETED = "#999999"
    COLOR_STATE_WORKING = "#FFFF00"
    # Mapping from SAM encoder state to display color
    STATE_COLOR_MAP = {
        0: "#999999",   # deleted
        1: "#00FF00",   # success
        2: "#FFFF00",   # working
        3: "#999999",   # error
    }

    def __init__(self):
        super(MainWindow, self).__init__()
        self.setupUi(self)

        # 撤销/重做栈：所有已完成形状的编辑操作统一走这里
        self.undo_stack = QtWidgets.QUndoStack(self)

        self.image_root: str = None
        self.label_root: str = None

        self.files_list: list = []
        self.current_index = None

        self.current_group = 1

        self.config_file = CONFIG_FILE
        self.software_config_file = SOFTWARE_CONFIG_FILE

        self.saved = True
        self._shutdown_done = False

        self.can_be_annotated = True
        self.load_finished = False
        self.polygons: list = []

        self.instance_cmap = imgviz.label_colormap()
        self.map_mode = MAPMode.LABEL
        # 标注目标
        self.current_label: Annotation = None
        self.use_segment_anything = False
        self.use_segment_anything_video = False
        self.use_remote_sam = False
        # 运行时瞬态状态（不写 cfg、不落盘）
        self.remote_sam_host = "127.0.0.1"
        self.remote_sam_port = "8000"
        self.polygon_locked = False

        # 新增 手动/自动 group选择
        self.group_select_mode = "auto"
        self.init_ui()
        self.reload_cfg()

        self.init_connect()
        self.reset_action()

        # sam初始化线程，大模型加载较慢
        self.init_segany_thread = InitSegAnyThread(self)
        self.init_segany_thread.tag.connect(self.init_sam_finish)

        # 检查最新版本
        self.check_latest_version_thread = CheckLatestVersionThread(self)
        self.check_latest_version_thread.tag.connect(self.latest_version_tip)
        self.check_latest_version_thread.start()

        self.plugin_manager.trigger_application_start()

    def init_segment_anything(self, model_path: str = None, checked: bool = True):
        """
        Initialize segment anything model.

        Arguments:
            model_path (str): The path of the checkpoint file.
            checked (bool): If not checked, skip.
        """
        if not checked:
            return

        if model_path is None:
            if self.use_segment_anything:
                model_path = self.segany.checkpoint
            else:
                return

        model_name = os.path.basename(model_path)

        if not self.saved:
            result = QtWidgets.QMessageBox.question(
                self,
                "Warning",
                "Proceed without saved?",
                QtWidgets.QMessageBox.StandardButton.Yes
                | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.No,
            )
            if result == QtWidgets.QMessageBox.StandardButton.No:
                if isinstance(self.sender(), QtWidgets.QAction):
                    self.sender().setChecked(False)
                return

        # 等待sam线程完成
        self.actionSegment_anything_point.setEnabled(False)
        self.actionSegment_anything_box.setEnabled(False)
        try:
            self.seganythread.wait()
            self.seganythread.results_dict.clear()
        except:
            if isinstance(self.sender(), QtWidgets.QAction):
                self.sender().setChecked(False)

        # 注意：模型资源的释放在后台线程 InitSegAnyThread.run() 中执行，
        # 避免在主线程同步释放大量显存（尤其是视频分割后）导致界面卡死

        if model_name == "":
            self.use_segment_anything = False
            self.model_manager_dialog.update_ui()
            return

        if not os.path.exists(model_path):
            QtWidgets.QMessageBox.warning(
                self,
                "Warning",
                "The checkpoint of [Segment anything] not existed. If you want use quick annotate, please download from {}".format(
                    "https://github.com/facebookresearch/segment-anything#model-checkpoints"
                ),
            )
            self.use_segment_anything = False
            self.model_manager_dialog.update_ui()
            return

        # 每次都创建新的线程，避免 QThread 重启带来的潜在问题
        self.init_segany_thread = InitSegAnyThread(self)
        self.init_segany_thread.tag.connect(self.init_sam_finish)
        self.init_segany_thread.model_path = model_path
        self.init_segany_thread.start()
        self.setEnabled(False)

    def init_sam_finish(self, sam_tag: bool, sam_video_tag: bool):
        """
        Triggered when SAM finish is finished. Then start thread of sam encoder and video segmentation.

        .. warning::

            Do not call this function manually

        Arguments:
            sam_tag (bool): The state of whether SAM can be used.
            sam_video_tag (bool): The state of whether video segmentation can be used.
        """
        if self.use_remote_sam:
            sam_video_tag = False

        print(
            "sam_tag:",
            f"\033[32m{sam_tag}\033[0m" if sam_tag else f"\033[31m{sam_tag}\033[0m",
            "sam_video_tag: ",
            (
                f"\033[32m{sam_video_tag}\033[0m"
                if sam_video_tag
                else f"\033[31m{sam_video_tag}\033[0m"
            ),
        )
        self.setEnabled(True)
        if sam_video_tag:
            self.use_segment_anything_video = True
            # init_state() 延迟到视频分割线程中执行，避免在主线程同步加载所有帧导致界面卡顿

            self.segany_video_thread = SegAnyVideoThread(self)
            self.segany_video_thread.tag.connect(self.seg_video_finish)

            # sam2 建议使用bfloat16
            if self.segany_video.model_dtype == torch.float32 and "sam2" in self.segany.model_source and torch.cuda.is_available():
                if self.cfg["software"]["language"] == "zh":
                    QtWidgets.QMessageBox.warning(
                        self,
                        "warning",
                        """建议使用bfloat16模式进行视频分割\n在[设置]界面打开该功能""",
                    )
                else:
                    QtWidgets.QMessageBox.warning(
                        self,
                        "warning",
                        """Suggest Use bfloat16 mode to segment video.\nYou can open it in [Setting].""",
                    )

        else:
            self.segany_video_thread = None
            self.use_segment_anything_video = False
            # torch.cuda.empty_cache() 已在后台线程 InitSegAnyThread.run() 中调用，
            # 此处无需在主线程重复调用，避免 GIL 阻塞 UI

        self.actionVideo_segment.setEnabled(self.use_segment_anything_video)
        self.actionVideo_segment_once.setEnabled(self.use_segment_anything_video)
        self.actionVideo_segment_five_times.setEnabled(self.use_segment_anything_video)

        if sam_tag:
            self.use_segment_anything = True
            if self.use_segment_anything:
                old_gpu_thread = getattr(self, "gpu_resource_thread", None)
                if old_gpu_thread is not None:
                    old_gpu_thread.stop()
                if self.segany.device != "cpu":
                    self.gpu_resource_thread = GPUResource_Thread()
                    self.gpu_resource_thread.message.connect(
                        self.labelGPUResource.setText
                    )
                    self.gpu_resource_thread.start()
                else:
                    self.gpu_resource_thread = None
                    self.labelGPUResource.setText("cpu")
            else:
                self.labelGPUResource.setText("segment anything unused.")
            tooltip = "model: {}".format(os.path.split(self.segany.checkpoint)[-1])
            tooltip += "\ndtype: {}".format(self.segany.model_dtype)
            tooltip += "\ntorch: {}".format(torch.__version__)
            if self.segany.device == "cuda":
                try:
                    tooltip += "\ncuda : {}".format(torch.version.cuda)
                except:
                    pass
            self.labelGPUResource.setToolTip(tooltip)

            self.seganythread = SegAnyThread(self)
            self.seganythread.tag.connect(self.sam_encoder_finish)
            self.seganythread.start()

            if self.current_index is not None:
                self.show_image(self.current_index)

            checkpoint_name = os.path.split(self.segany.checkpoint)[-1]
            self.statusbar.showMessage(
                "Use the checkpoint named {}.".format(checkpoint_name), 3000
            )

            # 非sam3时，隐藏text prompt 与 visual prompt窗口
            is_sam3_model = self.segany.model_source == "sam3"
            self.text_prompt_dock.setVisible(is_sam3_model)
            self.visual_prompt_dock.setVisible(is_sam3_model)

        else:
            self.use_segment_anything = False

        self.model_manager_dialog.update_ui()

    def sam_encoder_finish(self, index: int, state: int, message: str):
        """
        Triggered when sam encoder is finished.

        .. warning::

            Do not call this function manually

        Arguments:
            index (int): The index of image.
            state (int): The state of sam encoder result. 0 - delete; 1 - success; 2 - working; 3 - error.
            message (str): Error message.
        """
        color = self.STATE_COLOR_MAP.get(state, self.COLOR_STATE_DELETED)

        if state == 3 and index == self.current_index:
            QtWidgets.QMessageBox.warning(
                self,
                "warning",
                "SAM not support the image: {}\nError: {}".format(
                    self.files_list[index], message
                ),
            )

        # Update file dock state indicators
        state_labels = {
            self.current_index: self.files_dock_widget.label_current_state,
            self.current_index - 1: self.files_dock_widget.label_prev_state,
            self.current_index + 1: self.files_dock_widget.label_next_state,
        }
        if index in state_labels:
            state_labels[index].setStyleSheet(
                "background-color: {};".format(color)
            )

        # item = self.files_dock_widget.listWidget.item(index)
        # widget = self.files_dock_widget.listWidget.itemWidget(item)
        # if widget is not None:
        #     state_color = widget.findChild(QtWidgets.QLabel, 'state_color')
        #     state_color.setStyleSheet("background-color: {};".format(color))

        if state == 1:  # 识别完
            # 如果当前图片刚识别完，需刷新segany状态
            if self.current_index == index:
                self.SeganyEnabled()
                self.plugin_manager.trigger_after_sam_encode_finished(index)

    def SeganyEnabled(self):
        """If current image has cached feature map by SAM encoder thread, enable semi-automatic annotation."""
        if not self.use_segment_anything:
            self.actionSegment_anything_point.setEnabled(False)
            self.actionSegment_anything_box.setEnabled(False)
            return

        if self.segany is None:
            self.actionSegment_anything_point.setEnabled(False)
            self.actionSegment_anything_box.setEnabled(False)
            return

        results = self.seganythread.results_dict.get(self.current_index, {})
        features = results.get("features", None)
        original_size = results.get("original_size", None)
        input_size = results.get("input_size", None)

        if (
            features is not None
            and original_size is not None
            and input_size is not None
        ):
            if self.segany.model_source == "sam_hq":
                features, interm_features = features
                self.segany.predictor.interm_features = interm_features
            self.segany.predictor.features = features
            self.segany.predictor.original_size = original_size
            self.segany.predictor.input_size = input_size
            self.segany.predictor.is_image_set = True
            # sam2
            self.segany.predictor._orig_hw = list(original_size)
            self.segany.predictor._features = features
            self.segany.predictor._is_image_set = True

            if self.segany.model_source == "sam3":
                self.segany.predictor.model.inst_interactive_predictor._is_image_set = True
                self.segany.predictor.model.inst_interactive_predictor._orig_hw = [original_size]
                self.segany.predictor.model.inst_interactive_predictor._features = features

            self.actionSegment_anything_point.setEnabled(True)
            self.actionSegment_anything_box.setEnabled(True)
        else:
            self.segany.predictor.reset_image()
            self.actionSegment_anything_point.setEnabled(False)
            self.actionSegment_anything_box.setEnabled(False)

    def seg_video_start(self, max_frame_num_to_track: int = None):
        """
        Start video segmentation.

        Arguments:
            max_frame_num_to_track (int): The maximum number of frames to track. Default: None, all frames.
        """
        if self.current_index == None:
            return

        if not self.saved:
            QtWidgets.QMessageBox.warning(
                self, "Warning", "Current annotation has not been saved!"
            )
            return

        self.setEnabled(False)
        self.statusbar_change_status(is_message=False)
        self.segany_video_thread.start_frame_idx = self.current_index
        self.segany_video_thread.max_frame_num_to_track = max_frame_num_to_track
        self.segany_video_thread.start()

    def seg_video_finish(
        self, current: int, total: int, finished: bool, is_error: bool, message: str
    ):
        """
        Triggered when video segmentation finished.

        .. warning::

            Do not call this function manually

        Arguments:
            current (int): The index of current frame to segmentation.
            total (int): The total number of frames.
            finished (bool): The state of whether current frame is finished.
            is_error (bool): The state of whether current frame error.
            message (str): Error message.current, total, finished, is_error, message. int, int, bool, bool, str
        """
        if is_error:
            QtWidgets.QMessageBox.warning(self, "warning", message)

        self.progressbar.setMaximum(total)
        self.progressbar.setValue(current)
        if finished:
            self.statusbar_change_status(is_message=True)
            self.progressbar.setValue(0)
            self.setEnabled(True)

    def predict_current_image_with_text_prompt(self, prompt: str = None):
        if not prompt:
            return
        if self.current_index is None:
            return
        if (not self.use_segment_anything) or self.segany.model_source != "sam3":
            print("Only SAM3 is supported!")
            return

        file_path = os.path.join(self.image_root, self.files_list[self.current_index])
        image = Image.open(file_path).convert("RGB")
        masks, scores = self.segany.predictor.predict_with_text_prompt(image, prompt)
        return self._process_sam_masks(masks, scores, prompt)

    def predict_current_image_with_visual_prompt(
        self, visual_category: str, boxes: list, labels: list
    ):
        if len(boxes) != len(labels):
            return
        if self.current_index is None:
            return
        if (not self.use_segment_anything) or self.segany.model_source != "sam3":
            print("Only SAM3 is supported!")
            return

        file_path = os.path.join(self.image_root, self.files_list[self.current_index])
        image = Image.open(file_path).convert("RGB")
        masks, scores = self.segany.predictor.predict_with_visual_prompt(
            image, boxes, labels
        )
        return self._process_sam_masks(masks, scores, visual_category)

    def mask_to_polygon(self, mask:np.ndarray):
        mask = mask.astype("uint8") * 255
        h, w = mask.shape[-2:]
        mask = mask.reshape(h, w)

        if self.scene.contour_method == CONTOURMethod.SIMPLE:
            contour_method = cv2.CHAIN_APPROX_SIMPLE
        elif self.scene.contour_method == CONTOURMethod.TC89_KCOS:
            contour_method = cv2.CHAIN_APPROX_TC89_KCOS
        elif self.scene.contour_method == CONTOURMethod.NONE:
            contour_method = cv2.CHAIN_APPROX_NONE
        else:
            contour_method = cv2.CHAIN_APPROX_SIMPLE

        if self.scene.contour_mode == CONTOURMode.SAVE_ALL:
            # 当保留所有轮廓时，检测所有轮廓，并建立二层等级关系
            contours, hierarchy = cv2.findContours(
                mask, cv2.RETR_CCOMP, contour_method
            )
        else:
            # 当只保留外轮廓或单个mask时，只检测外轮廓
            contours, hierarchy = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, contour_method
            )

        if contours and (self.scene.contour_mode == CONTOURMode.SAVE_MAX_ONLY):
            largest_contour = max(
                contours, key=cv2.contourArea
            )  # 只保留面积最大的轮廓
            contours = [largest_contour]

        # polydp
        use_polydp = self.cfg["software"].get("use_polydp", 2)

        epsilon_factor = polydp_epsilon_factor_dict.get(use_polydp, 0.001)
        if epsilon_factor > 0:
            polydp_contours = []
            for contour in contours:
                epsilon = epsilon_factor * cv2.arcLength(contour, True)
                contour = cv2.approxPolyDP(contour, epsilon, True)
                polydp_contours.append(contour)
            contours = polydp_contours

        return contours, hierarchy

    def _setup_polygon_alpha(self, polygon):
        """Set hover and nohover alpha for a polygon from config."""
        polygon.hover_alpha = int(
            self.cfg["software"]["polygon_alpha_hover"] * 255
        )
        polygon.nohover_alpha = int(
            self.cfg["software"]["polygon_alpha_no_hover"] * 255
        )

    def _create_polygon_from_contour(
        self, contour, hierarchy, index: int, category: str, group: int
    ):
        """Create a Polygon from a single contour and add it to the scene.

        Arguments:
            contour: OpenCV contour points.
            hierarchy: OpenCV contour hierarchy (may be None for RETR_EXTERNAL).
            index: Index of this contour in the hierarchy.
            category: Category name for the polygon.
            group: Group id for the polygon.
        """
        if len(contour) < 3:
            return

        if self.scene.current_graph is None:
            self.scene.current_graph = Polygon()
            self.scene.addItem(self.scene.current_graph)

        self._setup_polygon_alpha(self.scene.current_graph)

        for point in contour:
            x, y = point[0]
            x = max(0.1, x)
            y = max(0.1, y)
            self.scene.current_graph.addPoint(QtCore.QPointF(x, y))

        # Inner contours get __background__ when SAVE_ALL mode
        if (
            self.scene.contour_mode == CONTOURMode.SAVE_ALL
            and hierarchy is not None
            and hierarchy[0][index][3] != -1
        ):
            category = "__background__"
            group = 0

        self.scene.current_graph.set_drawed(
            category,
            group,
            False,
            "",
            QtGui.QColor(self.category_color_dict.get(category, self.COLOR_DEFAULT)),
            len(self.polygons) + 1,
        )

        self.polygons.append(self.scene.current_graph)
        self.annos_dock_widget.listwidget_add_polygon(self.scene.current_graph)
        self.scene.current_graph = None

    def _process_sam_masks(self, masks, scores, category: str) -> int:
        """Process SAM-predicted masks into polygons and add them to the scene.

        Arguments:
            masks: List of binary masks from SAM prediction.
            scores: List of confidence scores from SAM prediction.
            category: Category name for the resulting polygons.

        Returns:
            Number of masks processed.
        """
        num_masks = len(scores)
        for i in range(num_masks):
            contours, hierarchy = self.mask_to_polygon(masks[i])
            for index, contour in enumerate(contours):
                self._create_polygon_from_contour(
                    contour, hierarchy, index, category, self.current_group
                )
            if self.group_select_mode == "auto":
                self.current_group += 1
                self.categories_dock_widget.lineEdit_currentGroup.setText(
                    str(self.current_group)
                )
        return num_masks

    def init_ui(self):
        self.scene = AnnotationScene(mainwindow=self)

        self.category_setting_dialog = CategorySettingDialog(
            parent=self, mainwindow=self
        )

        self.categories_dock_widget = CategoriesDockWidget(mainwindow=self)
        self.categories_dock.setWidget(self.categories_dock_widget)

        self.annos_dock_widget = AnnosDockWidget(mainwindow=self)
        self.annos_dock.setWidget(self.annos_dock_widget)

        self.files_dock_widget = FilesDockWidget(mainwindow=self)
        self.files_dock.setWidget(self.files_dock_widget)

        self.info_dock_widget = InfoDockWidget(mainwindow=self)
        self.info_dock.setWidget(self.info_dock_widget)

        self.text_prompt_dock_widget = TextPromptDockWidget(mainwindow=self)
        self.text_prompt_dock.setWidget(self.text_prompt_dock_widget)
        self.text_prompt_dock.setVisible(False)

        self.visual_prompt_dock_widget = VisualPromptDockWidget(mainwindow=self)
        self.visual_prompt_dock.setWidget(self.visual_prompt_dock_widget)
        self.visual_prompt_dock.setVisible(False)

        # 撤销历史面板（QUndoView），默认折叠隐藏
        self.undo_dock = QtWidgets.QDockWidget("History", self)
        self.undo_dock.setObjectName("undo_dock")
        self.undo_view = QtWidgets.QUndoView(self.undo_stack)
        self.undo_dock.setWidget(self.undo_view)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self.undo_dock)
        self.undo_dock.setVisible(False)

        self.model_manager_dialog = ModelManagerDialog(self, self)

        self.remote_sam_dialog = RemoteSamDialog(self, self)

        # 插件引擎（发现/生命周期/事件分发，无 UI）与插件管理界面（纯视图）
        self.plugin_manager = PluginManager(self)
        self.plugin_manager.load_plugins()
        self.plugin_manager_dialog = PluginManagerDialog(self.plugin_manager, parent=self)

        self.category_edit_widget = CategoryEditDialog(self, self, self.scene)

        self.Converter_dialog = ConverterDialog(self, mainwindow=self)
        self.OBBConverter_dialog = OBBConverterDialog(self, mainwindow=self)
        self.video2frames_dialog = Video2FramesDialog(self, self)
        self.auto_segment_dialog = AutoSegmentDialog(self, self)
        self.annotation_data_tools_dialog = AnnotationDataToolsDialog(self, self)
        self.process_exif_dialog = ProcessExifDialog(self, self)

        self.view = AnnotationView(parent=self)
        self.view.setScene(self.scene)
        self.setCentralWidget(self.view)

        self.right_button_menu = RightButtonMenu(mainwindow=self)
        self.right_button_menu.addAction(self.actionEdit)
        self.right_button_menu.addAction(self.actionCopy)
        self.right_button_menu.addAction(self.actionDelete)
        self.right_button_menu.addSeparator()
        self.right_button_menu.addAction(self.actionTo_top)
        self.right_button_menu.addAction(self.actionTo_bottom)
        self.right_button_menu.addSeparator()
        self.right_button_menu.addAction(self.actionUnion)
        self.right_button_menu.addAction(self.actionSubtract)
        self.right_button_menu.addAction(self.actionIntersect)
        self.right_button_menu.addAction(self.actionExclude)

        self.shortcut_dialog = ShortcutDialog(self, self)
        self.about_dialog = AboutDialog(self)
        self.setting_dialog = SettingDialog(self, self)

        self.labelGPUResource = QtWidgets.QLabel("")
        self.labelGPUResource.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        self.labelGPUResource.setFixedWidth(180)
        self.statusbar.addPermanentWidget(self.labelGPUResource)

        self.labelCoord = QtWidgets.QLabel("")
        self.labelCoord.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        self.labelCoord.setFixedWidth(150)
        self.statusbar.addPermanentWidget(self.labelCoord)

        self.labelData = QtWidgets.QLabel("")
        self.labelData.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        self.labelData.setFixedWidth(150)
        self.statusbar.addPermanentWidget(self.labelData)

        # mode显示, view, create, edit, repaint
        self.modeState = QtWidgets.QLabel("V")
        self.modeState.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.modeState.setFixedWidth(50)
        self.modeState.setStyleSheet(
            """
            background-color: #70AEFF;
            border-radius : 5px; 
            color: white;
        """
        )
        self.statusbar.addPermanentWidget(self.modeState)

        self.progressbar = QtBoxStyleProgressBar()
        self.progressbar.setTextVisible(False)
        self.progressbar.setFixedWidth(500)
        self.progressbar.setVisible(False)
        self.statusbar.addPermanentWidget(self.progressbar)

        # image saturation  调整图像饱和度
        self.toolBar.addSeparator()
        self.image_saturation = QtWidgets.QSlider(
            QtCore.Qt.Orientation.Horizontal, self
        )
        self.image_saturation.setFixedWidth(50)
        self.image_saturation.setStatusTip("Image saturation.")
        self.image_saturation.setToolTip("Image saturation")
        self.image_saturation.setMaximum(500)
        self.image_saturation.setMinimum(0)
        self.image_saturation.setPageStep(10)
        self.image_saturation.setTickInterval(10)
        self.image_saturation.valueChanged.connect(self.change_saturation)
        self.toolBar.addWidget(self.image_saturation)

        # 右侧工具栏，添加弹性空间
        spacer = QtWidgets.QWidget()
        spacer.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding
        )
        self.toolBar_2.insertWidget(self.actionLanguage, spacer)

        self.trans = QtCore.QTranslator()

    def statusbar_change_status(self, is_message: bool = True):
        self.labelGPUResource.setVisible(is_message)
        self.labelData.setVisible(is_message)
        self.labelCoord.setVisible(is_message)
        self.modeState.setVisible(is_message)
        self.progressbar.setVisible(not is_message)

    def update_obb_hint(self):
        """Show a status-bar hint while an OBB is selected in VIEW/EDIT mode."""
        has_obb = any(
            isinstance(item, OBB) for item in self.scene.selectedItems()
        )
        if has_obb and self.scene.mode in (STATUSMode.VIEW, STATUSMode.EDIT):
            self.statusbar.showMessage(OBB_HINT_MESSAGE, OBB_HINT_TIMEOUT_MS)
        elif self.statusbar.currentMessage() == OBB_HINT_MESSAGE:
            # 只清掉本提示，避免冲掉其它临时消息
            self.statusbar.clearMessage()

    def translate(self, language: str = "zh"):
        if language == "zh":
            self.trans.load(os.path.join(ISAT_ROOT, "ui/zh_CN"))
        else:
            self.trans.load(os.path.join(ISAT_ROOT, "ui/en"))
        language_icon = QtGui.QIcon()
        icon_path = (
            ":/icon/icons/中文_chinese.svg"
            if language == "en"
            else ":/icon/icons/英文_english.svg"
        )
        language_icon.addPixmap(
            QtGui.QPixmap(icon_path), QtGui.QIcon.Mode.Normal, QtGui.QIcon.State.Off
        )
        self.actionLanguage.setIcon(language_icon)
        language_tool_tip = "中文" if language == "en" else "English"
        self.actionLanguage.setToolTip(language_tool_tip)
        language_status_tip = (
            "切换中文界面" if language == "en" else "Switch to English"
        )
        self.actionLanguage.setStatusTip(language_status_tip)

        _app = QtWidgets.QApplication.instance()
        _app.installTranslator(self.trans)
        self.retranslateUi(self)
        # Retranslate all child widgets
        _widget_names = (
            "info_dock_widget", "annos_dock_widget", "files_dock_widget",
            "text_prompt_dock_widget", "visual_prompt_dock_widget",
            "category_edit_widget", "categories_dock_widget",
            "category_setting_dialog", "model_manager_dialog",
            "remote_sam_dialog", "plugin_manager_dialog",
            "about_dialog", "shortcut_dialog", "Converter_dialog",
            "OBBConverter_dialog",
            "video2frames_dialog", "auto_segment_dialog",
            "annotation_data_tools_dialog", "process_exif_dialog",
            "setting_dialog",
        )
        for _name in _widget_names:
            _widget = getattr(self, _name)
            _widget.retranslateUi(_widget)

        # 手动添加翻译 ------
        _translate = QtCore.QCoreApplication.translate
        self.image_saturation.setStatusTip(
            _translate("MainWindow", "Image saturation.")
        )
        self.image_saturation.setToolTip(_translate("MainWindow", "Image saturation"))

        self.categories_dock_widget.pushButton_group_mode.setStatusTip(
            _translate("MainWindow", "Group id auto add 1 when add a new polygon.")
        )
        self.modeState.setStatusTip(_translate("MainWindow", "View mode."))

        # -----------------

    def change_language(self):
        change_to_language = "en" if self.cfg["software"]["language"] == "zh" else "zh"
        self.translate(change_to_language)
        self.cfg["software"]["language"] = change_to_language
        self.save_software_cfg()

    def reload_cfg(self):
        # 软件配置
        self.cfg = load_config(self.software_config_file)
        if self.cfg is None:
            self.cfg = {}
        software_cfg = self.cfg.get("software", {})
        self.cfg["software"] = software_cfg

        language = software_cfg.get("language", "en")
        self.cfg["software"]["language"] = language
        self.translate(language)

        auto_save = software_cfg.get("auto_save", False)
        self.cfg["software"]["auto_save"] = auto_save

        real_time_area = software_cfg.get("real_time_area", False)
        self.cfg["software"]["real_time_area"] = real_time_area

        contour_mode = software_cfg.get("contour_mode", "max_only")
        self.cfg["software"]["contour_mode"] = contour_mode
        self.change_contour_mode(contour_mode)

        contour_method = software_cfg.get("contour_method", "SIMPLE")
        self.cfg["software"]["contour_method"] = contour_method
        self.change_contour_method(contour_method)

        mask_alpha = software_cfg.get("mask_alpha", 0.5)
        self.cfg["software"]["mask_alpha"] = mask_alpha

        polygon_alpha_hover = software_cfg.get("polygon_alpha_hover", 0.6)
        self.cfg["software"]["polygon_alpha_hover"] = polygon_alpha_hover

        polygon_alpha_no_hover = software_cfg.get("polygon_alpha_no_hover", 0.3)
        self.cfg["software"]["polygon_alpha_no_hover"] = polygon_alpha_no_hover

        vertex_size = software_cfg.get("vertex_size", 1)
        self.cfg["software"]["vertex_size"] = int(vertex_size)

        show_prompt = software_cfg.get("show_prompt", False)
        self.cfg["software"]["show_prompt"] = bool(show_prompt)

        show_edge = software_cfg.get("show_edge", True)
        self.cfg["software"]["show_edge"] = bool(show_edge)

        # 是否允许 OBB 拖出图像边界（默认不允许，与旧行为一致）
        obb_out_of_image = software_cfg.get("obb_can_be_out_of_image", False)
        self.cfg["software"]["obb_can_be_out_of_image"] = bool(obb_out_of_image)

        use_polydp = software_cfg.get("use_polydp", 2)
        # 兼容旧版
        if isinstance(use_polydp, bool):
            use_polydp = 2 if use_polydp else 0
        self.cfg["software"]["use_polydp"] = use_polydp

        invisible_polygon = software_cfg.get("create_mode_invisible_polygon", True)
        self.cfg["software"]["create_mode_invisible_polygon"] = bool(invisible_polygon)

        use_bfloat16 = (
            software_cfg.get("use_bfloat16", False)
            if torch.cuda.is_available()
            else False
        )
        self.cfg["software"]["use_bfloat16"] = bool(use_bfloat16)

        use_video_segmentation = software_cfg.get("use_video_segmentation", True)
        self.cfg["software"]["use_video_segmentation"] = bool(use_video_segmentation)

        # 类别
        self.cfg.update(load_config(self.config_file))
        label_dict_list = self.cfg.get("label", [])
        if (
            len(label_dict_list) < 1
            or label_dict_list[0].get("name", "unknow") != "__background__"
        ):
            label_dict_list.insert(0, {"color": "#000000", "name": "__background__"})

        d = {}
        for label_dict in label_dict_list:
            category = label_dict.get("name", "unknow")
            color = label_dict.get("color", "#000000")
            d[category] = color
        self.category_color_dict = d

        self.categories_dock_widget.update_widget()

        if self.current_index is not None:
            self.show_image(self.current_index)

        # shortcut
        self.load_actions_shortcut(default=False)

    def load_actions_shortcut(self, default: bool = False):
        """
        Load shortcut

        Arguments:
            default (bool): load default shortcut if True.
        """
        shortcut_cfg = self.cfg.get("shortcut", {})
        for action_name, entry in shortcut_cfg.items():
            if not isinstance(entry, dict):
                continue

            default_key = entry.get("default_key")
            if default:
                entry["key"] = default_key
            key = entry.get("key")
            action = getattr(self, action_name, None)
            if action is None:
                continue
            if key is not None:
                action.setShortcut(QtGui.QKeySequence(key))
            else:
                action.setShortcut(QtGui.QKeySequence(0))

    def set_saved_state(self, is_saved: bool):
        if not is_saved:
            if self.cfg["software"]["auto_save"]:
                is_saved = self.save()
        self.saved = is_saved
        if self.files_list is not None and self.current_index is not None:

            if is_saved:
                self.setWindowTitle(self.current_label.label_path)
            else:
                self.setWindowTitle("*{}".format(self.current_label.label_path))

        if not is_saved:
            self.plugin_manager.trigger_after_annotation_changed()

    def on_undo_stack_clean_changed(self, clean: bool):
        """Link the undo stack's clean state to the "modified" indicator.

        Undoing back to (or redoing forward to) the position of the last save
        clears the ``*`` title marker, so switching images no longer asks
        "Proceed without saved?" when nothing is actually unsaved.

        Only the *clean* transition is handled: every edit path already marks
        the annotation dirty explicitly, and doing it here as well would fire
        the auto-save/plugin hooks twice and fight the
        ``save() -> setClean()`` ordering.
        """
        if clean and not self.saved:
            self.set_saved_state(True)

    def _scan_image_files(self, directory: str):
        """Return sorted image file names in a directory."""
        if not directory or not os.path.isdir(directory):
            return []
        suffixs = tuple(
            [
                "{}".format(fmt.data().decode("ascii").lower())
                for fmt in QtGui.QImageReader.supportedImageFormats()
            ]
        )
        files = []
        for name in os.listdir(directory):
            if name.lower().endswith(suffixs) or name.lower().endswith(".dcm"):
                files.append(name)
        return sorted(files)

    def _labeled_image_names(self, files: list):
        """Filter image names to those with a same-stem json in label_root."""
        if not self.label_root or not os.path.isdir(self.label_root):
            return []
        label_stems = set()
        for name in os.listdir(self.label_root):
            if name.lower().endswith(".json"):
                label_stems.add(os.path.splitext(name)[0])
        return [name for name in files if os.path.splitext(name)[0] in label_stems]

    def refresh_files_list(self, preserve_current: bool = True, base_files=None):
        """Rebuild files_list from image_root and the label filter checkbox.

        Returns True when the currently displayed image is still in the list.
        """
        all_files = (
            self._scan_image_files(self.image_root)
            if base_files is None
            else list(base_files)
        )

        checkbox = self.files_dock_widget.checkBox_only_labeled
        files = all_files
        if checkbox.isChecked():
            files = self._labeled_image_names(all_files)
            if not files:
                checkbox.blockSignals(True)
                checkbox.setChecked(False)
                checkbox.blockSignals(False)
                files = all_files
                self.statusbar.showMessage(
                    "No labeled images found. Showing all images."
                )

        current_file = None
        if (
            preserve_current
            and self.files_list
            and self.current_index is not None
            and 0 <= self.current_index < len(self.files_list)
        ):
            current_file = self.files_list[self.current_index]

        self.files_list = files
        self.files_dock_widget.update_widget()

        if not files:
            self.files_dock_widget.label_current.setText("")
            self.actionPrev_image.setEnabled(False)
            self.actionNext_image.setEnabled(False)
            return False

        if current_file in files:
            new_index = files.index(current_file)
            preserved = True
        else:
            preserved = False
            new_index = 0
            if current_file is not None:
                all_index = {name: idx for idx, name in enumerate(all_files)}
                if current_file in all_index:
                    old_index = all_index[current_file]
                    candidates = [
                        name for name in files if all_index[name] >= old_index
                    ]
                    target_file = candidates[0] if candidates else files[-1]
                    new_index = files.index(target_file)

        self.current_index = new_index
        self.files_dock_widget.set_select(new_index)
        self.files_dock_widget.label_current.setText("{}".format(new_index + 1))
        self.actionPrev_image.setEnabled(new_index > 0)
        self.actionNext_image.setEnabled(new_index < len(files) - 1)
        return preserved

    def on_only_labeled_changed(self, checked=None):
        """Filter files after toggling the 'Only labeled images' checkbox."""
        preserved = self.refresh_files_list(preserve_current=True)
        if not preserved and self.files_list:
            self.show_image(self.current_index)

    def open_dir(self):
        """
        Open image root. Update file list and show the first image.

        .. tip::

            The label root will set same as the image root.

            If exist 'isat.yaml' under label root, will reload it.
        """
        dir = QtWidgets.QFileDialog.getExistingDirectory(self)
        if not dir:
            return

        # 等待sam线程退出，并清空特征缓存
        if self.use_segment_anything:
            self.seganythread.wait()
            self.seganythread.results_dict.clear()
            if self.use_segment_anything_video:
                self.segany_video.inference_state = {}

        self.current_index = 0

        self.image_root = dir
        self.actionImages_dir.setStatusTip("Image root: {}".format(self.image_root))

        self.label_root = dir
        self.actionLabel_dir.setStatusTip("Label root: {}".format(self.label_root))

        self.saved = True

        self.refresh_files_list(preserve_current=False)

        if os.path.exists(os.path.join(dir, "isat.yaml")):
            # load setting yaml
            self.config_file = os.path.join(dir, "isat.yaml")
            self.reload_cfg()

        self.show_image(self.current_index)

    def save_dir(self):
        """Open label root."""
        dir = QtWidgets.QFileDialog.getExistingDirectory(self)
        if not dir:
            return

        self.label_root = dir
        self.actionLabel_dir.setStatusTip("Label root: {}".format(self.label_root))
        self.refresh_files_list(preserve_current=True)
        # load setting yaml
        if os.path.exists(os.path.join(dir, "isat.yaml")):
            self.config_file = os.path.join(dir, "isat.yaml")
            self.reload_cfg()
        # 刷新图片
        if self.current_index is not None:
            self.show_image(self.current_index)

    def save(self):
        """Save annotations to disk.

        Returns True when saving succeeded (or there was nothing to save),
        False when it failed. save() runs inside a Qt slot, so an exception
        escaping it would make PyQt5 abort the whole process.
        """
        if self.current_label is None:
            return True
        self.current_label.objects.clear()
        for polygon in self.polygons:
            object = polygon.to_object()
            if object is None:
                # e.g. a drawing-state polygon, or an invalid OBB — skip it.
                continue
            self.current_label.objects.append(object)
        self.current_label.note = self.info_dock_widget.lineEdit_note.text()

        # 标注目录可能在 ISAT 运行期间被改名/移动/删除。这里只提示并返回，
        # 保留界面中的未保存标注，等待用户恢复或重新指定标注目录。
        label_dir = os.path.dirname(self.current_label.label_path)
        if label_dir and not os.path.isdir(label_dir):
            warning_info = (
                (
                    "标注目录不存在，可能已被移动或重命名：\n{}\n\n"
                ).format(label_dir)
                if self.cfg["software"]["language"] == "zh"
                else (
                    "Annotation folder not found (it may have been moved or renamed):\n{}\n\n"
                ).format(label_dir)
            )
            QtWidgets.QMessageBox.warning(
                self, "Warning", warning_info, QtWidgets.QMessageBox.Ok
            )
            return False

        try:
            self.plugin_manager.trigger_before_annotations_save()
            self.current_label.save_annotation()
        except Exception as e:
            traceback.print_exc()
            if self.cfg["software"]["language"] == "zh":
                warning_info = "保存标注失败：\n{}\n\n{}".format(
                    self.current_label.label_path, e
                )
            else:
                warning_info = "Failed to save annotation:\n{}\n\n{}".format(
                    self.current_label.label_path, e
                )
            QtWidgets.QMessageBox.warning(
                self, "Warning", warning_info, QtWidgets.QMessageBox.Ok
            )
            return False

        # 保存标注文件的同时保存一份isat配置文件；配置保存失败不影响已保存的标注
        try:
            self.save_cfg(os.path.join(self.label_root, "isat.yaml"))
        except Exception:
            traceback.print_exc()

        self.set_saved_state(True)
        # 把当前撤销栈位置标记为"已保存点"：之后撤销回到这里时，
        # cleanChanged 会清掉标题的 * 标记（见 on_undo_stack_clean_changed）。
        self.undo_stack.setClean()

        try:
            self.plugin_manager.trigger_after_annotations_saved()
        except Exception:
            traceback.print_exc()
        return True

    def update_group_display(self):
        self.categories_dock_widget.lineEdit_currentGroup.setText(
            str(self.current_group)
        )

    def show_image(self, index: int, zoomfit: bool = True):
        """
        Show image and load annotations if exists.

        Arguments:
            index (int): Index of image.
            zoomfit (bool): Zoomfit.
        """
        if not self.saved:
            result = QtWidgets.QMessageBox.question(
                self,
                "Warning",
                "Proceed without saved?",
                QtWidgets.QMessageBox.StandardButton.Yes
                | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.No,
            )
            if result == QtWidgets.QMessageBox.StandardButton.No:
                return

        self.reset_action()
        self.scene.cancel_draw()
        self.scene.unload_image()
        self.annos_dock_widget.listWidget.clear()
        self.change_bit_map_to_label()
        #
        for label in (
            self.files_dock_widget.label_prev_state,
            self.files_dock_widget.label_current_state,
            self.files_dock_widget.label_next_state,
        ):
            label.setStyleSheet(
                "background-color: {};".format(self.COLOR_STATE_DELETED)
            )

        self.current_label = None
        self.load_finished = False
        self.saved = True
        # 真正切换图片（index 变化）才清空撤销栈；同图刷新（如调 alpha
        # 后 show_image(current_index, zoomfit=False)）保留撤销历史。
        if self.current_index != index:
            self.undo_stack.clear()
        if not -1 < index < len(self.files_list):
            return

        # 图片可能在 ISAT 运行期间被改名/移动/删除。这里只提示并返回，
        # 不做卸载图片、刷新列表、清空标注等任何状态修改，方便用户记下
        # 当前图像名后手动重新打开图片目录。
        file_path = os.path.join(self.image_root, self.files_list[index])
        if not os.path.isfile(file_path):
            warning_info = (
                (
                    "图片不存在，可能已被移动或重命名：\n{}\n\n"
                    "请重新打开图片目录后再试。"
                ).format(file_path)
                if self.cfg["software"]["language"] == "zh"
                else (
                    "Image not found (it may have been moved or renamed):\n{}\n\n"
                    "Please open the image folder again and retry."
                ).format(file_path)
            )
            QtWidgets.QMessageBox.warning(
                self, "Warning", warning_info, QtWidgets.QMessageBox.Ok
            )
            return

        try:
            self.current_index = index
            self.plugin_manager.trigger_before_image_open(file_path)

            if file_path.lower().endswith(".dcm"):
                image_data = load_dcm_as_image(file_path)
            else:
                image_data = Image.open(file_path)

            if image_data.mode not in ("L", "P", "RGB", "RGBA"):
                warning_info = (
                    "当前图像不是8位深。PIL获取的mode为：{}".format(image_data.mode)
                    if self.cfg["software"]["language"] == "zh"
                    else "This image is not 8-bit per channel. The mode from PIL is {}".format(image_data.mode)
                )
                QtWidgets.QMessageBox.warning(
                    self, "Warning", warning_info, QtWidgets.QMessageBox.Ok
                )

            png_palette = image_data.getpalette()
            if png_palette is not None and file_path.endswith(".png"):
                self.statusbar.showMessage(
                    "This image might be a label image in VOC format."
                )
                self.can_be_annotated = False
            else:
                self.can_be_annotated = True

            if self.can_be_annotated:
                self.actionPolygon.setEnabled(True)
                self.actionSave.setEnabled(True)
                self.actionBit_map.setEnabled(True)
                self.actionBackspace.setEnabled(True)
                self.actionFinish.setEnabled(True)
                self.actionCancel.setEnabled(True)
                self.actionVisible.setEnabled(True)
            else:
                self.actionPolygon.setEnabled(False)
                self.actionSave.setEnabled(False)
                self.actionBit_map.setEnabled(False)
                self.actionBackspace.setEnabled(False)
                self.actionFinish.setEnabled(False)
                self.actionCancel.setEnabled(False)
                self.actionVisible.setEnabled(False)

            self.scene.load_image(file_path)

            if zoomfit:
                self.view.zoomfit()

            # 判断图像是否旋转
            exif_info = image_data.getexif()
            if exif_info and exif_info.get(274, 1) != 1:
                warning_info = (
                    "这幅图像包含EXIF元数据，且图像的方向已被旋转.\n建议去除EXIF信息后再进行标注\n你可以使用[菜单栏]-[工具]-[处理exif标签]功能处理图像的旋转问题。"
                    if self.cfg["software"]["language"] == "zh"
                    else "This image has EXIF metadata, and the image orientation is rotated.\nSuggest labeling after removing the EXIF metadata.\nYou can use the function of [Process EXIF tag] in [Tools] in [Menu bar] to deal with the problem of images."
                )
                QtWidgets.QMessageBox.warning(
                    self, "Warning", warning_info, QtWidgets.QMessageBox.Ok
                )

            if self.use_segment_anything and self.can_be_annotated:
                self.segany.reset_image()
                self.seganythread.index = index
                self.seganythread.start()
                self.SeganyEnabled()

            # load label
            if self.can_be_annotated:
                self.current_group = 1
                _, name = os.path.split(file_path)
                label_path = os.path.join(
                    self.label_root, ".".join(name.split(".")[:-1]) + ".json"
                )
                self.current_label = Annotation(file_path, label_path)
                # 载入数据
                self.current_label.load_annotation()

                for object in self.current_label.objects:
                    try:
                        group = int(object.group)
                        # 新增 手动/自动 group选择
                        if self.group_select_mode == "auto":
                            self.current_group = (
                                group + 1
                                if group >= self.current_group
                                else self.current_group
                            )
                        elif self.group_select_mode == "manual":
                            self.current_group = 1
                    except Exception as e:
                        pass
                    if object.shape_type == ShapeType.OBB.value:
                        polygon = OBB()
                    else:
                        polygon = Polygon()
                    self._setup_polygon_alpha(polygon)
                    self.scene.addItem(polygon)
                    polygon.load_object(object)
                    self.polygons.append(polygon)
                self.update_group_display()
            if self.current_label is not None:
                self.setWindowTitle("{}".format(self.current_label.label_path))
            else:
                self.setWindowTitle("{}".format(file_path))

            self.annos_dock_widget.update_listwidget()
            self.info_dock_widget.update_widget()
            self.files_dock_widget.set_select(index)
            self.files_dock_widget.label_current.setText(
                "{}".format(self.current_index + 1)
            )
            self.load_finished = True

        except Exception:
            traceback.print_exc()
        finally:
            if self.current_index > 0:
                self.actionPrev_image.setEnabled(True)
            else:
                self.actionPrev_image.setEnabled(False)

            if self.current_index < len(self.files_list) - 1:
                self.actionNext_image.setEnabled(True)
            else:
                self.actionNext_image.setEnabled(False)

            self.plugin_manager.trigger_after_image_open()

    def prev_image(self):
        """Previous image."""
        if self.scene.mode != STATUSMode.VIEW:
            return
        if self.current_index is None:
            return
        current_index = self.current_index - 1
        if current_index < 0:
            QtWidgets.QMessageBox.warning(self, "Warning", "This is the first picture.")
        else:
            self.show_image(current_index)

    def next_image(self):
        """Next image."""
        if self.scene.mode != STATUSMode.VIEW:
            return
        if self.current_index is None:
            return
        current_index = self.current_index + 1
        if current_index > len(self.files_list) - 1:
            QtWidgets.QMessageBox.warning(self, "Warning", "This is the last picture.")
        else:
            self.show_image(current_index)

    def jump_to(self, index_or_name: str = None):
        """
        Jump to the image.

        Arguments:
            index_or_name (str): Index or name of the image. Index in (1, len(self.files_list)); name with suffix.
        """
        if index_or_name is None:
            index_or_name = self.files_dock_widget.lineEdit_jump.text()
        if index_or_name:
            if not index_or_name.isdigit():
                if index_or_name in self.files_list:
                    index = self.files_list.index(index_or_name) + 1
                else:
                    QtWidgets.QMessageBox.warning(
                        self,
                        "Warning",
                        "Don`t exist image named: {}".format(index_or_name),
                    )
                    self.files_dock_widget.lineEdit_jump.clear()
                    return
            else:
                index = int(index_or_name)
            index = int(index) - 1
            if 0 <= index < len(self.files_list):
                self.show_image(index)
                self.files_dock_widget.lineEdit_jump.clear()
                self.files_dock_widget.lineEdit_jump.clearFocus()
            else:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Warning",
                    "Index must be in [1, {}].".format(len(self.files_list)),
                )
                self.files_dock_widget.lineEdit_jump.clear()
                return

    def category_setting(self):
        self.category_setting_dialog.load_cfg()
        self.category_setting_dialog.show()

    def change_bit_map_to_semantic(self):
        # to semantic
        for polygon in self.polygons:
            polygon.setEnabled(False)
            for vertex in polygon.vertices:
                vertex.setVisible(False)
            polygon.change_color(
                QtGui.QColor(self.category_color_dict.get(polygon.category, self.COLOR_DEFAULT))
            )
            polygon.color.setAlpha(255)
            polygon.setBrush(polygon.color)
        self.annos_dock_widget.listWidget.setEnabled(False)
        self.annos_dock_widget.checkBox_visible.setEnabled(False)
        self.actionSegment_anything_point.setEnabled(False)
        self.actionSegment_anything_box.setEnabled(False)
        self.actionVideo_segment.setEnabled(False)
        self.actionVideo_segment_once.setEnabled(False)
        self.actionVideo_segment_five_times.setEnabled(False)
        self.actionPolygon.setEnabled(False)
        self.actionVisible.setEnabled(False)
        self.map_mode = MAPMode.SEMANTIC
        semantic_icon = QtGui.QIcon()
        semantic_icon.addPixmap(
            QtGui.QPixmap(":/icon/icons/semantic.png"),
            QtGui.QIcon.Normal,
            QtGui.QIcon.Off,
        )
        self.actionBit_map.setIcon(semantic_icon)

    def change_bit_map_to_instance(self):
        # to instance
        for polygon in self.polygons:
            polygon.setEnabled(False)
            for vertex in polygon.vertices:
                vertex.setVisible(False)
            if polygon.group != "":
                index = int(polygon.group)
                index = index % self.instance_cmap.shape[0]
                rgb = self.instance_cmap[index]
            else:
                rgb = self.instance_cmap[0]
            polygon.change_color(QtGui.QColor(rgb[0], rgb[1], rgb[2], 255))
            polygon.color.setAlpha(255)
            polygon.setBrush(polygon.color)
        self.annos_dock_widget.listWidget.setEnabled(False)
        self.annos_dock_widget.checkBox_visible.setEnabled(False)
        self.actionSegment_anything_point.setEnabled(False)
        self.actionSegment_anything_box.setEnabled(False)
        self.actionVideo_segment.setEnabled(False)
        self.actionVideo_segment_once.setEnabled(False)
        self.actionVideo_segment_five_times.setEnabled(False)
        self.actionPolygon.setEnabled(False)
        self.actionVisible.setEnabled(False)
        self.map_mode = MAPMode.INSTANCE
        instance_icon = QtGui.QIcon()
        instance_icon.addPixmap(
            QtGui.QPixmap(":/icon/icons/instance.png"),
            QtGui.QIcon.Mode.Normal,
            QtGui.QIcon.State.Off,
        )
        self.actionBit_map.setIcon(instance_icon)

    def change_bit_map_to_label(self):
        # to label
        for polygon in self.polygons:
            polygon.setEnabled(True)
            for vertex in polygon.vertices:
                # vertex.setEnabled(True)
                vertex.setVisible(polygon.isVisible())
            polygon.change_color(
                QtGui.QColor(self.category_color_dict.get(polygon.category, self.COLOR_DEFAULT))
            )
            polygon.color.setAlpha(polygon.nohover_alpha)
            polygon.setBrush(polygon.color)
        self.annos_dock_widget.listWidget.setEnabled(True)
        self.annos_dock_widget.checkBox_visible.setEnabled(True)
        self.SeganyEnabled()
        self.actionVideo_segment.setEnabled(self.use_segment_anything_video)
        self.actionVideo_segment_once.setEnabled(self.use_segment_anything_video)
        self.actionVideo_segment_five_times.setEnabled(self.use_segment_anything_video)
        self.actionPolygon.setEnabled(True)
        self.actionVisible.setEnabled(True)
        self.map_mode = MAPMode.LABEL
        label_icon = QtGui.QIcon()
        label_icon.addPixmap(
            QtGui.QPixmap(":/icon/icons/照片_pic.svg"),
            QtGui.QIcon.Mode.Normal,
            QtGui.QIcon.State.Off,
        )
        self.actionBit_map.setIcon(label_icon)

    def change_bit_map(self):
        """
        Change the map mode, means the current displayed state in the scene.

        LABEL -> SEMANTIC -> INSTANCE -> LABEL -> SEMANTIC -> ....
        """
        self.set_labels_visible(True)
        if self.scene.mode == STATUSMode.CREATE:
            self.scene.cancel_draw()
        if self.map_mode == MAPMode.LABEL:
            self.change_bit_map_to_semantic()

        elif self.map_mode == MAPMode.SEMANTIC:
            self.change_bit_map_to_instance()

        elif self.map_mode == MAPMode.INSTANCE:
            self.change_bit_map_to_label()
        else:
            pass

    def set_labels_visible(self, visible: bool = None):
        """
        Set polygons visible in scene.

        Arguments:
            visible (bool) : True or False
        """
        if visible is None:
            visible = not self.annos_dock_widget.checkBox_visible.isChecked()
        self.annos_dock_widget.set_all_polygon_visible(visible)

    def model_manage(self):
        """Open the model management interface."""
        self.model_manager_dialog.update_ui()
        self.model_manager_dialog.show()

    def remote_sam(self):
        """Open the remote SAM model interface."""
        self.remote_sam_dialog.show()

    def change_bfloat16_state(self, check_state: QtCore.Qt.CheckState):
        """Change SAM model dtype. bfloat16 <=> float32."""
        checked = check_state == QtCore.Qt.CheckState.Checked
        self.cfg["software"]["use_bfloat16"] = checked
        self.init_segment_anything()
        self.save_software_cfg()

    def change_use_video_segmentation_state(self, check_state: QtCore.Qt.CheckState):
        checked = check_state == QtCore.Qt.CheckState.Checked
        self.cfg["software"]["use_video_segmentation"] = checked
        self.init_segment_anything()
        self.save_software_cfg()

    def change_contour_mode(self, contour_mode: str = "max_only"):
        """
        Change contour mode. It has an effect when converting sam mask to polygons.

        Arguments:
            contour_mode (str) : contour mode. which include 'max_only' 'external' and 'all'.
        """
        if contour_mode == "max_only":
            self.scene.change_contour_mode_to_save_max_only()
        elif contour_mode == "external":
            self.scene.change_contour_mode_to_save_external()
            self.statusbar.showMessage(
                "Save all external contours will bring some noise.", 3000
            )
        elif contour_mode == "all":
            self.scene.change_contour_mode_to_save_all()
            self.statusbar.showMessage(
                "Category of inner contour will be set _background__.", 3000
            )
        else:
            self.scene.change_contour_mode_to_save_max_only()
            self.statusbar.showMessage(
                "The contour mode [{}] not support.".format(contour_mode), 3000
            )

        self.cfg["software"]["contour_mode"] = contour_mode
        self.save_software_cfg()

    def change_contour_method(self, contour_method: str = "SIMPLE"):
        if contour_method == "SIMPLE":
            self.scene.change_contour_method_to_simple()
        elif contour_method == "TC89_KCOS":
            self.scene.change_contour_method_to_tc89_kcos()
        elif contour_method == "NONE":
            self.scene.change_contour_method_to_none()
        else:
            self.scene.change_contour_method_to_simple()
        self.cfg["software"]["contour_method"] = contour_method
        self.save_software_cfg()

    def change_mask_alpha(self, value: int):
        """
        Change mask alpha.

        Arguments:
            value (int) : mask alpha. [0, 10]
        """
        value = value / 10
        self.scene.mask_alpha = value
        self.scene.update_mask()
        self.cfg["software"]["mask_alpha"] = value
        self.save_software_cfg()

    def change_polygon_alpha_hover(self, value: int):
        value = value / 10
        self.cfg["software"]["polygon_alpha_hover"] = value
        self.save_software_cfg()
        if self.current_index is not None:
            self.show_image(self.current_index, zoomfit=False)

    def change_polygon_alpha_no_hover(self, value: int):
        value = value / 10
        self.cfg["software"]["polygon_alpha_no_hover"] = value
        self.save_software_cfg()
        if self.current_index is not None:
            self.show_image(self.current_index, zoomfit=False)

    def change_vertex_size(self, value: int):
        """
        Change vertex size.

        Arguments:
            value (int) : vertex size. [0, 5]
        """
        self.cfg["software"]["vertex_size"] = value
        self.save_software_cfg()
        if self.current_index is not None:
            self.show_image(self.current_index, zoomfit=False)

    def change_auto_save_state(self, check_state: QtCore.Qt.CheckState):
        checked = check_state == QtCore.Qt.CheckState.Checked
        self.cfg["software"]["auto_save"] = checked
        self.save_software_cfg()

    def change_real_time_area_state(self, check_state: QtCore.Qt.CheckState):
        """
        Change real time area state.

        .. tip::

            The area of the polygon can be viewed in the edit interface.(double click polygon to open.)
        """
        checked = check_state == QtCore.Qt.CheckState.Checked
        self.cfg["software"]["real_time_area"] = checked
        self.save_software_cfg()

    def change_edge_state(self, check_state: QtCore.Qt.CheckState):
        """Show edge of polygons."""
        checked = check_state == QtCore.Qt.CheckState.Checked
        self.cfg["software"]["show_edge"] = checked
        self.save_software_cfg()
        if self.current_index is not None:
            self.show_image(self.current_index, zoomfit=False)

    def change_obb_can_be_out_of_image_state(
        self, check_state: QtCore.Qt.CheckState
    ):
        """Allow OBB corners to be dragged outside the image bounds.

        Only affects interactive vertex dragging; the flag is read by
        ``BaseVertex._may_leave_image``.  Rotating or moving a shape could
        already push it out of the image before this option existed, which is
        reported by the red dashed border and the annotation validator.
        """
        checked = check_state == QtCore.Qt.CheckState.Checked
        self.cfg["software"]["obb_can_be_out_of_image"] = checked
        self.save_software_cfg()

    def approx_polygon_index_changed(self, index):  # 是否使用多边形拟合，来减少多边形顶点
        """Change polygon state. It has an effect when converting sam mask to polygons, can reduce the number of vertices of the polygon."""
        if index not in polydp_epsilon_factor_dict:
            index = 2
        self.cfg["software"]["use_polydp"] = index
        self.save_software_cfg()

    def change_create_mode_invisible_polygon_state(
        self, check_state: QtCore.Qt.CheckState
    ):
        """Invisible polygons in the create mode."""
        checked = check_state == QtCore.Qt.CheckState.Checked
        self.cfg["software"]["create_mode_invisible_polygon"] = checked
        self.save_software_cfg()
        if self.current_index is not None:
            self.show_image(self.current_index, zoomfit=False)
        pass

    def change_saturation(self, value: int):  # 调整图像饱和度
        """Only acts on display, don't acts on SAM model."""
        if self.scene.image_data is not None:
            saturation_scale = value / 100.0
            hsv_image = cv2.cvtColor(self.scene.image_data, cv2.COLOR_RGB2HSV)
            hsv_image[:, :, 1] = np.clip(hsv_image[:, :, 1] * saturation_scale, 0, 255)
            image_hsv = cv2.cvtColor(hsv_image, cv2.COLOR_HSV2RGB)
            height, width, channels = self.scene.image_data.shape
            pixmap = QtGui.QPixmap.fromImage(
                QtGui.QImage(
                    image_hsv.tobytes(),
                    width,
                    height,
                    channels * width,
                    QtGui.QImage.Format_RGB888,
                )
            )
            self.scene.image_item.setPixmap(pixmap)
        else:
            print("Image data not loaded in AnnotationScene")

    def change_prompt_visiable(self, check_state: QtCore.Qt.CheckState):
        """Show SAM propmt point."""
        checked = check_state == QtCore.Qt.CheckState.Checked
        self.cfg["software"]["show_prompt"] = checked
        self.save_software_cfg()
        for item in self.scene.items():
            if isinstance(item, PromptPoint):
                item.setVisible(checked)
        # if self.current_index is not None:
        #     self.show_image(self.current_index)

    def converter(self):
        """Open data converter interface."""
        current_converter = self.cfg["software"].get("current_converter", "coco")
        if current_converter == "coco":
            current_converter_tab = self.Converter_dialog.tab_COCO
        elif current_converter == "yolo":
            current_converter_tab = self.Converter_dialog.tab_YOLO
        elif current_converter == "labelme":
            current_converter_tab = self.Converter_dialog.tab_LABELME
        elif current_converter == "xanylabeling":
            current_converter_tab = self.Converter_dialog.tab_XANYLABELING
        elif current_converter == "voc":
            current_converter_tab = self.Converter_dialog.tab_VOC
        elif current_converter == "voc for detection":
            current_converter_tab = self.Converter_dialog.tab_VOC_DETECTION
        else:
            current_converter_tab = self.Converter_dialog.tab_COCO

        self.Converter_dialog.tabWidget.setCurrentWidget(current_converter_tab)

        self.Converter_dialog.show()

    def obb_converter(self):
        """Open the dedicated OBB converter interface."""
        current_obb_converter = self.cfg["software"].get(
            "current_obb_converter", "yolo"
        )
        if current_obb_converter == "xanylabeling":
            current_converter_tab = self.OBBConverter_dialog.tab_XANYLABELING
        else:
            current_converter_tab = self.OBBConverter_dialog.tab_YOLO

        self.OBBConverter_dialog.tabWidget.setCurrentWidget(current_converter_tab)

        self.OBBConverter_dialog.show()

    def video2frames(self):
        """Open video to farames interface. Split the video to frames."""
        self.video2frames_dialog.show()

    def auto_segment(self):
        """Open auto segment interface. Convert object detection data to segment data."""
        if self.use_segment_anything:
            self.auto_segment_dialog.show()
        else:
            QtWidgets.QMessageBox.warning(
                self, "Warning", "Select a sam model before auto segment."
            )

    def process_exif(self):
        """Open process exif interface. Deal with the rotation problem of pictures with EXIF tags."""
        self.process_exif_dialog.show()

    def annotation_stats(self):
        """Open annotation data tools on the Statistics tab."""
        self.annotation_data_tools_dialog.tabWidget.setCurrentIndex(0)
        self.annotation_data_tools_dialog.show()

    def shortcut(self):
        """Open shortcut interface."""
        self.shortcut_dialog.update_ui()
        self.shortcut_dialog.show()

    def about(self):
        """Open about interface."""
        self.about_dialog.show()

    def setting(self):
        """Open setting interface."""
        self.setting_dialog.load_from_cfg()
        self.setting_dialog.show()

    def screen_shot(self, type: str = "scene"):
        """
        Screenshot.

        Arguments:
            type (str) : 'scene' or 'window'
        """
        # image_name = "ISAT-{}-{}.png".format(type, datetime.datetime.now().strftime("%Y%m%d%H%M%S"))
        if self.current_index is not None and self.files_list:
            current_image = self.files_list[self.current_index]
        else:
            current_image = "no_image.jpg"
            if type == "scene":
                print("no image saved.")
                return
        image_name = os.path.splitext(current_image)[0] + ".png"
        screen_shot_dir = os.path.join(os.getcwd(), "screen_shots")
        os.makedirs(screen_shot_dir, exist_ok=True)
        save_path = os.path.join(screen_shot_dir, image_name)
        print(f"save path: {save_path}")

        if type == "scene":
            try:
                self.scene.guide_line_x.setVisible(False)
                self.scene.guide_line_y.setVisible(False)
            except:
                pass
            image = QtGui.QImage(
                self.scene.sceneRect().size().toSize(), QtGui.QImage.Format_ARGB32
            )
            painter = QtGui.QPainter(image)
            self.scene.render(painter)
            painter.end()
            image.save(save_path)
            self.statusbar.showMessage(
                "Save scene screenshot to {}".format(save_path), 3000
            )
            try:
                self.scene.guide_line_x.setVisible(True)
                self.scene.guide_line_y.setVisible(True)
            except:
                pass
        elif type == "window":
            image = QtGui.QImage(self.size(), QtGui.QImage.Format_ARGB32)
            painter = QtGui.QPainter(image)
            self.render(painter)
            painter.end()
            image.save(save_path)
            self.statusbar.showMessage(
                "Save window screenshot to {}".format(save_path), 3000
            )

        else:
            return

    def save_cfg(self, config_file: str):
        """
        Save categories config to disk.

        Arguments:
            config_file (str) : Path to config file.
        """
        # 只保存类别配置
        cfg = {"label": self.cfg.get("label", [])}
        save_config(cfg, config_file)

    def save_software_cfg(self):
        """
        Save all config to disk.
        """
        save_config(self.cfg, self.software_config_file)

    def open_docs(self):
        """Open the docs."""
        try:
            if self.cfg["software"]["language"] == "zh":
                url = "https://isat-sam.readthedocs.io/zh-cn/latest/"
            else:
                url = "https://isat-sam.readthedocs.io/en/latest/"
            QtGui.QDesktopServices.openUrl(QtCore.QUrl(url))

        except Exception:
            pass

    def save_cfg_on_exit(self):
        """Save category config, falling back to the default config if needed.

        The project config file lives inside the opened dataset folder. If that
        folder was renamed, moved or deleted while ISAT was running, writing to
        the stale path raises FileNotFoundError. An unhandled exception in
        closeEvent makes PyQt5 call abort() (Windows exit code 0xC0000409), so
        fall back to the built-in config instead of failing the shutdown.
        """
        config_file = self.config_file or CONFIG_FILE
        config_dir = os.path.dirname(config_file)
        if config_dir and not os.path.isdir(config_dir):
            print(
                "Config folder no longer exists, saving categories to default config: {}".format(
                    CONFIG_FILE
                )
            )
            config_file = CONFIG_FILE
            self.config_file = CONFIG_FILE
        try:
            self.save_cfg(config_file)
        except OSError:
            traceback.print_exc()
            if config_file != CONFIG_FILE:
                self.config_file = CONFIG_FILE
                try:
                    self.save_cfg(CONFIG_FILE)
                except OSError:
                    traceback.print_exc()

    def stop_background_threads(self):
        """Stop helper threads before the window goes away."""
        gpu_thread = getattr(self, "gpu_resource_thread", None)
        if gpu_thread is not None:
            gpu_thread.stop()

    def shutdown(self):
        """Save state and notify plugins exactly once before closing."""
        if self._shutdown_done:
            return
        self._shutdown_done = True

        try:
            self.save_cfg_on_exit()
        except Exception:
            traceback.print_exc()
        try:
            self.save_software_cfg()
        except Exception:
            traceback.print_exc()
        try:
            self.plugin_manager.trigger_application_shutdown()
        except Exception:
            traceback.print_exc()
        try:
            self.stop_background_threads()
        except Exception:
            traceback.print_exc()

    def exit(self):
        self.shutdown()
        self.close()

    def closeEvent(self, a0: QtGui.QCloseEvent):
        # closeEvent is a C++ virtual: an exception escaping it makes PyQt5
        # abort the process (0xC0000409) instead of reporting a Python error.
        try:
            self.shutdown()
        except Exception:
            traceback.print_exc()
        a0.accept()

    def latest_version_tip(self, is_latest_version: bool, latest_version: str):
        """
        Check whether it is the latest version.

        Arguments:
            is_latest_version (bool): Whether it is the latest version.
            latest_version (str): The latest version.
        """
        if not is_latest_version:
            if self.cfg["software"]["language"] == "zh":
                title = ""
                text = f'<html><head/><body><p align="center">新版本<b>{latest_version}</b>已发布!</p><p align="center">请在<a href="https://github.com/yatengLG/ISAT_with_segment_anything/releases">Github</a>上查看更新内容</p></body></html>'
            else:
                title = ""
                text = f'<html><head/><body><p align="center">New version <b>{latest_version}</b> released!</p><p align="center">Check the update content on <a href="https://github.com/yatengLG/ISAT_with_segment_anything/releases">Github</a></p></body></html>'

            QtWidgets.QMessageBox.information(self, title, text)

    @staticmethod
    def create_desktop_shortcut():
        import sys

        desktop_path = os.path.join(os.path.expanduser("~"), "Desktop")
        python_path = sys.executable
        pkg_root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
        )
        main_path = os.path.join(pkg_root, "ISAT/main.py")
        icon_path = os.path.join(pkg_root, "ISAT/ISAT_new_64.svg")

        if osplatform == "Windows":
            try:
                with open(os.path.join(desktop_path, "ISAT.bat"), "w") as f:
                    f.write(
                        """@echo off
set PROJECT_ROOT="{}"
cd /d %PROJECT_ROOT%
set PYTHONPATH=%PROJECT_ROOT%;%PYTHONPATH%

{} {}
                    """.format(
                            pkg_root, python_path, main_path
                        )
                    )
            except Exception as e:
                print("Create app shortcut error: {}".format(e))

        elif osplatform == "Linux":
            try:
                with open(
                    os.path.join(
                        os.path.expanduser("~"),
                        ".local/share/applications/ISAT.desktop",
                    ),
                    "w",
                ) as f:
                    f.write(
                        """[Desktop Entry]
Name=ISAT
Type=Application
Comment=ISAT with segment anything
Exec=env PYTHONPATH={} {} {}
Terminal=false
Icon={}
Categories=Development;System;
                    """.format(
                            pkg_root, python_path, main_path, icon_path
                        )
                    )
            except Exception as e:
                print("Create app shortcut error: {}".format(e))

        elif osplatform == "Darwin":
            pass
        else:
            pass

    def init_connect(self):
        self.actionImages_dir.triggered.connect(self.open_dir)
        self.actionLabel_dir.triggered.connect(self.save_dir)
        self.actionVideo_segment.triggered.connect(
            functools.partial(self.seg_video_start, None)
        )
        self.actionVideo_segment_once.triggered.connect(
            functools.partial(self.seg_video_start, 1)
        )
        self.actionVideo_segment_five_times.triggered.connect(
            functools.partial(self.seg_video_start, 5)
        )

        self.actionPrev_image.triggered.connect(self.prev_image)
        self.actionNext_image.triggered.connect(self.next_image)
        self.actionSetting.triggered.connect(self.setting)
        self.actionExit.triggered.connect(self.exit)

        self.actionSegment_anything_point.triggered.connect(
            self.scene.start_segment_anything
        )
        self.actionSegment_anything_box.triggered.connect(
            self.scene.start_segment_anything_box
        )
        self.actionPolygon.triggered.connect(self.scene.start_draw_polygon)
        self.actionObb.triggered.connect(self.scene.start_draw_obb)
        self.actionRepaint.triggered.connect(self.scene.change_mode_to_repaint)
        self.actionCancel.triggered.connect(self.scene.cancel_draw)
        self.actionBackspace.triggered.connect(self.scene.backspace)
        self.actionFinish.triggered.connect(self.scene.finish_draw)

        self.actionUndo.triggered.connect(self.undo_stack.undo)
        self.actionRedo.triggered.connect(self.undo_stack.redo)
        # 选中状态变化时更新 OBB 操作提示
        self.scene.selectionChanged.connect(self.update_obb_hint)
        self.actionUndo_history.toggled.connect(self.undo_dock.setVisible)
        # enable 状态同步
        self.undo_stack.canUndoChanged.connect(self.actionUndo.setEnabled)
        self.undo_stack.canRedoChanged.connect(self.actionRedo.setEnabled)
        # 撤销回到上次保存点时清除"未保存"标记
        self.undo_stack.cleanChanged.connect(self.on_undo_stack_clean_changed)
        self.actionUndo.setEnabled(self.undo_stack.canUndo())
        self.actionRedo.setEnabled(self.undo_stack.canRedo())

        self.actionEdit.triggered.connect(self.scene.edit_polygon)
        self.actionDelete.triggered.connect(self.scene.delete_selected_graph)
        self.actionSave.triggered.connect(self.save)
        self.actionTo_top.triggered.connect(self.scene.move_polygon_to_top)
        self.actionTo_bottom.triggered.connect(self.scene.move_polygon_to_bottom)
        self.actionCopy.triggered.connect(self.scene.copy_item)
        self.actionUnion.triggered.connect(self.scene.polygons_union)
        self.actionSubtract.triggered.connect(self.scene.polygons_difference)
        self.actionIntersect.triggered.connect(self.scene.polygons_intersection)
        self.actionExclude.triggered.connect(self.scene.polygons_symmetric_difference)

        self.actionPrev_group.triggered.connect(self.annos_dock_widget.go_to_prev_group)
        self.actionNext_group.triggered.connect(self.annos_dock_widget.go_to_next_group)
        self.actionZoom_in.triggered.connect(self.view.zoom_in)
        self.actionZoom_out.triggered.connect(self.view.zoom_out)
        self.actionFit_window.triggered.connect(self.view.zoomfit)
        self.actionBit_map.triggered.connect(self.change_bit_map)
        self.actionVisible.triggered.connect(
            functools.partial(self.set_labels_visible, None)
        )
        self.actionScene_shot.triggered.connect(
            functools.partial(self.screen_shot, "scene")
        )
        self.actionWindow_shot.triggered.connect(
            functools.partial(self.screen_shot, "window")
        )

        self.actionModel_manage.triggered.connect(self.model_manage)
        self.actionModel_manage.setStatusTip(CHECKPOINT_PATH)

        self.actionRemote_SAM.triggered.connect(self.remote_sam)

        self.actionPlugins.triggered.connect(self.plugin_manager_dialog.show)
        self.actionConverter.triggered.connect(self.converter)
        self.actionOBBConverter.triggered.connect(self.obb_converter)
        self.actionVideo_to_frames.triggered.connect(self.video2frames)
        self.actionAuto_segment_with_bounding_box.triggered.connect(self.auto_segment)
        self.actionProcess_EXIF_tag.triggered.connect(self.process_exif)
        self.actionAnnotation_data_tools.triggered.connect(self.annotation_stats)
        self.actionShortcut.triggered.connect(self.shortcut)
        self.actionAbout.triggered.connect(self.about)

        self.actionLanguage.triggered.connect(self.change_language)
        self.actionDocs.triggered.connect(self.open_docs)
        self.actionCreate_a_desktop_shortcut.triggered.connect(
            self.create_desktop_shortcut
        )

        self.annos_dock_widget.listWidget.doubleClicked.connect(self.scene.edit_polygon)

    def reset_action(self):
        self.actionPrev_image.setEnabled(False)
        self.actionNext_image.setEnabled(False)
        self.actionSegment_anything_point.setEnabled(False)
        self.actionSegment_anything_box.setEnabled(False)
        self.actionPolygon.setEnabled(False)
        self.actionObb.setEnabled(False)
        self.actionRepaint.setEnabled(False)
        self.actionVideo_segment.setEnabled(False)
        self.actionVideo_segment_once.setEnabled(False)
        self.actionVideo_segment_five_times.setEnabled(False)
        self.actionEdit.setEnabled(False)
        self.actionDelete.setEnabled(False)
        self.actionSave.setEnabled(False)
        self.actionTo_top.setEnabled(False)
        self.actionTo_bottom.setEnabled(False)
        self.actionBit_map.setChecked(False)
        self.actionBit_map.setEnabled(False)
        self.actionCopy.setEnabled(False)
        self.actionUnion.setEnabled(False)
        self.actionSubtract.setEnabled(False)
        self.actionIntersect.setEnabled(False)
        self.actionExclude.setEnabled(False)
