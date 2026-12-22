# -*- coding: utf-8 -*-
# @Author  : LG
import math  # 用于角度约束计算
import time  # 拖动鼠标描点

import cv2
import numpy as np
import shapely
from PIL import Image
from PyQt5 import QtCore, QtGui, QtWidgets

from ISAT.configs import CONTOURMode, CONTOURMethod, DRAWMode, STATUSMode
from ISAT.utils.dicom import load_dcm_as_image
from ISAT.widgets.polygon import (
    Line,
    OBB,
    Polygon,
    PolygonVertex,
    PromptPoint,
    PromptRect,
    edge_pen,
)
from ISAT.widgets.undo_commands import (
    SceneStateCommand,
    ShapeStateCommand,
    _scene_snapshots_match,
    _snapshots_match,
    snapshot_all_shapes,
    snapshot_shape,
)


# ============================================================
#  OBB 旋转（Alt + 拖动）
# ============================================================

# 激活旋转的修饰键。Alt 在场景里没有其它用途，不会与
# Ctrl+点击（多选）、Shift+拖动（约束角度）冲突。
# 注意：KDE 默认 Alt+拖动 = 移动窗口，Linux 用户若冲突可改这里
# （例如换成 QtCore.Qt.KeyboardModifier.MetaModifier）。
OBB_ROTATE_MODIFIER = QtCore.Qt.KeyboardModifier.AltModifier
# 旋转时按住 Shift 的吸附步长
OBB_ROTATE_SNAP_STEP = math.radians(15)


def _normalize_angle_diff(a: float, b: float) -> float:
    """Return ``a - b`` wrapped into ``[-π, π]`` (robust across the ±π seam)."""
    diff = (a - b) % (2 * math.pi)
    if diff > math.pi:
        diff -= 2 * math.pi
    return diff


# shapely 方法名 -> 撤销历史里显示的操作名
BOOL_OP_TEXTS = {
    "union": "Union",
    "difference": "Subtract",
    "intersection": "Intersect",
    "symmetric_difference": "Exclude",
}


class AnnotationScene(QtWidgets.QGraphicsScene):
    """
    Annotation Scene.

    Arguments:
        mainwindow (ISAT.widgets.mainwindow.MainWindow): ISAT main window

    Attributes:
        image_item (QtWidgets.QGraphicsPixmapItem): Image pixmap item.
        mask_item (QtWidgets.QGraphicsPixmapItem): SAM mask pixmap item.
        image_data (np.ndarray): Image data.
        current_graph (Polygon): The polygon being annotated.
        prompt_box_item (PromptRect): The box for SAM box prompt.
        repaint_line_item (Line): The line for repaint mode.
        mode (STATUSMode): STATUSMode. eg: CREATE, VIEW, EDIT, REPAINT.
        draw_mode (ISAT.configs.DRAWMode): draw mode.eg:POLYGON, SEGMENTANYTHING_POINT, SEGMENTANYTHING_BOX
        contour_mode (CONTOURMode): The mode for convert sam mask to polygon.
        prompt_point_positions (list): The click points for sam point prompt.
        prompt_point_labels (list): The tag for sam point prompt.
        prompt_point_items (list[PromptPoint, ...]): The prompt points for sam point prompt.
        mask (np.ndarray): The mask output by sam model.
        mask_alpha (float): The alpha value for the mask.
        guide_line_x (QtWidgets.QGraphicsLineItem): The guideline.
        guide_line_y (QtWidgets.QGraphicsLineItem):The guideline.

        last_draw_time: Counter for the dragging annotation method, used by draw polygon and repaint.
        draw_interval (float): Interval for the dragging annotation method.
        pressed (bool): The tag for mouse pressed.

        selected_polygons_list (list): The list of polygons selected.

        repaint_start_vertex (PolygonVertex): The start vertex for repaint.
        repaint_end_vertex (PolygonVertex): The end vertex for repaint.
        hovered_vertex (PolygonVertex): The hovered vertex for repaint.
    """

    def __init__(self, mainwindow):
        super(AnnotationScene, self).__init__()
        self.mainwindow = mainwindow
        self.image_item: QtWidgets.QGraphicsPixmapItem = None
        self.mask_item: QtWidgets.QGraphicsPixmapItem = None
        self.image_data = None
        self.current_graph: Polygon = None

        self.mode = STATUSMode.VIEW
        self.draw_mode = DRAWMode.SEGMENTANYTHING_POINT   # 默认使用segment anything进行快速标注
        self.contour_mode = CONTOURMode.SAVE_EXTERNAL   # 默认SAM只保留外轮廓
        self.contour_method = CONTOURMethod.SIMPLE  # 默认使用Simple

        # for point prompt
        self.prompt_point_positions = []
        self.prompt_point_labels = []
        self.prompt_point_items = []

        # for box prompt
        self.prompt_box_item: PromptRect = None

        # for visual prompt
        self.prompt_visual_current_item: PromptRect = None  # 当前正在绘制的矩形
        self.prompt_visual_current_label: bool = True # 当前正在绘制的矩形类型
        self.prompt_visual_items = []   # 存储已添加的矩形item
        self.prompt_visual_labels = []  # 存储已添加的矩形类型

        # repaint line item
        self.repaint_line_item: Line = None

        self.mask: np.ndarray = None
        self.mask_alpha = 0.5

        self.guide_line_x: QtWidgets.QGraphicsLineItem = None
        self.guide_line_y: QtWidgets.QGraphicsLineItem = None

        # 拖动鼠标描点
        self.last_draw_time = time.time()
        self.draw_interval = 0.15
        self.pressed = False

        # 按键状态
        self.shift_pressed = False
        self.ctrl_pressed = False

        #
        self.selected_polygons_list = list()

        self.repaint_start_vertex: PolygonVertex = None
        self.repaint_end_vertex: PolygonVertex = None
        self.hovered_vertex: PolygonVertex = None

        # undo 拖动捕获：按下时记下被拖形状（可多选）的 scene 快照，
        # 松开时逐个对比，变化的形状合成一步撤销
        self._undo_press_shapes = []
        self._undo_press_snapshots = []

        # OBB 旋转会话（Alt + 拖动）。会话期间由本类独占处理鼠标事件，
        # 不进入 Qt 的默认（选中/移动/顶点拖动）分支。
        self._rotate_obb = None  # 被抓住的那个 OBB（提供中心与角度基准）
        self._rotate_obbs = []  # 一起旋转的 OBB（多选时各绕自身中心）
        self._rotate_center = None  # 旋转中心（场景坐标）
        self._rotate_start_angle = 0.0  # 起始角度（第一条边方向）
        self._rotate_total = 0.0  # 鼠标驱动的累计角度（未吸附）
        self._rotate_last_mouse_angle = 0.0
        self._rotate_shift = False  # 上一帧是否按住 Shift
        self._rotate_changed = False
        self._rotate_undo_before = []  # [(obb, snapshot)] 旋转前快照

    def load_image(self, image_path: str):
        """
        Load image.

        :param image_path: The image path.
        :return:
        """
        self.clear()
        self.guide_line_x = None
        self.guide_line_y = None
        if self.mainwindow.use_segment_anything:
            self.mainwindow.segany.reset_image()

        if image_path.lower().endswith(".dcm"):
            image = load_dcm_as_image(image_path)
        else:
            image = Image.open(image_path)
        if self.mainwindow.can_be_annotated:
            image = image.convert("RGB")
        self.image_data = np.array(image)
        self.image_item = QtWidgets.QGraphicsPixmapItem()
        self.image_item.setZValue(0)
        self.addItem(self.image_item)
        self.mask_item = QtWidgets.QGraphicsPixmapItem()
        self.mask_item.setZValue(1)
        self.addItem(self.mask_item)

        height, width, channel = self.image_data.shape
        bytes_per_line = channel * width
        q_image = QtGui.QImage(
            self.image_data.tobytes(),
            width,
            height,
            bytes_per_line,
            QtGui.QImage.Format_RGB888,
        )
        self.image_item.setPixmap(QtGui.QPixmap.fromImage(q_image))
        # self.image_item.setPixmap(QtGui.QPixmap(image_path))
        self.setSceneRect(self.image_item.boundingRect())
        self.change_mode_to_view()

    def unload_image(self):
        """Unload image and clear scene."""
        self.clear()
        self.guide_line_x = None
        self.guide_line_y = None
        self.setSceneRect(QtCore.QRectF())
        self.mainwindow.polygons.clear()
        self.image_item = None
        self.mask_item = None
        self.current_graph = None

    def change_mode_to_create(self):
        """Change to create mode."""
        if self.image_item is None:
            return
        self.mode = STATUSMode.CREATE
        if self.image_item is not None:
            self.image_item.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.CrossCursor))
        self.mainwindow.actionPrev_image.setEnabled(False)
        self.mainwindow.actionNext_image.setEnabled(False)

        self.mainwindow.actionSegment_anything_point.setEnabled(False)
        self.mainwindow.actionSegment_anything_box.setEnabled(False)
        self.mainwindow.actionPolygon.setEnabled(False)
        self.mainwindow.actionObb.setEnabled(False)
        self.mainwindow.actionBackspace.setEnabled(True)
        self.mainwindow.actionFinish.setEnabled(True)
        self.mainwindow.actionCancel.setEnabled(True)

        self.mainwindow.actionTo_top.setEnabled(False)
        self.mainwindow.actionTo_bottom.setEnabled(False)
        self.mainwindow.actionEdit.setEnabled(False)
        self.mainwindow.actionCopy.setEnabled(False)
        self.mainwindow.actionUnion.setEnabled(False)
        self.mainwindow.actionSubtract.setEnabled(False)
        self.mainwindow.actionIntersect.setEnabled(False)
        self.mainwindow.actionExclude.setEnabled(False)
        self.mainwindow.actionDelete.setEnabled(False)
        self.mainwindow.actionSave.setEnabled(False)
        self.mainwindow.actionVisible.setEnabled(True)

        self.mainwindow.annos_dock_widget.setEnabled(False)
        self.mainwindow.actionRepaint.setEnabled(False)

        self.mainwindow.modeState.setText("C")
        self.mainwindow.modeState.setStatusTip(
            QtCore.QCoreApplication.translate("MainWindow", "Create mode.")
        )
        self.mainwindow.modeState.setStyleSheet(
            """
            background-color: #6CAB74;
            border-radius : 5px; 
            color: white;
        """
        )

    def change_mode_to_view(self):
        """Change to view mode."""
        self.mode = STATUSMode.VIEW
        if self.image_item is not None:
            self.image_item.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.ArrowCursor))

        self.mainwindow.actionPrev_image.setEnabled(True)
        self.mainwindow.actionNext_image.setEnabled(True)
        self.mainwindow.SeganyEnabled()
        self.mainwindow.actionPolygon.setEnabled(self.mainwindow.can_be_annotated)
        self.mainwindow.actionObb.setEnabled(self.mainwindow.can_be_annotated)
        self.mainwindow.actionBackspace.setEnabled(False)
        self.mainwindow.actionFinish.setEnabled(False)
        self.mainwindow.actionCancel.setEnabled(True)

        self.mainwindow.actionTo_top.setEnabled(False)
        self.mainwindow.actionTo_bottom.setEnabled(False)
        self.mainwindow.actionEdit.setEnabled(False)
        self.mainwindow.actionCopy.setEnabled(False)
        self.mainwindow.actionUnion.setEnabled(False)
        self.mainwindow.actionSubtract.setEnabled(False)
        self.mainwindow.actionIntersect.setEnabled(False)
        self.mainwindow.actionExclude.setEnabled(False)
        self.mainwindow.actionDelete.setEnabled(False)
        self.mainwindow.actionSave.setEnabled(self.mainwindow.can_be_annotated)
        self.mainwindow.actionVisible.setEnabled(True)
        self.mainwindow.actionRepaint.setEnabled(True)

        self.mainwindow.annos_dock_widget.setEnabled(True)

        self.mainwindow.modeState.setText("V")
        self.mainwindow.modeState.setStatusTip(
            QtCore.QCoreApplication.translate("MainWindow", "View mode.")
        )
        self.mainwindow.modeState.setStyleSheet(
            """
            background-color: #70AEFF;
            border-radius : 5px; 
            color: white;
        """
        )

    def change_mode_to_edit(self):
        """Change to edit mode."""
        self.mode = STATUSMode.EDIT
        if self.image_item is not None:
            self.image_item.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.CrossCursor))

        self.mainwindow.actionPrev_image.setEnabled(False)
        self.mainwindow.actionNext_image.setEnabled(False)

        self.mainwindow.actionSegment_anything_point.setEnabled(False)
        self.mainwindow.actionSegment_anything_box.setEnabled(False)
        self.mainwindow.actionPolygon.setEnabled(False)
        self.mainwindow.actionObb.setEnabled(False)
        self.mainwindow.actionBackspace.setEnabled(False)
        self.mainwindow.actionFinish.setEnabled(False)
        self.mainwindow.actionCancel.setEnabled(True)

        self.mainwindow.actionTo_top.setEnabled(True)
        self.mainwindow.actionTo_bottom.setEnabled(True)
        self.mainwindow.actionEdit.setEnabled(True)
        self.mainwindow.actionCopy.setEnabled(True)
        self.mainwindow.actionUnion.setEnabled(True)
        self.mainwindow.actionSubtract.setEnabled(True)
        self.mainwindow.actionIntersect.setEnabled(True)
        self.mainwindow.actionExclude.setEnabled(True)
        self.mainwindow.actionDelete.setEnabled(True)
        self.mainwindow.actionSave.setEnabled(True)
        self.mainwindow.actionVisible.setEnabled(True)
        self.mainwindow.actionRepaint.setEnabled(False)

        self.mainwindow.modeState.setText("E")
        self.mainwindow.modeState.setStatusTip(
            QtCore.QCoreApplication.translate("MainWindow", "Edit mode.")
        )
        self.mainwindow.modeState.setStyleSheet(
            """
            background-color: #51C0CF;
            border-radius : 5px; 
            color: white;
        """
        )

    def change_mode_to_repaint(self):
        """Change to repaint mode."""
        self.mode = STATUSMode.REPAINT
        self.repaint_start_vertex = None
        self.repaint_end_vertex = None
        if self.repaint_line_item is None:
            self.repaint_line_item = Line()  # 重绘部分，由起始点开始的线段显示
            self.addItem(self.repaint_line_item)

        if self.image_item is not None:
            self.image_item.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.CrossCursor))

        self.mainwindow.actionPrev_image.setEnabled(False)
        self.mainwindow.actionNext_image.setEnabled(False)

        self.mainwindow.actionSegment_anything_point.setEnabled(False)
        self.mainwindow.actionSegment_anything_box.setEnabled(False)
        self.mainwindow.actionPolygon.setEnabled(False)
        self.mainwindow.actionObb.setEnabled(False)
        self.mainwindow.actionBackspace.setEnabled(True)
        self.mainwindow.actionFinish.setEnabled(False)
        self.mainwindow.actionCancel.setEnabled(True)

        self.mainwindow.actionTo_top.setEnabled(False)
        self.mainwindow.actionTo_bottom.setEnabled(False)
        self.mainwindow.actionEdit.setEnabled(False)
        self.mainwindow.actionCopy.setEnabled(False)
        self.mainwindow.actionUnion.setEnabled(False)
        self.mainwindow.actionSubtract.setEnabled(False)
        self.mainwindow.actionIntersect.setEnabled(False)
        self.mainwindow.actionExclude.setEnabled(False)
        self.mainwindow.actionDelete.setEnabled(False)
        self.mainwindow.actionSave.setEnabled(True)
        self.mainwindow.actionVisible.setEnabled(False)
        self.mainwindow.actionRepaint.setEnabled(False)

        self.mainwindow.modeState.setText("R")
        self.mainwindow.modeState.setStatusTip(
            QtCore.QCoreApplication.translate("MainWindow", "Repaint mode.")
        )
        self.mainwindow.modeState.setStyleSheet(
            """
            background-color: #CF84CF;
            border-radius : 5px; 
            color: white;
        """
        )

    def change_contour_mode_to_save_all(self):
        """Change to save all contour mode for convert mask to polygons."""
        self.contour_mode = CONTOURMode.SAVE_ALL

    def change_contour_mode_to_save_max_only(self):
        """Change to save max contour mode for convert mask to polygons."""
        self.contour_mode = CONTOURMode.SAVE_MAX_ONLY

    def change_contour_mode_to_save_external(self):
        """Change to save external contour mode for convert mask to polygons."""
        self.contour_mode = CONTOURMode.SAVE_EXTERNAL

    def change_contour_method_to_simple(self):
        self.contour_method = CONTOURMethod.SIMPLE

    def change_contour_method_to_tc89_kcos(self):
        self.contour_method = CONTOURMethod.TC89_KCOS

    def change_contour_method_to_none(self):
        self.contour_method = CONTOURMethod.NONE

    def start_segment_anything(self):
        """Start segmenting anything with point prompt."""
        self.draw_mode = DRAWMode.SEGMENTANYTHING_POINT
        self.start_draw()

    def start_segment_anything_box(self):
        """Start segmenting anything with box prompt."""
        if self.prompt_box_item is not None:
            try:
                self.prompt_box_item.delete()
                self.removeItem(self.prompt_box_item)
            finally:
                self.prompt_box_item = None

        self.prompt_box_item = PromptRect()
        self.prompt_box_item.setZValue(2)
        self.addItem(self.prompt_box_item)

        self.draw_mode = DRAWMode.SEGMENTANYTHING_BOX
        self.start_draw()

    def start_segment_anything_visual(self, positive: bool=True):
        """Start segmenting anything with visual prompt."""
        if self.mainwindow.current_index is None:
            return

        if self.prompt_visual_current_item is not None:
            try:
                self.prompt_visual_current_item.delete()
                self.removeItem(self.prompt_visual_current_item)
            finally:
                self.prompt_visual_current_item = None

        self.prompt_visual_current_item = PromptRect()
        self.prompt_visual_current_item.setZValue(2)
        # cosmetic pen：预览框线宽固定 1 设备像素（PromptRect 自带 pen 会被这里覆盖）
        self.prompt_visual_current_item.setPen(
            edge_pen(
                QtGui.QColor("#00ff00" if positive else "#ff0000"),
                QtCore.Qt.PenStyle.DotLine,
            )
        )
        self.prompt_visual_current_label = positive
        self.addItem(self.prompt_visual_current_item)

        self.draw_mode = DRAWMode.SEGMENTANYTHING_VISUAL
        self.start_draw()

    def start_draw_polygon(self):
        """Start drawing polygon."""
        self.draw_mode = DRAWMode.POLYGON
        self.start_draw()

    def start_draw_obb(self):
        """Start drawing oriented bounding box (OBB)."""
        self.draw_mode = DRAWMode.OBB
        self.start_draw()

    def start_draw(self):
        """Try change to create mode and add a empty polygon for annotation ops."""
        # 只有view模式时，才能切换create模式
        if self.mode != STATUSMode.VIEW:
            return

        self.mainwindow.plugin_manager.trigger_before_annotation_start()

        # 否则，切换到绘图模式
        self.change_mode_to_create()
        if self.mainwindow.cfg["software"]["create_mode_invisible_polygon"]:
            self.mainwindow.set_labels_visible(False)

        # 绘图模式
        if self.mode == STATUSMode.CREATE:
            if self.draw_mode == DRAWMode.OBB:
                self.current_graph = OBB()
            else:
                self.current_graph = Polygon()
            self.current_graph.hover_alpha = int(
                self.mainwindow.cfg["software"]["polygon_alpha_hover"] * 255
            )
            self.current_graph.nohover_alpha = int(
                self.mainwindow.cfg["software"]["polygon_alpha_no_hover"] * 255
            )
            color = self.current_graph.color
            color.setAlpha(self.current_graph.hover_alpha)
            self.current_graph.setBrush(color)
            self.addItem(self.current_graph)

    def finish_draw(self):
        """Finish annotation. Convert mask to polygons when using sam, if the number of vertices less than 3, delete polygon."""

        category = self.mainwindow.current_category
        group = self.mainwindow.current_group
        is_crowd = False
        note = ""

        if (
            self.draw_mode == DRAWMode.SEGMENTANYTHING_POINT
            or self.draw_mode == DRAWMode.SEGMENTANYTHING_BOX
        ):
            # mask to polygon
            # --------------
            if self.mask is not None:
                mask = self.mask

                contours, hierarchy = self.mainwindow.mask_to_polygon(mask)

                for index, contour in enumerate(contours):

                    if self.current_graph is None:
                        self.current_graph = Polygon()
                        self.addItem(self.current_graph)

                    self.current_graph.hover_alpha = int(
                        self.mainwindow.cfg["software"]["polygon_alpha_hover"] * 255
                    )
                    self.current_graph.nohover_alpha = int(
                        self.mainwindow.cfg["software"]["polygon_alpha_no_hover"] * 255
                    )

                    if len(contour) < 3:
                        continue
                    for point in contour:
                        x, y = point[0]
                        x = max(0.1, x)
                        y = max(0.1, y)
                        self.current_graph.addPoint(QtCore.QPointF(x, y))

                    if (
                        self.contour_mode == CONTOURMode.SAVE_ALL
                        and hierarchy[0][index][3] != -1
                    ):
                        # 保存所有轮廓，且当前轮廓为子轮廓，则自轮廓类别设置为背景
                        category = "__background__"
                        group = 0
                    else:
                        category = self.mainwindow.current_category
                        group = self.mainwindow.current_group

                    self.current_graph.set_drawed(
                        category,
                        group,
                        is_crowd,
                        note,
                        QtGui.QColor(
                            self.mainwindow.category_color_dict.get(category, "#6F737A")
                        ),
                        len(self.mainwindow.polygons) + 1,
                    )

                    # 添加新polygon
                    self.mainwindow.polygons.append(self.current_graph)
                    self.mainwindow.annos_dock_widget.listwidget_add_polygon(
                        self.current_graph
                    )
                    self._undo_push_add(self.current_graph)

                    self.current_graph = None
                if self.mainwindow.group_select_mode == "auto":
                    self.mainwindow.current_group += 1
                    self.mainwindow.categories_dock_widget.lineEdit_currentGroup.setText(
                        str(self.mainwindow.current_group)
                    )
                self.mask = None
        elif self.draw_mode == DRAWMode.POLYGON:
            if self.current_graph is None or len(self.current_graph.points) < 1:
                return

            # 移除鼠标移动点
            self.current_graph.removePoint(len(self.current_graph.points) - 1)

            # 单点，删除
            if len(self.current_graph.points) < 2:
                self.current_graph.delete()
                self.removeItem(self.current_graph)

                self.change_mode_to_view()
                if self.mainwindow.cfg["software"]["create_mode_invisible_polygon"]:
                    self.mainwindow.set_labels_visible(True)

                return

            # 两点，默认矩形
            if len(self.current_graph.points) == 2:
                first_point = self.current_graph.points[0]
                last_point = self.current_graph.points[-1]
                self.current_graph.removePoint(len(self.current_graph.points) - 1)
                self.current_graph.addPoint(
                    QtCore.QPointF(first_point.x(), last_point.y())
                )
                self.current_graph.addPoint(last_point)
                self.current_graph.addPoint(
                    QtCore.QPointF(last_point.x(), first_point.y())
                )

            # 设置polygon 属性
            self.current_graph.set_drawed(
                category,
                group,
                is_crowd,
                note,
                QtGui.QColor(
                    self.mainwindow.category_color_dict.get(category, "#6F737A")
                ),
                len(self.mainwindow.polygons) + 1,
            )
            if self.mainwindow.group_select_mode == "auto":
                self.mainwindow.current_group += 1
                self.mainwindow.categories_dock_widget.lineEdit_currentGroup.setText(
                    str(self.mainwindow.current_group)
                )

            # 添加新polygon
            self.mainwindow.polygons.append(self.current_graph)
            self.mainwindow.annos_dock_widget.listwidget_add_polygon(self.current_graph)
            self._undo_push_add(self.current_graph)

        elif self.draw_mode == DRAWMode.OBB:
            if self.current_graph is None:
                return

            graph = self.current_graph

            if graph.is_drawing:
                # User pressed Finish before the 3rd click.
                # If we have 2 anchors + trailing point → complete now.
                if len(graph.points) == 3:
                    if graph._complete_rectangle():
                        graph.redraw()
                        graph.is_drawing = False
                        graph.area = graph.calculate_area()
                    # else: degenerate first edge → keep is_drawing True so the
                    # shape falls through to the len<4 discard branch below.
                else:
                    # Too few points — discard
                    graph.delete()
                    self.removeItem(graph)
                    self.change_mode_to_view()
                    if self.mainwindow.cfg["software"]["create_mode_invisible_polygon"]:
                        self.mainwindow.set_labels_visible(True)
                    return

            if len(graph.points) < 4:
                graph.delete()
                self.removeItem(graph)
                self.change_mode_to_view()
                if self.mainwindow.cfg["software"]["create_mode_invisible_polygon"]:
                    self.mainwindow.set_labels_visible(True)
                return

            graph.set_drawed(
                category,
                group,
                is_crowd,
                note,
                QtGui.QColor(
                    self.mainwindow.category_color_dict.get(category, "#6F737A")
                ),
                len(self.mainwindow.polygons) + 1,
            )
            if self.mainwindow.group_select_mode == "auto":
                self.mainwindow.current_group += 1
                self.mainwindow.categories_dock_widget.lineEdit_currentGroup.setText(
                    str(self.mainwindow.current_group)
                )

            self.mainwindow.polygons.append(graph)
            self.mainwindow.annos_dock_widget.listwidget_add_polygon(graph)
            self._undo_push_add(graph)

        # 选择类别
        # self.mainwindow.category_choice_widget.load_cfg()
        # self.mainwindow.category_choice_widget.show()

        self.current_graph = None

        self._clear_prompts()

        self.change_mode_to_view()
        if self.mainwindow.cfg["software"]["create_mode_invisible_polygon"]:
            self.mainwindow.set_labels_visible(True)

        self.update_mask()

        self.mainwindow.plugin_manager.trigger_after_annotation_created()

    def _clear_prompts(self):
        """Clear all prompt items (box, point, visual)."""
        # prompt box clear
        if self.prompt_box_item is not None:
            self.prompt_box_item.delete()
            self.removeItem(self.prompt_box_item)
            self.prompt_box_item = None

        # prompt point clear
        self.prompt_point_positions.clear()
        self.prompt_point_labels.clear()
        for prompt_point_item in self.prompt_point_items:
            try:
                self.removeItem(prompt_point_item)
            finally:
                del prompt_point_item
        self.prompt_point_items.clear()

        # visual prompt clear
        if self.prompt_visual_current_item is not None:
            self.prompt_visual_current_item.delete()
            self.removeItem(self.prompt_visual_current_item)
            self.prompt_visual_current_item = None
        for prompt_visual_item in self.prompt_visual_items:
            try:
                prompt_visual_item.delete()
                self.removeItem(prompt_visual_item)
            finally:
                del prompt_visual_item
        self.prompt_visual_items.clear()
        self.prompt_visual_labels.clear()

    def cancel_draw(self):
        """Cancel draw. Remove the drawing polygons and masks, prompt points, prompt box eg."""
        if self.mode == STATUSMode.CREATE:
            if self.current_graph is not None:
                self.current_graph.delete()  # 清除所有路径
                self.removeItem(self.current_graph)
                self.current_graph = None
        if self.mode == STATUSMode.REPAINT:
            if self.repaint_line_item is not None:
                self.repaint_line_item.delete()
                self.removeItem(self.repaint_line_item)
                self.repaint_line_item = None
        if self.mode == STATUSMode.EDIT:
            for item in self.selectedItems():
                item.setSelected(False)

        self._clear_prompts()

        self.change_mode_to_view()
        if self.mainwindow.cfg["software"]["create_mode_invisible_polygon"]:
            self.mainwindow.set_labels_visible(True)

        self.update_mask()

    def _push_obb_rotate_commands(self, changed):
        """Push the result of one rotation gesture.

        One command for a single OBB; a macro when several OBBs were rotated
        together, so a single Ctrl+Z reverts the whole gesture.
        """
        stack = self.mainwindow.undo_stack
        if len(changed) == 1:
            obb, before, after = changed[0]
            stack.push(ShapeStateCommand(self, "Rotate OBB", obb, before, after))
            return
        stack.beginMacro("Rotate {} OBBs".format(len(changed)))
        for obb, before, after in changed:
            stack.push(ShapeStateCommand(self, "Rotate OBB", obb, before, after))
        stack.endMacro()

    # ------------------------------------------------------------
    #  OBB 旋转：Alt + 拖动（各绕自身中心）
    # ------------------------------------------------------------

    def _try_start_obb_rotate(self, event, pos) -> bool:
        """Start an Alt+drag rotation session; return True when it took over.

        Grabbing the shape body keeps the target large — no small handle to
        find.  The session owns the mouse until release, so neither Qt's
        default move/select handling nor the undo drag-capture runs.
        """
        if self.mode not in (STATUSMode.VIEW, STATUSMode.EDIT):
            return False
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            return False
        if not (event.modifiers() & OBB_ROTATE_MODIFIER):
            return False
        if self.mainwindow.polygon_locked:
            return False

        item = self.itemAt(pos, QtGui.QTransform())
        if isinstance(item, OBB):
            obb = item
        elif isinstance(item, PolygonVertex) and isinstance(item.parent_shape, OBB):
            obb = item.parent_shape
        else:
            return False
        if obb.is_drawing or obb not in self.mainwindow.polygons:
            return False

        # 多选时：抓住的 OBB 若在选中集合内，则整个选中集合一起转
        # （各自绕自身中心，相对朝向保持不变）
        targets = [obb]
        if obb in self.selected_polygons_list:
            targets += [
                shape
                for shape in self.selected_polygons_list
                if shape is not obb and isinstance(shape, OBB) and not shape.is_drawing
            ]

        center = obb.mapToScene(obb.center)
        self._rotate_obb = obb
        self._rotate_obbs = targets
        self._rotate_center = center
        self._rotate_start_angle = obb.angle
        self._rotate_total = 0.0
        self._rotate_last_mouse_angle = math.atan2(
            pos.y() - center.y(), pos.x() - center.x()
        )
        self._rotate_shift = False
        self._rotate_changed = False
        # undo：记录本次旋转涉及的全部形状修改前快照（松开时合成一步）
        self._rotate_undo_before = [
            (target, snapshot_shape(target)) for target in targets
        ]
        # 本次按下不参与“移动”的 undo 捕获
        self._undo_press_shapes = []
        self._undo_press_snapshots = []
        event.accept()  # 通知 view 事件已处理，维持鼠标抓取
        return True

    def _update_obb_rotate(self, event, pos):
        """Apply one rotation step while dragging (Shift snaps to 15°)."""
        center = self._rotate_center
        mouse_angle = math.atan2(pos.y() - center.y(), pos.x() - center.x())
        increment = _normalize_angle_diff(mouse_angle, self._rotate_last_mouse_angle)
        self._rotate_last_mouse_angle = mouse_angle
        self._rotate_total += increment

        shift = bool(event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier)
        if shift:
            if not self._rotate_shift:
                # 刚按下 Shift：以当前实际角度重置累计量，避免跳变
                self._rotate_total = _normalize_angle_diff(
                    self._rotate_obb.angle, self._rotate_start_angle
                )
            self._rotate_shift = True
            step = OBB_ROTATE_SNAP_STEP
            target = (
                round((self._rotate_start_angle + self._rotate_total) / step) * step
            )
            apply = _normalize_angle_diff(target, self._rotate_obb.angle)
        else:
            self._rotate_shift = False
            apply = increment

        if apply:
            for obb in self._rotate_obbs:
                obb.rotate(apply)
            self._rotate_changed = True

    def _finish_obb_rotate(self):
        """End the rotation session and record it as one undo step."""
        if self._rotate_changed:
            changed = []
            for obb, before in self._rotate_undo_before:
                if obb not in self.mainwindow.polygons:
                    continue
                after = snapshot_shape(obb)
                if before is None or after is None:
                    continue
                if not _snapshots_match(before, after):
                    changed.append((obb, before, after))
            if changed:
                self.mainwindow.set_saved_state(False)
                # 一次拖拽 = 一条撤销命令（多选时一个 macro）
                self._push_obb_rotate_commands(changed)
        self._rotate_obb = None
        self._rotate_obbs = []
        self._rotate_center = None
        self._rotate_total = 0.0
        self._rotate_shift = False
        self._rotate_changed = False
        self._rotate_undo_before = []

    def clear_selection_ui(self):
        """Clear every selection marker (scene items, list, dock highlight)."""
        # 遍历副本：Polygon.itemChange 会从 selected_polygons_list 中移除自身
        for shape in list(self.selected_polygons_list):
            shape.setSelected(False)
        self.selected_polygons_list.clear()
        self.clearSelection()
        # clear the dock selection row (set_selected(None) is not supported)
        dock = self.mainwindow.annos_dock_widget
        dock._syncing = True
        try:
            for polygon, item in list(dock.polygon_item_dict.items()):
                if item.isSelected():
                    item.setSelected(False)
        finally:
            dock._syncing = False

    def _undo_push_add(self, shape):
        """Push an AddShape command for a freshly appended finished shape.

        Must be called right after the shape joined ``mainwindow.polygons``.
        """
        obj = snapshot_shape(shape)
        if obj is None:
            return
        text = "Add {}".format("OBB" if isinstance(shape, OBB) else "polygon")
        self.mainwindow.undo_stack.push(
            ShapeStateCommand(self, text, shape, None, obj)
        )

    def delete_selected_graph(self):
        """Delete selected graph. Graph can be polygons or vertices, support multiple selection modes by pressing the CTRL key."""
        # undo：删除会同时影响多个形状与 z 层级，用全场景快照记录 before
        undo_before = snapshot_all_shapes(self)
        deleted_layer = None
        for item in self.selectedItems():
            if isinstance(item, (Polygon, OBB)) and (item in self.mainwindow.polygons):
                if item in self.selected_polygons_list:
                    self.selected_polygons_list.remove(item)
                self.mainwindow.polygons.remove(item)
                self.mainwindow.annos_dock_widget.listwidget_remove_polygon(item)
                item.delete()
                self.removeItem(item)
                deleted_layer = item.zValue()
                del item
            elif isinstance(item, PolygonVertex):
                polygon = item.parent_shape
                if isinstance(polygon, OBB):
                    # An OBB must stay a rectangle — deleting a single corner
                    # would leave a broken 3-point shape that gets silently
                    # re-completed on reload. Delete the whole OBB instead
                    # (select the OBB shape, not its corners).
                    self.mainwindow.statusbar.showMessage(
                        "OBB corners cannot be deleted individually; "
                        "select the whole OBB and press Delete.",
                        4000,
                    )
                    item.setSelected(False)
                    continue
                if polygon.vertices:
                    index = polygon.vertices.index(item)
                    item.parent_shape.removePoint(index)
                else:
                    self.removeItem(item)
                    del item
                # 如果剩余顶点少于三个，删除多边形
                if len(polygon.vertices) < 3:
                    if polygon in self.mainwindow.polygons:
                        self.mainwindow.polygons.remove(polygon)
                        self.mainwindow.annos_dock_widget.listwidget_remove_polygon(
                            polygon
                        )
                        polygon.delete()
                    if polygon in self.items():
                        self.removeItem(polygon)
                    deleted_layer = polygon.zValue()
                    del polygon

        if deleted_layer is not None:
            for p in self.mainwindow.polygons:
                if p.zValue() > deleted_layer:
                    p.setZValue(p.zValue() - 1)

        # undo：仅当确有形状/顶点被删（或 z 变化）时入栈
        undo_after = snapshot_all_shapes(self)
        if not _scene_snapshots_match(undo_before, undo_after):
            self.mainwindow.undo_stack.push(
                SceneStateCommand(self, "Delete", undo_before, undo_after)
            )

    def edit_polygon(self):
        """Edit the selected polygon. Open edit window then edit the attributes of the polygon."""
        selectd_items = self.selectedItems()
        selectd_items = [item for item in selectd_items if isinstance(item, (Polygon, OBB))]
        if len(selectd_items) < 1:
            return

        self.mainwindow.category_edit_widget.polygons = selectd_items
        self.mainwindow.category_edit_widget.load_cfg()
        self.mainwindow.category_edit_widget.show()

    def move_polygon_to_top(self):
        """Move the selected polygon to top layer."""
        selectd_items = self.selectedItems()
        selectd_items = [item for item in selectd_items if isinstance(item, (Polygon, OBB))]
        if len(selectd_items) < 1:
            return
        current_polygon = selectd_items[0]
        max_layer = len(self.mainwindow.polygons)

        current_layer = current_polygon.zValue()
        for p in self.mainwindow.polygons:
            if p.zValue() > current_layer:
                p.setZValue(p.zValue() - 1)

        current_polygon.setZValue(max_layer)
        for vertex in current_polygon.vertices:
            vertex.setZValue(max_layer)
        self.mainwindow.set_saved_state(False)

    def move_polygon_to_bottom(self):
        """Move the selected polygon to bottom layer."""
        selectd_items = self.selectedItems()
        selectd_items = [item for item in selectd_items if isinstance(item, (Polygon, OBB))]

        if len(selectd_items) < 1:
            return
        current_polygon = selectd_items[0]

        if current_polygon is not None:
            current_layer = current_polygon.zValue()

            for p in self.mainwindow.polygons:
                if p.zValue() < current_layer:
                    p.setZValue(p.zValue() + 1)

            current_polygon.setZValue(1)
            for vertex in current_polygon.vertices:
                vertex.setZValue(1)
        self.mainwindow.set_saved_state(False)

    def copy_item(self):
        """Copy selected polygon. The copied polygon has the sam attributes with ori polygon."""
        for item in self.selectedItems():
            if isinstance(item, (Polygon, OBB)):
                index = self.mainwindow.polygons.index(item)
                if self.current_graph is None:
                    if isinstance(item, OBB):
                        self.current_graph = OBB()
                    else:
                        self.current_graph = Polygon()
                    self.addItem(self.current_graph)

                self.current_graph.hover_alpha = int(
                    self.mainwindow.cfg["software"]["polygon_alpha_hover"] * 255
                )
                self.current_graph.nohover_alpha = int(
                    self.mainwindow.cfg["software"]["polygon_alpha_no_hover"] * 255
                )

                if isinstance(item, OBB):
                    self.current_graph._loading = True
                for point in item.vertices:
                    x, y = point.x(), point.y()
                    self.current_graph.addPoint(QtCore.QPointF(x, y))
                if isinstance(item, OBB):
                    self.current_graph._loading = False
                    self.current_graph.is_drawing = False
                    self.current_graph.redraw()

                self.current_graph.set_drawed(
                    item.category,
                    item.group,
                    item.iscrowd,
                    item.note,
                    item.color,
                    int(item.zValue()),
                )
                self.mainwindow.polygons.insert(index, self.current_graph)
                self.mainwindow.annos_dock_widget.listwidget_add_polygon(
                    self.current_graph
                )
                item.setSelected(False)
                self.current_graph.setSelected(True)
                # undo：副本已进入 polygons，push 一条 Add 命令
                self._undo_push_add(self.current_graph)
                self.current_graph = None

    # 感谢[XieDeWu](https://github.com/XieDeWu)提的有关交、并、差、异或的[建议](https://github.com/yatengLG/ISAT_with_segment_anything/issues/167)。

    def _polygon_bool_op(self, method_name: str):
        """通用多边形布尔操作。仅支持两个多边形，始终使用第一个多边形的属性。"""
        # selected_polygons_list 在每次选中状态变化时追加，可能滞后或重复；
        # 以场景中真正处于选中状态的形状为准，并保留原列表顺序（决定"第一个多边形"）。
        picked = [p for p in self.mainwindow.polygons if p.isSelected()]
        if len(picked) == 2:
            order = [p for p in dict.fromkeys(self.selected_polygons_list) if p in picked]
            self.selected_polygons_list = order + [p for p in picked if p not in order]
        if len(self.selected_polygons_list) != 2:
            self.mainwindow.statusbar.showMessage(
                "Select exactly two shapes (now {}).".format(len(picked)), 5000)
            return

        # OBB 不参与布尔运算（结果无法保持矩形约束）
        if any(isinstance(p, OBB) for p in self.selected_polygons_list):
            self.mainwindow.statusbar.showMessage(
                "Boolean operations are not supported for OBB annotations.",
                4000,
            )
            return

        index = self.mainwindow.polygons.index(self.selected_polygons_list[0])
        poly0 = self.selected_polygons_list[0]
        category = poly0.category
        group = poly0.group
        iscrowd = poly0.iscrowd
        note = poly0.note
        layer = poly0.zValue()
        color = poly0.color

        def _polygonal(geom):
            # 只保留结果中的面状部分。自相交或退化（面积近零）的轮廓会让 shapely
            # 返回 GeometryCollection（含线、点），此前这种情况会把两个输入都删掉。
            if geom is None or geom.is_empty:
                return None
            if isinstance(geom, (shapely.Polygon, shapely.MultiPolygon)):
                parts = [geom]
            elif hasattr(geom, "geoms"):
                parts = [g for g in geom.geoms
                         if isinstance(g, (shapely.Polygon, shapely.MultiPolygon))]
            else:
                parts = []
            parts = [p for p in parts if not p.is_empty and p.area >= 1.0]
            if not parts:
                return None
            return parts[0] if len(parts) == 1 else shapely.unary_union(parts)

        try:
            polygon1_shapely = shapely.Polygon(
                [(point.x(), point.y()) for point in poly0.vertices]
            )
            polygon2_shapely = shapely.Polygon(
                [(point.x(), point.y())
                 for point in self.selected_polygons_list[1].vertices]
            )
            # 手画或编辑过的轮廓可能自相交，先修复，否则 GEOS 会报错或返回非面结果。
            polygon1_shapely = _polygonal(shapely.make_valid(polygon1_shapely))
            polygon2_shapely = _polygonal(shapely.make_valid(polygon2_shapely))
            if polygon1_shapely is None or polygon2_shapely is None:
                self.mainwindow.statusbar.showMessage(
                    "One of the two shapes has no area; nothing changed.", 5000)
                self.change_mode_to_view()
                return
            result = _polygonal(getattr(polygon1_shapely, method_name)(polygon2_shapely))
        except Exception as e:
            QtWidgets.QMessageBox.warning(
                self.mainwindow, "Warning", "Polygon warning: {}".format(e)
            )
            self.change_mode_to_view()
            return

        # undo：布尔运算会删除 2 个形状，并可能新增多个（差集/异或可能得到
        # MultiPolygon），个数与顺序都会变，因此用全场景有序快照记录。
        undo_before = snapshot_all_shapes(self)

        # 将 shapely 结果统一转换为多边形列表
        if isinstance(result, shapely.Polygon):
            geoms = [result]
        elif isinstance(result, shapely.MultiPolygon):
            geoms = list(result.geoms)
        else:
            geoms = []
        geoms = [g for g in geoms if not g.is_empty and len(g.exterior.coords) >= 4]

        # 只有在运算确实得到了形状时才删除两个输入，否则保持原样。
        if not geoms:
            self.mainwindow.statusbar.showMessage(
                "{}: the result has no area; nothing changed.".format(
                    BOOL_OP_TEXTS.get(method_name, method_name)), 5000)
            self.change_mode_to_view()
            return

        for geom in geoms:
            if self.current_graph is None:
                self.current_graph = Polygon()
                self.addItem(self.current_graph)

            self.current_graph.hover_alpha = int(
                self.mainwindow.cfg["software"]["polygon_alpha_hover"] * 255
            )
            self.current_graph.nohover_alpha = int(
                self.mainwindow.cfg["software"]["polygon_alpha_no_hover"] * 255
            )

            for point in geom.exterior.coords:
                x, y = point[0], point[1]
                self.current_graph.addPoint(QtCore.QPointF(x, y))

            self.current_graph.set_drawed(
                category, group, iscrowd, note, color, layer
            )
            self.mainwindow.polygons.insert(index, self.current_graph)
            self.current_graph = None

        # 删除旧的多边形
        for polygon_item in self.selected_polygons_list:
            self.mainwindow.polygons.remove(polygon_item)
            polygon_item.delete()
            self.removeItem(polygon_item)
            del polygon_item
        self.selected_polygons_list.clear()

        self.mainwindow.annos_dock_widget.update_listwidget()
        self.change_mode_to_view()

        # undo：整步记一条命令（形状个数与顺序都会变）
        undo_after = snapshot_all_shapes(self)
        if not _scene_snapshots_match(undo_before, undo_after):
            self.mainwindow.undo_stack.push(
                SceneStateCommand(
                    self,
                    "Boolean {}".format(
                        BOOL_OP_TEXTS.get(method_name, method_name)
                    ),
                    undo_before,
                    undo_after,
                )
            )

    def polygons_union(self):
        """Union. Only support two polygons. Always use the attributes of the first polygon."""
        self._polygon_bool_op("union")

    def polygons_difference(self):
        """Subtract. Only support two polygons. Always use the attributes of the first polygon."""
        self._polygon_bool_op("difference")

    def polygons_intersection(self):
        """Intersect. Only support two polygons. Always use the attributes of the first polygon."""
        self._polygon_bool_op("intersection")

    def polygons_symmetric_difference(self):
        """Exclude. Only support two polygons. Always use the attributes of the first polygon."""
        self._polygon_bool_op("symmetric_difference")

    def mousePressEvent(self, event: "QtWidgets.QGraphicsSceneMouseEvent"):
        pos = event.scenePos()
        if pos.x() < 0:
            pos.setX(0)
        if pos.x() > self.width() - 1:
            pos.setX(self.width() - 1)
        if pos.y() < 0:
            pos.setY(0)
        if pos.y() > self.height() - 1:
            pos.setY(self.height() - 1)
        if self.mode == STATUSMode.CREATE:
            # 拖动鼠标描点
            self.last_draw_time = time.time()
            self.pressed = True

            if event.button() == QtCore.Qt.MouseButton.LeftButton:
                if self.draw_mode == DRAWMode.SEGMENTANYTHING_POINT:
                    self.prompt_point_positions.append([pos.x(), pos.y()])
                    self.prompt_point_labels.append(1)
                    prompt_point_item = PromptPoint(pos, 1)
                    prompt_point_item.setVisible(
                        self.mainwindow.cfg["software"]["show_prompt"]
                    )
                    self.prompt_point_items.append(prompt_point_item)
                    self.addItem(prompt_point_item)

                elif self.draw_mode == DRAWMode.SEGMENTANYTHING_BOX:  # sam 矩形框提示
                    if len(self.prompt_box_item.points) < 1:
                        self.prompt_box_item.addPoint(pos)
                        self.prompt_box_item._add_trailing(pos)
                    else:
                        self.finish_draw()

                elif self.draw_mode == DRAWMode.SEGMENTANYTHING_VISUAL:
                    if len(self.prompt_visual_current_item.points) < 1:
                        self.prompt_visual_current_item.addPoint(pos)
                        self.prompt_visual_current_item._add_trailing(pos)
                    else:
                        self.prompt_visual_current_item.removePoint(len(self.prompt_visual_current_item.points) - 1)
                        self.prompt_visual_current_item.addPoint(pos)

                        # add to list
                        self.prompt_visual_items.append(self.prompt_visual_current_item)
                        self.prompt_visual_labels.append(self.prompt_visual_current_label)

                        self.prompt_visual_current_item = None
                        self.change_mode_to_view()

                elif self.draw_mode == DRAWMode.POLYGON:
                    # 移除随鼠标移动的点
                    point = self.current_graph.removePoint(len(self.current_graph.points) - 1)
                    if point is not None:
                        pos = point
                    # 添加当前点
                    self.current_graph.addPoint(pos)
                    # 添加随鼠标移动的点
                    self.current_graph._add_trailing(pos)
                elif self.draw_mode == DRAWMode.OBB:
                    # Point adding mirrors the polygon flow: real points via
                    # addPoint, mouse-following points via add_trailing.
                    # Rectangle completion (_complete_rectangle) happens here
                    # in the canvas — not inside OBB.addPoint.
                    if self.current_graph.is_drawing:
                        n = len(self.current_graph.points)
                        if n >= 3:
                            # 3rd click: remove trailing point, commit the 3rd
                            # corner, complete the rectangle, then finish.
                            self.current_graph.removePoint(n - 1)
                            self.current_graph.addPoint(pos)
                            if self.current_graph._complete_rectangle():
                                self.current_graph.redraw()
                                self.current_graph.is_drawing = False
                                self.current_graph.area = (
                                    self.current_graph.calculate_area()
                                )
                                self.finish_draw()
                            else:
                                # Degenerate first edge (P0 == P1): reject the
                                # corner and restore the trailing point so the
                                # user stays in drawing mode (no crash).
                                self.current_graph.removePoint(
                                    len(self.current_graph.points) - 1
                                )
                                self.current_graph._add_trailing(
                                    self.current_graph.points[-1]
                                )
                        else:
                            # 1st / 2nd click
                            point = (
                                self.current_graph.removePoint(n - 1)
                                if n > 0
                                else None
                            )
                            if point is not None:
                                pos = point
                            self.current_graph.addPoint(pos)
                            self.current_graph._add_trailing(pos)
                else:
                    raise ValueError(
                        "The draw mode named {} not supported.".format(
                            self.draw_mode
                        )
                    )
            if event.button() == QtCore.Qt.MouseButton.RightButton:
                if self.draw_mode == DRAWMode.SEGMENTANYTHING_POINT:
                    self.prompt_point_positions.append([pos.x(), pos.y()])
                    self.prompt_point_labels.append(0)
                    prompt_point_item = PromptPoint(pos, 0)
                    prompt_point_item.setVisible(
                        self.mainwindow.cfg["software"]["show_prompt"]
                    )
                    self.prompt_point_items.append(prompt_point_item)
                    self.addItem(prompt_point_item)

                elif self.draw_mode == DRAWMode.POLYGON:
                    pass
                elif self.draw_mode == DRAWMode.OBB:
                    pass
                elif self.draw_mode == DRAWMode.SEGMENTANYTHING_BOX:
                    try:
                        self.finish_draw()
                    except Exception:
                        pass
                else:
                    raise ValueError(
                        "The draw mode named {} not supported.".format(
                            self.draw_mode
                        )
                    )
            if self.draw_mode == DRAWMode.SEGMENTANYTHING_POINT:
                self.update_mask()

        if self.mode == STATUSMode.REPAINT:
            # 拖动鼠标描点
            self.last_draw_time = time.time()
            self.pressed = True

            if self.repaint_start_vertex is None:
                # 开始repaint
                if self.hovered_vertex is not None:
                    if isinstance(self.hovered_vertex.parent_shape, OBB):
                        # 重绘对 OBB 无效：OBB 必须保持矩形约束，不能被
                        # 自由点重建破坏。
                        self.mainwindow.statusbar.showMessage(
                            "Repaint is not supported for OBB annotations.",
                            4000,
                        )
                    else:
                        self.repaint_start_vertex = self.hovered_vertex
                        self.repaint_line_item.addPoint(
                            self.repaint_start_vertex.pos()
                        )  # 添加当前点
                        self.repaint_line_item._add_trailing(
                            self.repaint_start_vertex.pos()
                        )  # 添加随鼠标移动的点
            else:
                # 结束repaint
                if (
                    self.hovered_vertex is not None
                    and self.hovered_vertex.parent_shape == self.repaint_start_vertex.parent_shape
                ):
                    self.repaint_end_vertex = self.hovered_vertex

                    # 移除随鼠标移动的点
                    self.repaint_line_item.removePoint(len(self.repaint_line_item.points) - 1)
                    # 添加结束点
                    self.repaint_line_item.addPoint(self.repaint_end_vertex.pos())

                    repaint_polygon = self.repaint_start_vertex.parent_shape
                    # undo：在改动几何之前记录原轮廓快照
                    repaint_before = snapshot_shape(repaint_polygon)
                    repaint_start_index = repaint_polygon.vertices.index(
                        self.repaint_start_vertex
                    )
                    repaint_end_index = repaint_polygon.vertices.index(
                        self.repaint_end_vertex
                    )
                    replace_points = [
                        QtCore.QPointF(vertex.pos())
                        for vertex in self.repaint_line_item.vertices
                    ]

                    if repaint_start_index > repaint_end_index:
                        record = repaint_start_index
                        repaint_start_index = repaint_end_index
                        repaint_end_index = record
                        replace_points = replace_points[::-1]

                    # 这里永远替换数量最少的顶点
                    distance = abs(repaint_end_index - repaint_start_index)
                    if len(repaint_polygon.vertices) - distance < distance:
                        # 替换两端的点
                        points = [
                            vertex.pos()
                            for vertex in repaint_polygon.vertices[
                                repaint_start_index + 1 : repaint_end_index
                            ]
                        ] + replace_points[::-1]
                    else:
                        # 替换中间的点
                        points = (
                            [
                                vertex.pos()
                                for vertex in repaint_polygon.vertices[
                                    :repaint_start_index
                                ]
                            ]
                            + replace_points
                            + [
                                vertex.pos()
                                for vertex in repaint_polygon.vertices[
                                    repaint_end_index + 1 :
                                ]
                            ]
                        )
                    repaint_polygon.delete()
                    for point in points:
                        repaint_polygon.addPoint(point)
                    repaint_polygon.redraw()
                    self.mainwindow.set_saved_state(False)

                    # undo：重绘替换（点数可能变化）记为一条单形状命令
                    repaint_after = snapshot_shape(repaint_polygon)
                    if (
                        repaint_before is not None
                        and repaint_after is not None
                        and not _snapshots_match(repaint_before, repaint_after)
                    ):
                        self.mainwindow.undo_stack.push(
                            ShapeStateCommand(
                                self,
                                "Repaint",
                                repaint_polygon,
                                repaint_before,
                                repaint_after,
                            )
                        )

                    self.repaint_line_item.delete()  # 清除所有路径
                    self.removeItem(self.repaint_line_item)
                    self.repaint_line_item = None

                    self.repaint_start_vertex = None
                    self.repaint_end_vertex = None
                    self.change_mode_to_view()
                else:
                    # 移除随鼠标移动的点
                    self.repaint_line_item.removePoint(len(self.repaint_line_item.points) - 1)
                    # 添加当前点
                    self.repaint_line_item.addPoint(pos)
                    # 添加随鼠标移动的点
                    self.repaint_line_item._add_trailing(pos)

            # REPAINT 模式下所有按下交互都已在分支内处理完毕，不再调用
            # super() 分发事件，避免点击命中多边形主体时将其选中。
            event.accept()  # 关键：通知 view 事件已处理，维持鼠标抓取
            self.mainwindow.plugin_manager.trigger_on_mouse_press(pos)
            return

        self.mainwindow.plugin_manager.trigger_on_mouse_press(pos)

        # OBB 旋转：Alt + 在形状内部拖动。命中整个形状（大目标，无需找小把手），
        # 会话期间独占鼠标事件，不进入下面的 undo 捕获与 Qt 默认分发。
        if self._try_start_obb_rotate(event, pos):
            return

        # undo：记录本次按下可能拖动的一组已完成形状（本体或顶点）的 scene 快照。
        # 多选时 Qt 会同时移动所有选中项，因此要按“选中集合”整体记录，
        # 松开时逐个对比，用 macro 合成一步撤销。
        self._undo_press_shapes = []
        self._undo_press_snapshots = []
        if (
            self.mode in (STATUSMode.VIEW, STATUSMode.EDIT)
            and not self.mainwindow.polygon_locked
        ):
            item = self.itemAt(pos, QtGui.QTransform())
            hit_shape = None
            if isinstance(item, (Polygon, OBB)):
                hit_shape = item
            elif isinstance(item, PolygonVertex):
                hit_shape = item.parent_shape

            candidates = []
            if hit_shape is not None and hit_shape in self.mainwindow.polygons:
                # 命中的形状本身一定参与拖动
                candidates.append(hit_shape)
                # 命中已完成的形状本体（非顶点）时，同一选中集合会一起移动
                if isinstance(item, (Polygon, OBB)):
                    for shape in self.selected_polygons_list:
                        if (
                            shape is not hit_shape
                            and shape in self.mainwindow.polygons
                            and isinstance(shape, (Polygon, OBB))
                            and not getattr(shape, "is_drawing", False)
                        ):
                            candidates.append(shape)

            for shape in candidates:
                if getattr(shape, "is_drawing", False):
                    continue
                snapshot = snapshot_shape(shape)
                if snapshot is None:
                    continue
                self._undo_press_shapes.append(shape)
                self._undo_press_snapshots.append(snapshot)

        super(AnnotationScene, self).mousePressEvent(event)

    def _constrain_to_perpendicular(
        self,
        origin: QtCore.QPointF,
        edge_end: QtCore.QPointF,
        current: QtCore.QPointF,
    ) -> QtCore.QPointF:
        """Project *current* onto the line perpendicular to *edge_end*→*origin* through *origin*.

        Used during OBB drawing so the trailing point always lies on the
        perpendicular through P1, giving accurate real-time visual feedback.
        """
        edge = edge_end - origin
        d_perp = QtCore.QPointF(-edge.y(), edge.x())
        # Dot(edge, d_perp) = 0  →  edge is zero only when origin == edge_end
        denom = d_perp.x() * d_perp.x() + d_perp.y() * d_perp.y()
        if denom < 1e-12:
            return current
        v = current - origin
        t = (v.x() * d_perp.x() + v.y() * d_perp.y()) / denom
        return QtCore.QPointF(origin.x() + t * d_perp.x(), origin.y() + t * d_perp.y())

    def _constrain_to_angle(self, last_point: QtCore.QPointF, current_point: QtCore.QPointF) -> QtCore.QPointF:
        """
        将当前点约束到与上一个点成0°、45°、90°、135°等角度的位置

        Args:
            last_point: 上一个点的位置
            current_point: 当前鼠标位置

        Returns:
            约束后的点位置
        """
        # 计算相对坐标
        dx = current_point.x() - last_point.x()
        dy = current_point.y() - last_point.y()

        # 计算距离
        distance = math.sqrt(dx * dx + dy * dy)

        if distance < 1:  # 距离太小，直接返回
            return current_point

        # 计算当前角度（弧度）
        angle_rad = math.atan2(dy, dx)
        # 转换为角度
        angle_deg = math.degrees(angle_rad)

        # 约束到最近的45度倍数（0°, 45°, 90°, 135°, 180°, -45°, -90°, -135°）
        # 将角度归一化到[-180, 180]范围
        if angle_deg > 180:
            angle_deg -= 360

        # 找到最近的45度倍数
        constrained_angle_deg = round(angle_deg / 15.0) * 15.0

        # 转换回弧度
        constrained_angle_rad = math.radians(constrained_angle_deg)

        # 根据约束后的角度和距离计算新位置
        new_x = last_point.x() + distance * math.cos(constrained_angle_rad)
        new_y = last_point.y() + distance * math.sin(constrained_angle_rad)

        return QtCore.QPointF(new_x, new_y)

    # 拖动鼠标描点
    def mouseReleaseEvent(self, event: "QtWidgets.QGraphicsSceneMouseEvent"):
        self.pressed = False

        # OBB 旋转会话结束（本次按下没有走 undo 捕获分支）
        if self._rotate_obb is not None:
            self._finish_obb_rotate()
            super(AnnotationScene, self).mouseReleaseEvent(event)
            return

        pos = event.scenePos()
        if pos.x() < 0:
            pos.setX(0)
        if pos.x() > self.width() - 1:
            pos.setX(self.width() - 1)
        if pos.y() < 0:
            pos.setY(0)
        if pos.y() > self.height() - 1:
            pos.setY(self.height() - 1)

        self.mainwindow.plugin_manager.trigger_on_mouse_release(pos)

        super(AnnotationScene, self).mouseReleaseEvent(event)

        # undo：先让 Qt 完成 grabber 释放，再对比快照入栈，
        # 避免在拖动尚未结束（mouse grabber 未释放）时删除/重建被拖 item。
        changed = []
        for shape, before in zip(
            self._undo_press_shapes, self._undo_press_snapshots
        ):
            if shape not in self.mainwindow.polygons:
                continue
            after = snapshot_shape(shape)
            if after is None:
                continue
            if not _snapshots_match(before, after):
                changed.append((shape, before, after))

        if changed:
            stack = self.mainwindow.undo_stack
            if len(changed) == 1:
                shape, before, after = changed[0]
                stack.push(
                    ShapeStateCommand(
                        self,
                        "Move {}".format("OBB" if isinstance(shape, OBB) else "polygon"),
                        shape,
                        before,
                        after,
                    )
                )
            else:
                # 多选整体移动：合成一步撤销
                stack.beginMacro("Move {} shapes".format(len(changed)))
                for shape, before, after in changed:
                    stack.push(
                        ShapeStateCommand(
                            self,
                            "Move {}".format(
                                "OBB" if isinstance(shape, OBB) else "polygon"
                            ),
                            shape,
                            before,
                            after,
                        )
                    )
                stack.endMacro()

        self._undo_press_shapes = []
        self._undo_press_snapshots = []

    def mouseMoveEvent(self, event: "QtWidgets.QGraphicsSceneMouseEvent"):
        pos = event.scenePos()
        if pos.x() < 0:
            pos.setX(0)
        if pos.x() > self.width() - 1:
            pos.setX(self.width() - 1)
        if pos.y() < 0:
            pos.setY(0)
        if pos.y() > self.height() - 1:
            pos.setY(self.height() - 1)
        # 限制在图片范围内

        # OBB 旋转会话独占鼠标移动
        if self._rotate_obb is not None:
            self._update_obb_rotate(event, pos)
            return

        if self.mode == STATUSMode.CREATE:
            if self.draw_mode == DRAWMode.POLYGON:
                # 随鼠标位置实时更新多边形
                # 如果按住Shift键，则约束到横平竖直或45度角
                if self.shift_pressed and len(self.current_graph.points) >= 2:
                    # 获取上一个点（倒数第二个点）
                    last_point = self.current_graph.points[-2]
                    # 计算约束后的位置
                    pos = self._constrain_to_angle(last_point, pos)
                self.current_graph.movePoint(len(self.current_graph.points) - 1, pos)

            elif self.draw_mode == DRAWMode.OBB:
                # Before auto-complete, update trailing point; after, no-op
                if self.current_graph.is_drawing and len(self.current_graph.points) >= 2:
                    if len(self.current_graph.points) == 3:
                        # After 2nd click: constrain trailing point to the
                        # perpendicular through P1 so the live preview matches
                        # the auto-completed rectangle.
                        pos = self._constrain_to_perpendicular(
                            self.current_graph.points[1],
                            self.current_graph.points[0],
                            pos,
                        )
                    elif self.shift_pressed:
                        # 1st click → constrain first-edge direction to 45° steps
                        last_point = self.current_graph.points[-2]
                        pos = self._constrain_to_angle(last_point, pos)
                    self.current_graph.movePoint(len(self.current_graph.points) - 1, pos)

            elif self.draw_mode == DRAWMode.SEGMENTANYTHING_BOX:
                if self.prompt_box_item is not None:
                    self.prompt_box_item.movePoint(len(self.prompt_box_item.points) - 1, pos)
                    self.update_mask()

            elif self.draw_mode == DRAWMode.SEGMENTANYTHING_VISUAL:
                if self.prompt_visual_current_item is not None:
                    self.prompt_visual_current_item.movePoint(len(self.prompt_visual_current_item.points) - 1, pos)

            else:
                pass

        if self.mode == STATUSMode.REPAINT:
            self.repaint_line_item.movePoint(len(self.repaint_line_item.points) - 1, pos)

        # 辅助线（懒初始化，后续仅更新位置）
        # cosmetic pen：线宽固定 1 设备像素；线本身仍横跨整幅图像（几何必须随缩放）
        pen = edge_pen(QtGui.QColor("#000000"), QtCore.Qt.PenStyle.DashLine)
        if self.width() > 0 and self.height() > 0:
            if self.guide_line_x is None:
                self.guide_line_x = QtWidgets.QGraphicsLineItem()
                self.guide_line_x.setPen(pen)
                self.guide_line_x.setZValue(1)
                self.addItem(self.guide_line_x)
            self.guide_line_x.setLine(QtCore.QLineF(pos.x(), 0, pos.x(), self.height()))

            if self.guide_line_y is None:
                self.guide_line_y = QtWidgets.QGraphicsLineItem()
                self.guide_line_y.setPen(pen)
                self.guide_line_y.setZValue(1)
                self.addItem(self.guide_line_y)
            self.guide_line_y.setLine(QtCore.QLineF(0, pos.y(), self.width(), pos.y()))

        # 状态栏,显示当前坐标
        if self.image_data is not None:
            x, y = round(pos.x()), round(pos.y())
            self.mainwindow.labelCoord.setText("xy: ({:>4d},{:>4d})".format(x, y))

            data = self.image_data[y][x]
            if self.image_data.ndim == 2:
                self.mainwindow.labelData.setText("pix: [{:^3d}]".format(data))
            elif self.image_data.ndim == 3:
                if len(data) == 3:
                    self.mainwindow.labelData.setText(
                        "rgb: [{:>3d},{:>3d},{:>3d}]".format(data[0], data[1], data[2])
                    )
                else:
                    self.mainwindow.labelData.setText("pix: [{}]".format(data))

        # 拖动鼠标描点
        if self.pressed:  # 拖动鼠标
            current_time = time.time()
            if (
                self.last_draw_time is not None
                and current_time - self.last_draw_time < self.draw_interval
            ):
                return  # 时间小于给定值不画点
            self.last_draw_time = current_time

            if self.current_graph is not None:
                if self.draw_mode == DRAWMode.POLYGON:
                    # 移除随鼠标移动的点
                    self.current_graph.removePoint(len(self.current_graph.points) - 1)
                    # 添加当前点
                    self.current_graph.addPoint(pos)
                    # 添加随鼠标移动的点
                    self.current_graph._add_trailing(pos)

            if (self.mode == STATUSMode.REPAINT
                    and self.repaint_start_vertex is not None
                    and self.repaint_line_item is not None
            ):
                # 移除随鼠标移动的点
                self.repaint_line_item.removePoint(len(self.repaint_line_item.points) - 1)
                # 添加当前点
                self.repaint_line_item.addPoint(pos)
                # 添加随鼠标移动的点
                self.repaint_line_item._add_trailing(pos)

            self.mainwindow.plugin_manager.trigger_on_mouse_pressed_and_mouse_move(
                pos
            )

        self.mainwindow.plugin_manager.trigger_on_mouse_move(pos)

        super(AnnotationScene, self).mouseMoveEvent(event)

    def update_mask(self):
        """Update the mask output of sam."""
        if not self.mainwindow.use_segment_anything:
            return
        if self.image_data is None:
            return
        if not (self.image_data.ndim == 3 and self.image_data.shape[-1] == 3):
            return

        mask = None
        if len(self.prompt_point_positions) > 0 and len(self.prompt_point_labels) > 0:
            mask = self.mainwindow.segany.predict_with_point_prompt(
                self.prompt_point_positions, self.prompt_point_labels
            )
            self.mask = mask
        elif self.prompt_box_item is not None:
            if len(self.prompt_box_item.points) < 2:
                return
            point1 = self.prompt_box_item.points[0]
            point2 = self.prompt_box_item.points[1]
            box = np.array(
                [
                    min(point1.x(), point2.x()),
                    min(point1.y(), point2.y()),
                    max(point1.x(), point2.x()),
                    max(point1.y(), point2.y()),
                ]
            )
            mask = self.mainwindow.segany.predict_with_box_prompt(box)
            self.mask = mask

        if mask is not None:
            color = np.array([0, 0, 255])
            h, w = mask.shape[-2:]
            mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
            mask_image = mask_image.astype("uint8")
            mask_image = cv2.cvtColor(mask_image, cv2.COLOR_BGR2RGB)
            # mask_alpha控制mask的明显程度：背景与mask权重互补，总和=1.0避免过曝
            mask_image = cv2.addWeighted(
                self.image_data, 1.0 - self.mask_alpha, mask_image, self.mask_alpha, 0
            )
        else:
            mask_image = np.zeros(self.image_data.shape, dtype=np.uint8)
            mask_image = cv2.addWeighted(self.image_data, 1, mask_image, 0, 0)
        mask_image = QtGui.QImage(
            mask_image.tobytes(),
            mask_image.shape[1],
            mask_image.shape[0],
            mask_image.shape[1] * 3,
            QtGui.QImage.Format_RGB888,
        )
        mask_pixmap = QtGui.QPixmap(mask_image)
        if self.mask_item is not None:
            self.mask_item.setPixmap(mask_pixmap)

    def backspace(self):
        """Backspace to the previous annotation state. Only work with create mode."""
        if self.mode == STATUSMode.CREATE:
            # 返回上一步操作
            if self.draw_mode == DRAWMode.SEGMENTANYTHING_POINT:
                if len(self.prompt_point_positions) > 0:
                    self.prompt_point_positions.pop()
                if len(self.prompt_point_labels) > 0:
                    self.prompt_point_labels.pop()
                if len(self.prompt_point_items) > 0:
                    prompt_point_item = self.prompt_point_items.pop()
                    self.removeItem(prompt_point_item)
                    del prompt_point_item
                self.update_mask()
            elif self.draw_mode == DRAWMode.POLYGON:
                if len(self.current_graph.points) < 2:
                    return
                # 删除最后添加的点，非鼠标跟随点
                self.current_graph.removePoint(len(self.current_graph.points) - 2)

            elif self.draw_mode == DRAWMode.OBB:
                # 只有一个点，与跟随点时，直接清空
                if len(self.current_graph.points) <= 2:
                    for _ in range(len(self.current_graph.points)):
                        self.current_graph.removePoint(-1)
                    return
                # 删除最后添加的点，非鼠标跟随点
                self.current_graph.removePoint(len(self.current_graph.points) - 2)

        if self.mode == STATUSMode.REPAINT:
            # 第一个点为起始点，不可删除
            if len(self.repaint_line_item.points) <= 2:
                return
            # 删除最后添加的点，非鼠标跟随点
            self.repaint_line_item.removePoint(len(self.repaint_line_item.points) - 2)


class AnnotationView(QtWidgets.QGraphicsView):
    def __init__(self, parent=None):
        super(AnnotationView, self).__init__(parent)
        self.setMouseTracking(True)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.setDragMode(QtWidgets.QGraphicsView.DragMode.ScrollHandDrag)

        self.ctrl_pressed = False
        self.shift_pressed = False
        self.factor = 1.2
        self.scroll = 40

        # 影响了窗口截图功能，暂时注释掉
        # self.setViewport(QtWidgets.QOpenGLWidget())
        # self.setRenderHint(QtGui.QPainter.Antialiasing, False)

    def contextMenuEvent(self, event):
        scene = self.scene()
        if scene is None or scene.mode not in (
            STATUSMode.VIEW,
            STATUSMode.EDIT,
        ):
            super(AnnotationView, self).contextMenuEvent(event)
            return

        scene_pos = self.mapToScene(event.pos())
        item = scene.itemAt(scene_pos, QtGui.QTransform())
        shape = None
        if isinstance(item, (Polygon, OBB)):
            shape = item
        elif isinstance(item, PolygonVertex):
            shape = item.parent_shape

        if (
            shape is not None
            and not getattr(shape, "is_drawing", False)
            and shape in scene.mainwindow.polygons
        ):
            if not shape.isSelected():
                scene.clearSelection()
                shape.setSelected(True)

        scene.mainwindow.right_button_menu.exec_(event.globalPos())
        event.accept()

    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key.Key_Control:
            self.ctrl_pressed = True
            if self.scene():  # 同步到scene
                self.scene().ctrl_pressed = True
        if event.key() == QtCore.Qt.Key.Key_Shift:
            self.shift_pressed = True
            if self.scene():  # 同步到scene
                self.scene().shift_pressed = True

        super(AnnotationView, self).keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == QtCore.Qt.Key.Key_Control:
            self.ctrl_pressed = False
            if self.scene():  # 同步到scene
                self.scene().ctrl_pressed = False
        if event.key() == QtCore.Qt.Key.Key_Shift:
            self.shift_pressed = False
            if self.scene():  # 同步到scene
                self.scene().shift_pressed = False
        super(AnnotationView, self).keyReleaseEvent(event)

    def wheelEvent(self, event: QtGui.QWheelEvent):
        angel = event.angleDelta()
        angelX, angelY = angel.x(), angel.y()
        point = event.pos()  # 当前鼠标位置

        if self.shift_pressed:
            self.horizontal_scroll(angelY)

        elif self.ctrl_pressed:
            self.vertical_scroll(angelY)

        else:
            if angelY > 0:
                self.zoom(self.factor, point)
            else:
                self.zoom(1 / self.factor, point)

    def zoom_in(self):
        self.zoom(self.factor)

    def zoom_out(self):
        self.zoom(1 / self.factor)

    def zoomfit(self):
        self.fitInView(
            0,
            0,
            self.scene().width(),
            self.scene().height(),
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
        )

    def zoom(self, factor, point=None):
        mouse_old = self.mapToScene(point) if point is not None else None
        # 缩放比例

        pix_widget = (
            self.transform()
            .scale(factor, factor)
            .mapRect(QtCore.QRectF(0, 0, 1, 1))
            .width()
        )
        if pix_widget > 30 and factor > 1:
            return
        if pix_widget < 0.01 and factor < 1:
            return

        self.scale(factor, factor)
        if point is not None:
            mouse_now = self.mapToScene(point)
            center_now = self.mapToScene(
                self.viewport().width() // 2, self.viewport().height() // 2
            )
            center_new = mouse_old - mouse_now + center_now
            self.centerOn(center_new)

    def horizontal_scroll(self, angle):
        scroll_amount = angle / 120 * self.scroll
        h_scroll = self.horizontalScrollBar()
        h_scroll.setValue(h_scroll.value() - int(scroll_amount))

    def vertical_scroll(self, angle):
        scroll_amount = angle / 120 * self.scroll
        v_scroll = self.verticalScrollBar()
        v_scroll.setValue(v_scroll.value() - int(scroll_amount))
