# -*- coding: utf-8 -*-
# @Author  : LG

import os

from PyQt5 import QtCore, QtWidgets

from ISAT.formats.xanylabeling import XANYLABELING
from ISAT.formats.yolo_obb import YOLOOBB
from ISAT.ui.OBB_Converter_dialog import Ui_Dialog
from ISAT.widgets.converter_dialog import Converter


class YOLOOBBConverter(Converter, YOLOOBB):
    def __init__(self):
        super(YOLOOBBConverter, self).__init__()
        self.supported_shape_types = ["obb"]
        self.yolo_images_root = None
        self.yolo_txt_root = None
        self.yolo_category_file = None
        self.isat_json_root = None

        self.yolo2isat = True

    def run(self):
        if self.yolo2isat:
            if (
                self.yolo_images_root is None
                or self.yolo_txt_root is None
                or self.isat_json_root is None
            ):
                return
            self.yolo_to_isat()
        else:
            if self.yolo_txt_root is None or self.isat_json_root is None:
                return
            self.isat_to_yolo()

    def yolo_to_isat(self):
        self.message.emit(-1, -1, " " * 18 + "| -- YOLO(OBB) to ISAT --")

        self.annos.clear()
        self.cates = ()

        # load category file
        if self.yolo_category_file is not None:
            self.message.emit(-1, -1, " " * 18 + "| Loading YOLO(OBB) categorys.")
            class_dict = {}
            with open(self.yolo_category_file, "r", encoding="utf-8") as f:
                lines = f.readlines()
                for index, line in enumerate(lines):
                    class_dict[index] = line.rstrip("\n")
                    self.message.emit(
                        -1, -1, " " * 18 + "| {} : {}".format(index, line.rstrip("\n"))
                    )
            self.message.emit(-1, -1, " " * 18 + "| Loaded.")
        else:
            class_dict = None

        # load from yolo obb
        self.message.emit(-1, -1, " " * 18 + "| Loading YOLO(OBB) txts.")
        image_suffixes = (
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".tif",
            ".tiff",
            ".webp",
        )
        img_files = [
            file
            for file in os.listdir(self.yolo_images_root)
            if file.lower().endswith(image_suffixes)
        ]
        num_img_files = len(img_files)

        for index, img_name in enumerate(img_files):
            if self.cancel:
                self.message.emit(-1, -1, " " * 18 + "| -- Cancel --")
                return
            name_without_suffix = self.remove_file_suffix(img_name)
            txt_path = os.path.join(self.yolo_txt_root, name_without_suffix + ".txt")
            image_path = os.path.join(self.yolo_images_root, img_name)
            if not os.path.exists(txt_path):
                continue

            self.message.emit(
                index + 1,
                num_img_files,
                "{:>8d}/{:<8d} | Loading from {}".format(
                    index + 1, num_img_files, name_without_suffix + ".txt"
                ),
            )
            try:
                anno = self.load_one_yolo_obb_txt(image_path, txt_path, class_dict)
                self.annos[name_without_suffix] = anno
            except Exception as e:
                self.message.emit(-1, -1, " " * 18 + "| Error: {}.".format(e))

        # cates
        if class_dict is not None:
            self.cates = tuple(class_dict.values())
        else:
            class_set = set()
            for _, anno in self.annos.items():
                for obj in anno.objs:
                    class_set.add(obj.category)
            class_set = list(class_set)
            class_set.sort()
            self.cates = tuple(class_set)

        # convert to isat
        self.convert_to_isat()
        self.message.emit(-1, -1, " " * 18 + "| Finished.")

        return True

    def isat_to_yolo(self):
        self.message.emit(-1, -1, " " * 18 + "| -- ISAT to YOLO(OBB) --")

        # load from isat
        self.load_from_isat()

        # save to yolo obb
        cates_index_dict = {}
        index = 0
        for cat in self.cates:
            if self.ignore_background and cat == "__background__":
                continue
            cates_index_dict[cat] = index
            index += 1

        with open(
            os.path.join(self.yolo_txt_root, "classification.txt"),
            "w",
            encoding="utf-8",
        ) as f:
            for cat in self.cates:
                if self.ignore_background and cat == "__background__":
                    continue
                f.write("{}\n".format(cat))

        num_annos = len(self.annos)
        for index, (name_without_suffix, anno) in enumerate(self.annos.items()):
            if self.cancel:
                self.message.emit(-1, -1, " " * 18 + "| -- Cancel --")
                return

            txt_path = os.path.join(self.yolo_txt_root, name_without_suffix + ".txt")
            try:
                self.message.emit(
                    index + 1,
                    num_annos,
                    "{:>8d}/{:<8d} | Save yolo obb txt to {}".format(
                        index + 1, num_annos, name_without_suffix + ".txt"
                    ),
                )
                self.save_one_yolo_obb_txt(anno, txt_path, cates_index_dict)
            except Exception as e:
                self.message.emit(-1, -1, " " * 18 + "| Error: {}.".format(e))
        self.message.emit(-1, -1, " " * 18 + "| Finished.")
        return True


class OBBXANYLabelingConverter(Converter, XANYLABELING):
    def __init__(self):
        super(OBBXANYLabelingConverter, self).__init__()
        self.supported_shape_types = ["obb"]
        self.xany_json_root = None
        self.isat_json_root = None
        self.xany2isat = True

    def run(self):
        if self.xany_json_root is None or self.isat_json_root is None:
            return
        if self.xany2isat:
            self.xanylabeling_to_isat()
        else:
            self.isat_to_xanylabeling()

    def xanylabeling_to_isat(self):
        self.message.emit(-1, -1, " " * 18 + "| -- X-AnyLabeling(OBB) to ISAT --")

        self.annos.clear()
        self.cates = ()

        self.message.emit(-1, -1, " " * 18 + "| Loading from X-AnyLabeling.")
        json_files = [
            file
            for file in os.listdir(self.xany_json_root)
            if file.endswith(".json")
        ]
        num_json_files = len(json_files)
        for index, file in enumerate(json_files):
            if self.cancel:
                self.message.emit(-1, -1, " " * 18 + "| -- Cancel --")
                return

            name_without_suffix = self.remove_file_suffix(file)
            self.message.emit(
                index + 1,
                num_json_files,
                "{:>8d}/{:<8d} | Loading from {}".format(
                    index + 1, num_json_files, file
                ),
            )
            try:
                anno = self.load_one_xanylabeling_json(
                    os.path.join(self.xany_json_root, file)
                )
                if self.last_skipped:
                    self.message.emit(
                        -1,
                        -1,
                        " " * 18
                        + "| Skipped {} non-OBB shape(s) in {}.".format(
                            self.last_skipped, file
                        ),
                    )
                self.annos[name_without_suffix] = anno
            except Exception as e:
                self.message.emit(-1, -1, " " * 18 + "| Error: {}.".format(e))

        # cates
        class_set = set()
        for _, anno in self.annos.items():
            for obj in anno.objs:
                class_set.add(obj.category)
        class_set = list(class_set)
        class_set.sort()
        self.cates = tuple(class_set)

        # save to isat
        self.convert_to_isat()
        self.message.emit(-1, -1, " " * 18 + "| Finished.")
        return True

    def isat_to_xanylabeling(self):
        self.message.emit(-1, -1, " " * 18 + "| -- ISAT to X-AnyLabeling(OBB) --")

        # load from isat
        self.load_from_isat()

        # save to x-anylabeling
        num_annos = len(self.annos)
        for index, (name_without_suffix, anno) in enumerate(self.annos.items()):
            if self.cancel:
                self.message.emit(-1, -1, " " * 18 + "| -- Cancel --")
                return

            json_path = os.path.join(
                self.xany_json_root, name_without_suffix + ".json"
            )
            self.message.emit(
                index + 1,
                num_annos,
                "{:>8d}/{:<8d} | Save X-AnyLabeling json to {}".format(
                    index + 1, num_annos, name_without_suffix + ".json"
                ),
            )
            try:
                self.save_one_xanylabeling_json(anno, json_path)
            except Exception as e:
                self.message.emit(-1, -1, " " * 18 + "| Error: {}.".format(e))

        self.message.emit(-1, -1, " " * 18 + "| Finished.")
        return True


class OBBConverterDialog(QtWidgets.QDialog, Ui_Dialog):
    def __init__(self, parent, mainwindow):
        super(OBBConverterDialog, self).__init__(parent=parent)
        self.setupUi(self)
        self.mainwindow = mainwindow
        self.converter = None
        self.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        self.tabWidget.currentChanged.connect(self.tab_widget_current_changed)
        self.pushButton_close.clicked.connect(self.close)

        self.init_connect()

    def tab_widget_current_changed(self):
        if self.tabWidget.currentWidget() == self.tab_XANYLABELING:
            self.mainwindow.cfg["software"]["current_obb_converter"] = "xanylabeling"
        else:
            self.mainwindow.cfg["software"]["current_obb_converter"] = "yolo"

    def apply(self):
        self.tabWidget.setEnabled(False)
        self.pushButton_start.setEnabled(False)
        self.progressBar.reset()
        self.textBrowser.clear()

        if self.tabWidget.currentWidget() == self.tab_YOLO:
            # YOLO(OBB)
            if self.toolBox_yolo.currentWidget() == self.toolbox_item_yolo2isat:
                # yolo obb to isat
                if (
                    self.lineEdit_yolo2isat_yolo_image_root.text()
                    and self.lineEdit_yolo2isat_yolo_txt_root.text()
                    and self.lineEdit_yolo2isat_isat_json_root.text()
                ):
                    self.converter = YOLOOBBConverter()
                    self.converter.message.connect(self.print_message)
                    self.converter.yolo2isat = True
                    self.converter.yolo_images_root = (
                        self.lineEdit_yolo2isat_yolo_image_root.text()
                    )
                    self.converter.yolo_txt_root = (
                        self.lineEdit_yolo2isat_yolo_txt_root.text()
                    )
                    self.converter.isat_json_root = (
                        self.lineEdit_yolo2isat_isat_json_root.text()
                    )
                    if self.lineEdit_yolo2isat_yolo_cate_path.text():
                        self.converter.yolo_category_file = (
                            self.lineEdit_yolo2isat_yolo_cate_path.text()
                        )

                    self.converter.run()
                else:
                    QtWidgets.QMessageBox.warning(self, "", "")

            elif self.toolBox_yolo.currentWidget() == self.toolbox_item_isat2yolo:
                # isat to yolo obb
                if (
                    self.lineEdit_isat2yolo_isat_json_root.text()
                    and self.lineEdit_isat2yolo_yolo_txt_root.text()
                ):
                    self.converter = YOLOOBBConverter()
                    self.converter.message.connect(self.print_message)
                    self.converter.yolo2isat = False
                    self.converter.ignore_background = (
                        self.checkBox_ignore_background.isChecked()
                    )
                    self.converter.isat_json_root = (
                        self.lineEdit_isat2yolo_isat_json_root.text()
                    )
                    self.converter.yolo_txt_root = (
                        self.lineEdit_isat2yolo_yolo_txt_root.text()
                    )

                    self.converter.run()
                else:
                    QtWidgets.QMessageBox.warning(self, "", "")

        elif self.tabWidget.currentWidget() == self.tab_XANYLABELING:
            # X-AnyLabeling(OBB)
            if (
                self.toolBox_xanylabeling.currentWidget() == self.toolbox_item_xany2isat
            ):
                # x-anylabeling to isat
                if (
                    self.lineEdit_xany2isat_xany_json_root.text()
                    and self.lineEdit_xany2isat_isat_json_root.text()
                ):
                    self.converter = OBBXANYLabelingConverter()
                    self.converter.message.connect(self.print_message)
                    self.converter.xany2isat = True
                    self.converter.xany_json_root = (
                        self.lineEdit_xany2isat_xany_json_root.text()
                    )
                    self.converter.isat_json_root = (
                        self.lineEdit_xany2isat_isat_json_root.text()
                    )

                    self.converter.run()
                else:
                    QtWidgets.QMessageBox.warning(self, "", "")

            elif (
                self.toolBox_xanylabeling.currentWidget() == self.toolbox_item_isat2xany
            ):
                # isat to x-anylabeling
                if (
                    self.lineEdit_isat2xany_isat_json_root.text()
                    and self.lineEdit_isat2xany_xany_json_root.text()
                ):
                    self.converter = OBBXANYLabelingConverter()
                    self.converter.message.connect(self.print_message)
                    self.converter.xany2isat = False
                    self.converter.isat_json_root = (
                        self.lineEdit_isat2xany_isat_json_root.text()
                    )
                    self.converter.xany_json_root = (
                        self.lineEdit_isat2xany_xany_json_root.text()
                    )

                    self.converter.run()
                else:
                    QtWidgets.QMessageBox.warning(self, "", "")

        self.tabWidget.setEnabled(True)
        self.pushButton_start.setEnabled(True)

    def cancel(self):
        try:
            self.converter.cancel = True
        except Exception:
            pass

    def open_file(self):
        filter = ""
        lineEdit = None
        if self.sender() == self.pushButton_yolo2isat_yolo_cate_path:
            filter = "txt (*.txt)"
            lineEdit = self.lineEdit_yolo2isat_yolo_cate_path

        path, suffix = QtWidgets.QFileDialog.getOpenFileName(
            self, caption="Open file", filter=filter
        )

        if lineEdit is not None:
            if path:
                lineEdit.setText(path)
            else:
                lineEdit.setText(path)

    def open_dir(self):
        dir = QtWidgets.QFileDialog.getExistingDirectory(self, caption="Open dir")
        if self.sender() == self.pushButton_yolo2isat_yolo_image_root:
            lineEdit = self.lineEdit_yolo2isat_yolo_image_root
        elif self.sender() == self.pushButton_yolo2isat_yolo_txt_root:
            lineEdit = self.lineEdit_yolo2isat_yolo_txt_root
        elif self.sender() == self.pushButton_isat2yolo_isat_json_root:
            lineEdit = self.lineEdit_isat2yolo_isat_json_root
        elif self.sender() == self.pushButton_xany2isat_xany_json_root:
            lineEdit = self.lineEdit_xany2isat_xany_json_root
        elif self.sender() == self.pushButton_isat2xany_isat_json_root:
            lineEdit = self.lineEdit_isat2xany_isat_json_root
        else:
            lineEdit = None

        if dir:
            if lineEdit is not None:
                lineEdit.setText(dir)
        else:
            if lineEdit is not None:
                lineEdit.clear()

    def save_dir(self):
        dir = QtWidgets.QFileDialog.getExistingDirectory(self, caption="Save dir")
        if self.sender() == self.pushButton_yolo2isat_isat_json_root:
            lineEdit = self.lineEdit_yolo2isat_isat_json_root
        elif self.sender() == self.pushButton_isat2yolo_yolo_txt_root:
            lineEdit = self.lineEdit_isat2yolo_yolo_txt_root
        elif self.sender() == self.pushButton_xany2isat_isat_json_root:
            lineEdit = self.lineEdit_xany2isat_isat_json_root
        elif self.sender() == self.pushButton_isat2xany_xany_json_root:
            lineEdit = self.lineEdit_isat2xany_xany_json_root
        else:
            lineEdit = None

        if dir:
            self.save_root = dir
            if lineEdit is not None:
                lineEdit.setText(dir)
        else:
            if lineEdit is not None:
                lineEdit.clear()

    def print_message(self, index, all, message):
        if all > 0:
            self.progressBar.setMaximum(all)
        if index > 0:
            self.progressBar.setValue(index)
        if message:
            self.textBrowser.append(message)

    def init_connect(self):
        self.pushButton_start.clicked.connect(self.apply)
        self.pushButton_cancel.clicked.connect(self.cancel)
        # yolo obb to isat
        self.pushButton_yolo2isat_yolo_image_root.clicked.connect(self.open_dir)
        self.pushButton_yolo2isat_yolo_txt_root.clicked.connect(self.open_dir)
        self.pushButton_yolo2isat_yolo_cate_path.clicked.connect(self.open_file)
        self.pushButton_yolo2isat_isat_json_root.clicked.connect(self.save_dir)
        # isat to yolo obb
        self.pushButton_isat2yolo_isat_json_root.clicked.connect(self.open_dir)
        self.pushButton_isat2yolo_yolo_txt_root.clicked.connect(self.save_dir)
        # x-anylabeling to isat
        self.pushButton_xany2isat_xany_json_root.clicked.connect(self.open_dir)
        self.pushButton_xany2isat_isat_json_root.clicked.connect(self.save_dir)
        # isat to x-anylabeling
        self.pushButton_isat2xany_isat_json_root.clicked.connect(self.open_dir)
        self.pushButton_isat2xany_xany_json_root.clicked.connect(self.save_dir)
