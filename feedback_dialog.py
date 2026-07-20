"""Dialogs and display helpers for waveform classification feedback."""

from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from feedback_store import CLASS_NAMES


def format_training_status(store):
    status = store.get_state("last_training_status")
    reason = store.get_state("last_training_reason") or ""
    generation = store.get_state("active_generation")
    if status == "queued":
        return "训练状态：后台优化进程已提交"
    if status == "pending" or (store.is_dirty() and status != "queued"):
        return "训练状态：等待应用退出后优化"
    if status == "activated":
        suffix = f"，当前第 {generation} 代" if generation else ""
        return f"训练状态：优化完成并已启用{suffix}"
    if status == "retained":
        return "训练状态：优化已完成，样本不足或未提升，保留当前模型"
    if status == "failed":
        return f"训练状态：优化失败（{reason or '未知错误'}）"
    if status == "locked":
        return "训练状态：已有另一个优化进程正在运行"
    return "训练状态：尚无待优化记录"


def choose_correct_label(parent, base_label, base_confidence, current_label=None):
    prompt = (
        f"基础预测：{base_label} ({base_confidence * 100:.0f}%)\n"
        "请选择正确类别："
    )
    initial = CLASS_NAMES.index(current_label) if current_label in CLASS_NAMES else 0
    label, accepted = QInputDialog.getItem(
        parent, "纠正分类", prompt, list(CLASS_NAMES), initial, False
    )
    return str(label) if accepted else None


def format_classification_text(daynight, result, with_tooltip=False):
    if result is None:
        value = daynight
        tooltip = daynight
    elif result.source == "manual_exact":
        value = f"{daynight} | {result.effective_label}（人工纠正）"
        tooltip = (
            f"基础预测 {result.base_label} {result.base_confidence * 100:.0f}% "
            f"→ 人工标签 {result.effective_label}"
        )
    elif result.source == "adapter":
        value = f"{daynight} | {result.effective_label}（纠错模型）"
        similarity = result.correction_similarity
        suffix = f"，相似度 {similarity:.3f}" if similarity is not None else ""
        tooltip = (
            f"基础预测 {result.base_label} {result.base_confidence * 100:.0f}% "
            f"→ 纠错模型 {result.effective_label}{suffix}"
        )
    else:
        value = (
            f"{daynight} | {result.base_label} "
            f"({result.base_confidence * 100:.0f}%)"
        )
        tooltip = value
    return (value, tooltip) if with_tooltip else value


class FeedbackManagerDialog(QDialog):
    feedback_changed = pyqtSignal()

    HEADERS = ("时间", "文件", "片段", "基础预测", "人工标签", "状态", "训练代次")

    def __init__(self, store, parent=None):
        super().__init__(parent)
        self.store = store
        self.setWindowTitle("纠错记录管理")
        self.resize(920, 480)
        layout = QVBoxLayout(self)
        self.training_status = QLabel()
        self.training_status.setWordWrap(True)
        layout.addWidget(self.training_status)
        self.table = QTableWidget(0, len(self.HEADERS))
        self.table.setHorizontalHeaderLabels(self.HEADERS)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSortingEnabled(True)
        layout.addWidget(self.table)

        buttons = QHBoxLayout()
        modify = QPushButton("修改标签…")
        modify.clicked.connect(self._modify)
        self.toggle_button = QPushButton("取消/重新启用")
        self.toggle_button.clicked.connect(self._toggle)
        export = QPushButton("导出 CSV…")
        export.clicked.connect(self._export)
        close = QPushButton("关闭")
        close.clicked.connect(self.accept)
        buttons.addWidget(modify)
        buttons.addWidget(self.toggle_button)
        buttons.addWidget(export)
        buttons.addStretch()
        buttons.addWidget(close)
        layout.addLayout(buttons)
        self.reload()

    def reload(self):
        self.training_status.setText(format_training_status(self.store))
        records = sorted(
            self.store.list_records(), key=lambda record: record.updated_at, reverse=True
        )
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(records))
        for row, record in enumerate(records):
            values = (
                record.updated_at,
                Path(record.source_name).name,
                str(record.piece_index + 1),
                f"{record.base_label} ({record.base_confidence * 100:.0f}%)",
                record.corrected_label,
                "已启用" if record.enabled else "已取消",
                "" if record.trained_generation is None else str(record.trained_generation),
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 0:
                    item.setData(Qt.UserRole, record.waveform_hash)
                self.table.setItem(row, column, item)
        self.table.setSortingEnabled(True)
        self.table.resizeColumnsToContents()

    def _selected_record(self):
        row = self.table.currentRow()
        if row < 0:
            QMessageBox.information(self, "提示", "请先选择一条纠错记录")
            return None
        item = self.table.item(row, 0)
        return self.store.get_record(item.data(Qt.UserRole)) if item else None

    def _modify(self):
        record = self._selected_record()
        if record is None:
            return
        label = choose_correct_label(
            self, record.base_label, record.base_confidence, record.corrected_label
        )
        if label is None:
            return
        try:
            self.store.reenable_feedback(record.waveform_hash, label)
        except Exception as error:
            QMessageBox.critical(self, "保存失败", str(error))
            return
        self.reload()
        self.feedback_changed.emit()

    def _toggle(self):
        record = self._selected_record()
        if record is None:
            return
        try:
            if record.enabled:
                self.store.cancel_feedback(record.waveform_hash)
            else:
                self.store.reenable_feedback(
                    record.waveform_hash, record.corrected_label
                )
        except Exception as error:
            QMessageBox.critical(self, "保存失败", str(error))
            return
        self.reload()
        self.feedback_changed.emit()

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "导出纠错记录", "feedback.csv", "CSV 文件 (*.csv)"
        )
        if not path:
            return
        try:
            self.store.export_csv(path)
        except Exception as error:
            QMessageBox.critical(self, "导出失败", str(error))
            return
        QMessageBox.information(self, "导出完成", f"已保存到：\n{path}")
