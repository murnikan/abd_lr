from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import yaml
from ultralytics import YOLO

from src.config import PROJECT_ROOT
from src.inference.types import Detection
from src.tracking.appearance import AppearanceMemory
from src.tracking.hysteresis import TrackHysteresis

logger = logging.getLogger("vision.inference")


class DetectorError(RuntimeError):
    """Ошибка загрузки или работы модели детекции."""


def resolve_model_path(model_path: str | Path) -> Path:
    """Относительный путь из конфига считаем от корня проекта."""
    path = Path(model_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def exported_metadata(model_path: Path) -> dict | None:
    """Описание экспортированной модели (папка *_rknn_model, *_ncnn_model): файл metadata.yaml,
    который ultralytics кладёт рядом с моделью. В нём задача (detect/segment) и имена классов.
    Для обычного файла весов .pt - None."""
    meta = model_path / "metadata.yaml"
    if not model_path.is_dir() or not meta.is_file():
        return None
    return yaml.safe_load(meta.read_text(encoding="utf-8"))


def resolve_device(device: str) -> str:
    """'auto' -> видеокарта, если доступна, иначе процессор."""
    device = str(device).lower()
    if device != "auto":
        return device
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def resolve_tracker(tracker: str) -> str:
    """Свой конфиг трекера (configs/bytetrack.yaml) - путь от корня проекта.
    Иначе имя встроенного конфига ultralytics ("bytetrack.yaml", "botsort.yaml")."""
    path = Path(tracker)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return str(path) if path.is_file() else tracker


class Detector:
    """Обёртка над YOLO: принимает кадр, возвращает список Detection."""

    def __init__(
        self,
        model_path: str | Path,
        confidence: float = 0.5,
        iou: float = 0.45,
        image_size: int = 640,
        device: str = "auto",
        classes: list[int] | None = None,
        keep_confidence: float | None = None,
        appearance: AppearanceMemory | None = None,
        side_confidence: dict[str, float] | None = None,
    ):
        self.model_path = resolve_model_path(model_path)
        # одна модель вместо трёх: классы из side_confidence (каска, жилет, огонь, дым)
        # не идут в tracking, а откладываются в self.side - со своим порогом для каждого класса
        self.side_confidence = {k.lower(): float(v) for k, v in (side_confidence or {}).items()}
        self.side: list[Detection] = []
        self.confidence = confidence
        # гистерезис для tracking: подтверждённый трек держится на рамках от keep_confidence;
        # appearance (возврат номера по гистограмме) работает только вместе с гистерезисом
        self.keep_confidence = keep_confidence
        self.hysteresis = (TrackHysteresis(appearance=appearance)
                           if keep_confidence is not None else None)
        self.iou = iou
        self.image_size = image_size
        self.classes = list(classes) if classes else None
        self.device = resolve_device(device)

        # модель - файл весов .pt или папка экспортированной модели (RKNN для платы, NCNN для процессора)
        if not self.model_path.exists():
            logger.error("Файл весов не найден: %s", self.model_path)
            raise DetectorError(
                f"Файл весов не найден: {self.model_path}. "
                f"Скачайте модель командой: python -m scripts.download_model "
                f"или исправьте inference.model в configs/configuration.yaml"
            )

        metadata = exported_metadata(self.model_path)
        try:
            # у экспортированной модели задачу (detect/segment) берём из её описания:
            # по имени папки ultralytics её не угадает
            self.model = (YOLO(str(self.model_path), task=metadata["task"]) if metadata
                          else YOLO(str(self.model_path)))
        except Exception as exc:
            logger.error("Не удалось загрузить модель %s: %s", self.model_path, exc)
            raise DetectorError(
                f"Файл весов повреждён или имеет неверный формат: {self.model_path} ({exc})"
            ) from exc

        # имена классов экспортированной модели - тоже из описания: обращение к model.names
        # лишний раз загрузило бы модель в память платы
        self.names: dict[int, str] = ({int(k): str(v) for k, v in metadata["names"].items()} if metadata
                                      else self.model.names)
        if self.side_confidence:
            # срабатывает после модели, но до трекера (трекер подключается позже, при первом track)
            self.model.add_callback("on_predict_postprocess_end", self._split_side)
        # время стадий последнего кадра от ultralytics: preprocess / inference / postprocess, мс
        self.last_speed: dict[str, float] = {}
        unknown = [c for c in (self.classes or []) if c not in self.names]
        if unknown:
            logger.error("Классов %s нет в модели %s", unknown, self.model_path.name)
            raise DetectorError(
                f"В модели {self.model_path.name} нет классов с номерами {unknown}. "
                f"Доступные: {self.names}. Исправьте inference.classes в configs/configuration.yaml"
            )
        logger.info(
            "Модель загружена: %s, устройство: %s, conf=%.2f, keep=%s, классы: %s",
            self.model_path.name, self.device, self.confidence, self.keep_confidence,
            [self.names[c] for c in self.classes] if self.classes else "все",
        )

    def require_classes(self, class_names: list[str]) -> None:
        """Проверяет, что в модели есть классы с такими именами (без учёта регистра)."""
        available = {str(n).lower() for n in self.names.values()}
        missing = [c for c in class_names if c.lower() not in available]
        if missing:
            logger.error("В модели %s нет классов %s", self.model_path.name, missing)
            raise DetectorError(
                f"В модели {self.model_path.name} нет классов {missing}. "
                f"Доступные: {sorted(available)}. Исправьте имена классов в configs/configuration.yaml"
            )

    def predict(self, frame: np.ndarray) -> list[Detection]:
        """Детекция на одном кадре (BGR, как отдаёт OpenCV), без tracking."""
        try:
            result = self.model.predict(frame, **self._common_args())[0]
        except Exception as exc:
            logger.error("Ошибка инференса: %s", exc)
            raise DetectorError(f"Ошибка инференса: {exc}") from exc
        return self._main_only(self._to_detections(result))

    def track(self, frame: np.ndarray, tracker: str = "bytetrack.yaml") -> list[Detection]:
        """Детекция + tracking: у каждого объекта появляется track_id,
        который сохраняется между кадрами (persist=True).

        С гистерезисом модель отдаёт трекеру и слабые рамки (от keep_confidence):
        ByteTrack продлевает по ним уже известные треки при частичном перекрытии.
        Затем TrackHysteresis оставляет только треки, хоть раз достигшие
        основного порога confidence."""
        args = self._common_args()
        if self.hysteresis is not None:
            args["conf"] = min([self.keep_confidence, self.confidence, *self.side_confidence.values()])
        try:
            result = self.model.track(frame, persist=True, tracker=resolve_tracker(tracker), **args)[0]
        except Exception as exc:
            logger.error("Ошибка tracking: %s", exc)
            raise DetectorError(f"Ошибка tracking: {exc}") from exc
        detections = self._to_detections(result)
        if self.hysteresis is not None:
            return self.hysteresis.filter(detections, self.confidence, frame)
        return self._main_only(detections)

    def _main_only(self, detections: list[Detection]) -> list[Detection]:
        """С побочными классами модель запускается с порогом ниже основного - отсекаем."""
        if not self.side_confidence:
            return detections
        return [d for d in detections if d.confidence >= self.confidence]

    def side_classes(self) -> set[int]:
        return {i for i, n in self.names.items() if str(n).lower() in self.side_confidence}

    def _split_side(self, predictor) -> None:
        """Убирает из результата модели «побочные» классы, чтобы их не трогал трекер,
        и сохраняет их в self.side (с порогом уверенности каждого класса)."""
        side_ids = self.side_classes()
        self.side = []
        for i, result in enumerate(predictor.results):
            is_side = [int(c) in side_ids for c in result.boxes.cls.tolist()]
            side = [k for k, flag in enumerate(is_side) if flag]
            main = [k for k, flag in enumerate(is_side) if not flag]
            self.side += [d for d in self._to_detections(result[side], keep_speed=True)
                          if d.confidence >= self.side_confidence[d.class_name.lower()]]
            predictor.results[i] = result[main]

    def _common_args(self) -> dict:
        return {
            "conf": min([self.confidence, *self.side_confidence.values()]),
            "iou": self.iou,
            "imgsz": self.image_size,
            "classes": self.classes,
            "device": self.device,
            "verbose": False,
        }

    def _to_detections(self, result, keep_speed: bool = False) -> list[Detection]:
        """Перевод результата ultralytics в наш нейтральный формат Detection."""
        if not keep_speed:
            self.last_speed = dict(getattr(result, "speed", None) or {})
        detections: list[Detection] = []
        # у модели сегментации есть контуры масок (в пикселях кадра), по одному на рамку
        contours = result.masks.xy if getattr(result, "masks", None) is not None else None
        for k, box in enumerate(result.boxes):
            class_id = int(box.cls.item())
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            track_id = None if box.id is None else int(box.id.item())
            mask = None
            if contours is not None and len(contours[k]) >= 3:
                mask = [[int(x), int(y)] for x, y in contours[k]]
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=str(self.names[class_id]),
                    confidence=float(box.conf.item()),
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    track_id=track_id,
                    mask=mask,
                )
            )
        return detections
