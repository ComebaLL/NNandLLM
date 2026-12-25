import re
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from ultralytics import YOLO
from transformers import CLIPModel, CLIPProcessor

MODEL_NAME: str = "road_damage_best.pt"    # файл с весами дообученной модели YOLO
model: YOLO = YOLO(MODEL_NAME)             # загруженная модель детекции дефектов

NAME2ID: dict[str, int] = {name: i for i, name in model.names.items()}   # название класса -> его номер
CLASS_CHOICES: list[str] = list(NAME2ID)                                 # названия классов для чекбоксов


def detect(
    image: np.ndarray | None,
    classes: list[str],
    max_per_class: float,
    conf: float,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Обработчик кнопки: ищет дефекты на картинке моделью YOLO.

    Аргументы:
        image: исходная картинка в формате RGB или None, если её не загрузили.
        classes: названия классов, выбранных в интерфейсе.
        max_per_class: максимальное число объектов каждого класса.
        conf: минимальная уверенность модели (от 0 до 1).

    Возвращает:
        Кортеж из двух элементов: картинка с рамками (RGB) и таблица
        найденных объектов (класс, уверенность, координаты рамки).
        Если ничего не найдено, то исходная картинка и пустая таблица.
    """
    if image is None:
        raise gr.Error("Загрузите изображение")
    if not classes:
        raise gr.Error("Выберите хотя бы один класс")

    # Gradio отдаёт RGB, ultralytics для numpy ждёт BGR; [..., ::-1] переставляет каналы
    bgr: np.ndarray = image[..., ::-1]                 # картинка с порядком каналов BGR
    result = model.predict(                            # результат детекции для одной картинки
        bgr,
        conf=conf,                                # порог уверенности: слабее этого рамки отбрасываются
        classes=[NAME2ID[c] for c in classes],    # названия из чекбоксов -> номера классов; остальные классы модель игнорирует
        verbose=False,                            # не печатать лог в консоль на каждый запрос
    )[0]                                          # predict возвращает список (по одному элементу на картинку), берём первый

    # Классы и уверенности всех найденных рамок как numpy-массивы
    # (.cpu() нужен, если модель работала на GPU: numpy не умеет читать тензоры из видеопамяти)
    cls: np.ndarray = result.boxes.cls.cpu().numpy().astype(int)    # номер класса каждой рамки
    scores: np.ndarray = result.boxes.conf.cpu().numpy()            # уверенность каждой рамки

    # Лимит на класс
    # Для каждого класса оставляем max_per_class рамок с наибольшей уверенностью.
    keep: list[int] = []                   # индексы рамок, которые останутся в результате
    for c in np.unique(cls):               # c: номер очередного найденного класса
        idx: np.ndarray = np.where(cls == c)[0]                       # индексы рамок этого класса
        idx = idx[np.argsort(-scores[idx])][: int(max_per_class)]     # сортировка по убыванию уверенности + обрезка до N
        keep.extend(idx.tolist())

    # Ничего не найдено (или всё отсеяно): возвращаем исходную картинку и пустую таблицу с заголовками
    if not keep:
        return image, pd.DataFrame(columns=["класс", "уверенность", "x1", "y1", "x2", "y2"])

    keep.sort()                        # возвращаем исходный порядок рамок
    result = result[keep]              # оставляем в результате только отобранные рамки
    annotated: np.ndarray = result.plot()[..., ::-1]  # картинка с рамками и подписями; plot() отдаёт BGR, переводим в RGB

    # Координаты рамок в пикселях: левый верхний (x1, y1) и правый нижний (x2, y2) углы
    xyxy: np.ndarray = result.boxes.xyxy.cpu().numpy().round().astype(int)
    table: pd.DataFrame = pd.DataFrame({    # таблица найденных объектов
        "класс": [model.names[int(c)] for c in result.boxes.cls.cpu().numpy()],   # номер класса -> название
        "уверенность": result.boxes.conf.cpu().numpy().round(3),
        "x1": xyxy[:, 0], "y1": xyxy[:, 1], "x2": xyxy[:, 2], "y2": xyxy[:, 3],
    })
    return annotated, table            # порядок совпадает с outputs в btn.click: [out_img, out_tbl]


# Модель 2: CLIP, классификация снимка по текстовым описаниям
#
# CLIP сравнивает картинку с текстами и выдаёт, насколько каждый из них подходит.
# https://huggingface.co/openai/clip-vit-base-patch16
MODEL_ID: str = "openai/clip-vit-base-patch16"        # идентификатор модели CLIP на Hugging Face

BASE_DIR: Path = Path(__file__).resolve().parent      # папка скрипта, здесь лежит кэш модели

_clip: dict[str, Any] = {}                            # кэш: модель, процессор и устройство


def get_clip() -> tuple[CLIPModel, CLIPProcessor, str]:
    """Загружает CLIP при первом вызове, дальше берёт из кэша.

    Возвращает:
        Кортеж: модель CLIP, её процессор (готовит текст и картинку)
        и название устройства ("cuda" или "cpu").
    """
    if not _clip:
        device: str = "cuda" if torch.cuda.is_available() else "cpu"    # где выполнять вычисления

        model: CLIPModel = CLIPModel.from_pretrained(    # локальная переменная: модель CLIP, не YOLO
            MODEL_ID,
            cache_dir=str(BASE_DIR),
            local_files_only=True
        ).to(device).eval()

        processor: CLIPProcessor = CLIPProcessor.from_pretrained(    # подготовка входных данных для CLIP
            MODEL_ID,
            cache_dir=str(BASE_DIR),
            local_files_only=True
        )

        _clip["model"] = model
        _clip["proc"] = processor
        _clip["dev"] = device

        print(f"[CLIP] Загружена {MODEL_ID} на {device}")

    return _clip["model"], _clip["proc"], _clip["dev"]


def parse_labels(text: str | None) -> list[str]:
    """Разбивает строку 'pothole, crack; manhole' на список описаний.

    Аргументы:
        text: строка с описаниями через запятую, ';' или перенос строки.

    Возвращает:
        Список описаний без лишних пробелов и пустых элементов.
    """
    return [t.strip() for t in re.split(r"[,;\n]", text or "") if t.strip()]


@torch.no_grad()
def clip_probs(image: Image.Image, labels: list[str]) -> np.ndarray:
    """Считает вероятности по всем описаниям для одного снимка.

    Аргументы:
        image: картинка в формате PIL.
        labels: список текстовых описаний.

    Возвращает:
        Массив вероятностей в том же порядке, что и labels (сумма = 1).
    """
    model_, proc, dev = get_clip()    # модель CLIP, процессор и устройство
    prompts: list[str] = [f"a photo of {l}" for l in labels]   # шаблон из статьи CLIP: так он работает лучше, чем с голым словом
    inp = proc(text=prompts, images=image, return_tensors="pt", padding=True).to(dev)    # тензоры для модели
    logits: torch.Tensor = model_(**inp).logits_per_image      # оценки сходства, форма (1, число описаний)
    return logits.softmax(dim=1)[0].cpu().numpy()


def clip_classify(
    image: Image.Image | None,
    query: str
) -> dict[str, float]:
    """Обработчик вкладки CLIP.

    Аргументы:
        image: картинка в формате PIL или None, если её не загрузили.
        query: что искать, строка с описаниями.
        background: фоновые описания, с которыми идёт сравнение.

    Возвращает:
        Словарь {описание: вероятность} для компонента gr.Label.
    """
    if image is None:
        raise gr.Error("Загрузите изображение")
    queries: list[str] = parse_labels(query)    # описания, введённые пользователем
    if not queries:
        raise gr.Error("Введите хотя бы одно описание (на английском), например: pothole, crack")
    if len(queries) > 10:
        raise gr.Error("Не больше 10 описаний за раз")

    # Фоновые описания нужны как конкуренты: softmax всегда делит вероятность между вариантами,
    # и без фона одно из ваших описаний получило бы вероятность около 1 на любом снимке.
    labels: list[str] = queries                           # все описания для сравнения

    p: np.ndarray = clip_probs(image.convert("RGB"), labels)  # вероятность каждого описания
    return {label: float(v) for label, v in zip(labels, p)}


# Интерфейс: две вкладки
with gr.Blocks(title="Road Damage Detection") as demo:    # demo: всё веб-приложение
    gr.Markdown("## Детекция дефектов дорожного покрытия")

    with gr.Tabs():
        # вкладка 1: YOLO
        with gr.Tab("YOLOv12 (дообученная)"):
            with gr.Row():
                with gr.Column():
                    img = gr.Image(type="numpy", label="Изображение")    # поле загрузки картинки
                    classes = gr.CheckboxGroup(                          # выбор классов
                        CLASS_CHOICES, value=CLASS_CHOICES, label="Классы для детекции"
                    )
                    max_per_class = gr.Slider(1, 100, value=20, step=1,  # лимит объектов на класс
                                              label="Макс. объектов на каждый класс")
                    conf = gr.Slider(0.05, 1.0, value=0.30, step=0.05,   # порог уверенности
                                     label="Минимальная уверенность")
                    btn = gr.Button("Детектировать", variant="primary")  # кнопка запуска
                with gr.Column():
                    out_img = gr.Image(label="Результат")                # картинка с рамками
                    out_tbl = gr.Dataframe(label="Найденные объекты")    # таблица объектов

            btn.click(detect, [img, classes, max_per_class, conf], [out_img, out_tbl])

        # вкладка 2: CLIP
        with gr.Tab("CLIP (описание по тексту)"):
            gr.Markdown(
                "Опишите, что может быть на снимке, на английском (CLIP обучен на английских подписях), "
                "через запятую."
            )
            with gr.Row():
                with gr.Column():
                    c_img = gr.Image(type="pil", label="Изображение")    # поле загрузки картинки
                    c_query = gr.Textbox(                                # что искать
                        value="pothole, crack in asphalt, manhole cover",
                        label="Что искать (через запятую)",
                    )
                    c_btn = gr.Button("Определить", variant="primary")   # кнопка запуска
                with gr.Column():
                    c_out = gr.Label(num_top_classes=15, label="Вероятности по описаниям")    # результат

            c_btn.click(clip_classify, [c_img, c_query], c_out)

if __name__ == "__main__":
    demo.launch()