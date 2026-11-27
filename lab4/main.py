import xml.etree.ElementTree as ET

import gradio as gr
import numpy as np
import torch
from PIL import Image
from torchvision.ops import batched_nms
from transformers import (OwlViTForObjectDetection, OwlViTProcessor,
                          Sam2Model, Sam2Processor)

# Рамка в формате [xmin, ymin, xmax, ymax] в пикселях исходного изображения
Box = list[float]

# Работаем на видеокарте, если она есть, иначе на процессоре (будет медленнее)
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

# Репозитории моделей на Hugging Face
SAM_REPO: str = "facebook/sam2.1-hiera-base-plus"
OWL_REPO: str = "google/owlvit-base-patch32"

# Понятные названия -> коды классов в XML (RDD2022).
# Нужны, чтобы пользователь вводил "pothole", а в разметке искался "D40".
ALIASES: dict[str, list[str]] = {
    "crack": ["d00", "d10", "d20"],
    "longitudinal crack": ["d00"],
    "transverse crack": ["d10"],
    "alligator crack": ["d20"],
    "pothole": ["d40"],
    "manhole": ["d50"],
}

# SAM грузится сразу при старте: он нужен в любом режиме работы.
# При первом запуске веса скачиваются с Hugging Face, дальше берутся из кэша.
sam_proc: Sam2Processor = Sam2Processor.from_pretrained(SAM_REPO)
sam: Sam2Model = Sam2Model.from_pretrained(SAM_REPO).to(DEVICE).eval()

# Кэш для OWL-ViT: детектор загружается только по требованию
_owl: dict[str, object] = {}


def get_owl() -> tuple[OwlViTProcessor, OwlViTForObjectDetection]:
    """Лениво загружает OWL-ViT и возвращает (процессор, модель).

    Нужна, чтобы не тратить память и время на старте: детектор требуется
    только когда есть объекты без рамок в XML.
    """
    # Если модель уже загружена, второй раз её не качаем и не создаём
    if not _owl:
        _owl["proc"] = OwlViTProcessor.from_pretrained(OWL_REPO)
        # .eval() выключает режим обучения (dropout и т.п.), нужен для инференса
        _owl["model"] = OwlViTForObjectDetection.from_pretrained(OWL_REPO).to(DEVICE).eval()
    return _owl["proc"], _owl["model"]  # type: ignore[return-value]


def parse_voc(path: str) -> list[tuple[str, Box]]:
    """Читает XML-разметку Pascal VOC и возвращает список (класс, рамка).

    Нужна, чтобы получить готовые рамки от разметчика: SAM по ним
    сегментирует точнее, чем по рамкам детектора.
    """
    items: list[tuple[str, Box]] = []
    # В Pascal VOC каждый размеченный объект лежит в теге <object>
    for obj in ET.parse(path).getroot().iter("object"):
        name = obj.findtext("name", "").strip()
        bb = obj.find("bndbox")
        # Объект без рамки пропускаем: SAM нечем будет его подсказать
        if bb is None:
            continue
        # Координаты в XML лежат строками, переводим в числа
        box = [float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        items.append((name, box))
    return items


def detect_by_text(image: Image.Image, names: list[str],
                   threshold: float) -> list[tuple[str, Box, float]]:
    """Ищет объекты по текстовым названиям и возвращает (класс, рамка, уверенность).

    Нужна как запасной путь, когда XML нет или в нём не хватает классов
    из списка пользователя: SAM сам текст не понимает, ему нужны рамки.
    Названия должны быть на английском. Дубли рамок одного класса
    с сильным перекрытием убираются.
    """
    proc, model = get_owl()

    # Каждое название оборачиваем в шаблон: так OWL-ViT работает лучше,
    # чем с одним голым словом (приём из CLIP)
    inputs = proc(text=[[f"a photo of {n}" for n in names]],
                  images=image, return_tensors="pt").to(DEVICE)
    # no_grad отключает расчёт градиентов: быстрее и экономит память
    with torch.no_grad():
        out = model(**inputs)

    # Размер изображения нужен, чтобы вернуть рамки в пикселях оригинала.
    # В PIL размер хранится как (ширина, высота), а модель ждёт (высота, ширина)
    target = torch.tensor([image.size[::-1]], device=DEVICE)

    # В новых версиях transformers метод называется иначе, поэтому берём
    # новый вариант, а если его нет, старый
    post = getattr(proc, "post_process_grounded_object_detection", None) \
        or proc.post_process_object_detection
    # Порог отсекает слабые рамки: чем он ниже, тем больше находок и ложных срабатываний
    res = post(out, threshold=threshold, target_sizes=target)[0]

    # OWL-ViT часто даёт несколько рамок на один объект. NMS оставляет
    # из пересекающихся (IoU > 0.5) рамок одного класса только лучшую
    keep = batched_nms(res["boxes"], res["scores"], res["labels"], iou_threshold=0.5)
    # labels содержит индексы в списке names, по ним восстанавливаем названия
    return [(names[int(res["labels"][i])], res["boxes"][i].tolist(), float(res["scores"][i]))
            for i in keep]


def segment(image: Image.Image | None, xml_file: str | None,
            objects_text: str, threshold: float
            ) -> tuple[tuple[np.ndarray, list[tuple[np.ndarray, str]]], str]:
    """Главная функция интерфейса: собирает рамки и строит по ним маски SAM 2.1.

    Рамки берутся из XML (с фильтром по списку классов, если он задан),
    недостающие классы добавляются детектором по тексту. Возвращает данные
    для AnnotatedImage (картинка + маски с подписями) и строку статуса.
    """
    if image is None:
        raise gr.Error("Загрузите изображение.")
    # SAM ждёт трёхканальное RGB; PNG с прозрачностью или ч/б надо привести
    image = image.convert("RGB")
    # Разбираем строку "pothole, crack" в список, пустые элементы выбрасываем
    wanted = [o.strip() for o in objects_text.split(",") if o.strip()]

    boxes: list[Box] = []    # найденные рамки
    labels: list[str] = []   # подписи к ним, в том же порядке
    xml_classes: list[str] = []  # классы из XML, нужны для подсказки об ошибке

    # --- Шаг 1: рамки из XML ---
    if xml_file:
        xml_items = parse_voc(xml_file)
        xml_classes = sorted({n for n, _ in xml_items})
        # Допустимые имена: введённые пользователем и их коды из словаря
        allowed: set[str] = set()
        for w in wanted:
            allowed.add(w.lower())
            allowed.update(ALIASES.get(w.lower(), []))
        for name, box in xml_items:
            # Пустой список классов означает "брать все объекты из XML"
            if not wanted or name.lower() in allowed:
                boxes.append(box)
                labels.append(name)

    # --- Шаг 2: рамки детектором для того, чего не нашлось в XML ---
    # Классы, которые уже получены из XML (напрямую или по словарю), повторно не ищем
    found = {l.lower() for l in labels}
    missing = [w for w in wanted
               if w.lower() not in found
               and not (set(ALIASES.get(w.lower(), [])) & found)]
    if missing:
        for name, box, score in detect_by_text(image, missing, threshold):
            boxes.append(box)
            # В подпись добавляем уверенность, чтобы отличать рамки детектора от XML
            labels.append(f"{name} {score:.2f}")

    # --- Проверка: хоть что-то нашли? ---
    if not boxes:
        if not xml_file and not wanted:
            raise gr.Error("Без XML нужно задать список объектов, "
                           "например: pothole, crack.")
        # Подсказка с классами из XML помогает быстро заметить опечатку в названии
        hint = f" Классы в XML: {', '.join(xml_classes)}." if xml_classes else ""
        raise gr.Error("Объекты не найдены: проверьте названия классов "
                       "или снизьте порог детектора." + hint)

    # --- Шаг 3: SAM строит маски по рамкам ---
    # input_boxes=[boxes]: внешний список означает одно изображение в пакете
    inputs = sam_proc(images=image, input_boxes=[boxes], return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        # multimask_output=False: на каждую рамку одна лучшая маска, а не три варианта
        out = sam(**inputs, multimask_output=False)
    # Маски приходят в уменьшенном размере, здесь их растягивают до размера
    # оригинала и бинаризуют. [0] берёт первое изображение пакета,
    # [:, 0] убирает ось вариантов масок.
    masks = sam_proc.post_process_masks(
        out.pred_masks.cpu(), inputs["original_sizes"])[0][:, 0]  # (N, H, W) bool

    # --- Шаг 4: упаковка результата для gr.AnnotatedImage ---
    # Нужен список пар (маска, подпись); маска приводится к float
    annotations = [(m.numpy().astype(np.float32), l) for m, l in zip(masks, labels)]
    return (np.array(image), annotations), f"Сегментировано объектов: {len(labels)}"


def build_ui() -> gr.Blocks:
    """Собирает Gradio-интерфейс и связывает кнопку с segment()."""
    with gr.Blocks(title="SAM 2.1: сегментация") as demo:
        gr.Markdown("## Сегментация объектов: SAM 2.1 Hiera-B+")
        with gr.Row():
            # Левая колонка: входные данные
            with gr.Column():
                # type="pil" отдаёт в segment() готовый объект PIL.Image
                img = gr.Image(type="pil", label="Изображение")
                # type="filepath": в segment() придёт путь к загруженному файлу
                xml = gr.File(label="Разметка XML (Pascal VOC), необязательно",
                              file_types=[".xml"], type="filepath")
                objs = gr.Textbox(label="Объекты для сегментации (через запятую)",
                                  placeholder="pothole, crack, manhole")
                thr = gr.Slider(0.01, 0.5, value=0.1, step=0.01,
                                label="Порог детектора (для объектов без XML)")
                btn = gr.Button("Сегментировать", variant="primary")
            # Правая колонка: результат
            with gr.Column():
                result = gr.AnnotatedImage(label="Результат")
                status = gr.Textbox(label="Статус", interactive=False)
        # Порядок входов совпадает с параметрами segment(), выходов с её возвратом
        btn.click(segment, [img, xml, objs, thr], [result, status])
    return demo


if __name__ == "__main__":
    build_ui().launch()