| Показатель | YOLOv12s | Источник |
|---|---:|---|
| Год выхода | 2025 | [Ultralytics — YOLO12](https://docs.ultralytics.com/models/yolo12/) |
| Входное разрешение | 640×640 | [Ultralytics — YOLO12](https://docs.ultralytics.com/models/yolo12/) |
| FLOPs | 21.4 GFLOPs (в некоторых сборках указано 19.4 GFLOPs) | [YOLOv12: Attention-Centric Real-Time Object Detectors](https://ar5iv.labs.arxiv.org/html/2502.12524), [Ultralytics — YOLO12](https://docs.ultralytics.com/models/yolo12/) |
| Параметры | 9.3 млн | [Ultralytics — YOLO12](https://docs.ultralytics.com/models/yolo12/) |
| Скорость, T4 TensorRT | 2.61 мс/изображение — примерно 383 FPS | [Ultralytics — YOLO12](https://docs.ultralytics.com/models/yolo12/) |
| Скорость, RTX 3080 / A5000 / A6000 | 2.9 / 2.5 / 2.5 мс (FP32) и 1.5 / 1.5 / 1.4 мс (FP16) | [YOLOv12: Attention-Centric Real-Time Object Detectors](https://ar5iv.labs.arxiv.org/html/2502.12524) |


| Показатель | Значение | Источник |
|---|---|---|
| Год выхода | Январь 2021 | [Hugging Face — openai/clip-vit-base-patch16](https://huggingface.co/openai/clip-vit-base-patch16), [OpenAI — CLIP](https://openai.com/index/clip/) |
| Вход | 224×224 RGB | [Hugging Face — openai/clip-vit-base-patch16](https://huggingface.co/openai/clip-vit-base-patch16) |
| Архитектура визуальной части | ViT-B/16: 12 блоков, ширина 768, 12 голов, патч 16×16 | [Hugging Face — openai/clip-vit-base-patch16](https://huggingface.co/openai/clip-vit-base-patch16), [OpenAI — CLIP](https://openai.com/index/clip/) |
| Параметры визуального энкодера | ~86 млн | [Hugging Face — CLIP ViT-B/16 GGUF](https://huggingface.co/cstr/clip-vit-base-patch16-GGUF), [QA-CLIP ViT-B/16](https://huggingface.co/TencentARC/QA-CLIP-ViT-B-16) |
| Параметры полной CLIP-пары | ~150 млн (визуальный + текстовый энкодеры) | [Object ReID Benchmark — Models](https://github.com/moiiai-tech/object-reid-benchmark/blob/main/benchmark/models/MODELS.md) |
| FLOPs визуального энкодера | ~17.5 GFLOPs на одно изображение при 224×224 | [OpenAI — CLIP](https://openai.com/index/clip/), [Hugging Face — openai/clip-vit-base-patch16](https://huggingface.co/openai/clip-vit-base-patch16) |
| Размерность эмбеддинга | 512 | [Hugging Face — openai/clip-vit-base-patch16](https://huggingface.co/openai/clip-vit-base-patch16), [OpenAI — CLIP](https://openai.com/index/clip/) |
| Скорость | Зависит от GPU и реализации; это энкодер эмбеддингов, а не детектор с фиксированным «FPS» | [Hugging Face — openai/clip-vit-base-patch16](https://huggingface.co/openai/clip-vit-base-patch16) |


# Отчет

Для детекция была использована дообученая модель YOLOv12s. дообучение модели заняло около 2 часов. Объекты на изображении в нестандартном виде съемки от того, что было в обучающей модель определяет, но рисует слишком большие рамки, при уминьшении порога уверенности становиться множество рамок, которые не обхеденяются. Доля уверености в пределах от 0.3 - 0,52.

Для распознования дефектов была использована предобученая модель CLIP, дополнительно не дообучалась, дефекты тоже распознает с хорошей долей вероятности {40% - crack, 60 - pathole}.