from inference import get_model
import supervision as sv
import cv2

def DetectGarbage(modelId="garbage-yzrfd/1" ,imagePath="F:/coding/Excersies/Python/GarbageDetection/Media/garbage_5.jpeg"):
    image = cv2.imread(imagePath)

    image = cv2.imread(imagePath)
    if image is None:
        raise FileNotFoundError(f"Image not found at {imagePath}")

    model = get_model(model_id=modelId)

    results = model.infer(image)[0]

    print(results)
    detections = sv.Detections.from_inference(results)

    bounding_box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    annotated_image = bounding_box_annotator.annotate(
        scene=image, detections=detections)
    annotated_image = label_annotator.annotate(
        scene=annotated_image, detections=detections)

    sv.plot_image(annotated_image)


DetectGarbage()