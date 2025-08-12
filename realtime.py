from inference import get_model
import supervision as sv
import cv2

def OpenCamera(camera=0):
    return cv2.VideoCapture(camera)


def RealTimeDetection(modelId="garbage-yzrfd/1"):
    model = get_model(model_id=modelId)

    cap = OpenCamera()

    # إعداد المعلقين (Annotators) مرة وحدة
    bounding_box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # استدعي النموذج على الفريم
        results = model.infer(frame)[0]

        # حول النتائج لكائنات Detections في مكتبة supervision
        detections = sv.Detections.from_inference(results)

        # ارسم الصناديق على الفريم
        annotated_frame = bounding_box_annotator.annotate(scene=frame, detections=detections)
        annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections)

        # عرض الفريم المعلق
        cv2.imshow("Real-time Waste Detection", annotated_frame)

        # خروج بالضغط على زر q
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()



RealTimeDetection()