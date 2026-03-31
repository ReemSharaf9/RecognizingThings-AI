import cv2
import numpy as np
from ultralytics import YOLO

class ObjectDetector:
    def __init__(self, model_type='yolov8n.pt', confidence_threshold=0.5):
        self.confidence_threshold = confidence_threshold
        self.model = YOLO(model_type)
        print("YOLOv8 model loaded successfully!")
    
    def detect_objects(self, image):
        results = self.model(image)
        detections = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                confidence = box.conf.item()
                if confidence >= self.confidence_threshold:
                    class_id = int(box.cls.item())
                    class_name = self.model.names[class_id]
                    bbox = box.xyxy[0].tolist()
                    
                    obj_info = {
                        'class': class_name,
                        'confidence': confidence,
                        'bbox': [int(coord) for coord in bbox]
                    }
                    detections.append(obj_info)
        return detections
    
    def draw_detections(self, image, detections):
        img_with_boxes = image.copy()
        for detection in detections:
            bbox = detection['bbox']
            class_name = detection['class']
            confidence = detection['confidence']
            
            color = (0, 255, 0)
            cv2.rectangle(img_with_boxes, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            label = f"{class_name}: {confidence:.2f}"
            cv2.putText(img_with_boxes, label, (bbox[0], bbox[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return img_with_boxes

def main():
    detector = ObjectDetector('yolov8m.pt')
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open camera")
        return
    
    print("Camera is active. Press ESC to exit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        detections = detector.detect_objects(frame)
        result_frame = detector.draw_detections(frame, detections)
        
        cv2.putText(result_frame, f"Objects: {len(detections)}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(result_frame, "Press ESC to exit",
                   (10, result_frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow('Object Detection - YOLOv8', result_frame)
        
        if cv2.waitKey(1) & 0xFF == 27:
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("Program ended")

if __name__ == "__main__":
    main()