from ultralytics import YOLO
import cv2

# YOLOv8 ka pre-trained model load karo
model = YOLO("yolov8n.pt")

# Camera ko open karo
cap = cv2.VideoCapture(0)  # '0' ka matlab laptop ka webcam, external cam ke liye '1' ya '2' use karo

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # 💡 Frame ko 180-degree rotate karo agar camera ulta hai
    frame = cv2.rotate(frame, cv2.ROTATE_180)
    
    # Model se prediction lo
    results = model(frame)

    # Detected objects ko frame pe draw karo
    annotated_frame = results[0].plot()  # Auto draw bounding boxes

    # Show the output
    cv2.imshow("Real-Time Object Detection", annotated_frame)

    # 'q' dabane se loop band ho jaye
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
