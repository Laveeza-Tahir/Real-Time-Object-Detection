import cv2
import mediapipe as mp
import torch
import torchvision.transforms as transforms
from PIL import Image
from resnet import ResNetForGrayscale  # ✅ CNN Model import

# ✅ Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# ✅ Load Trained CNN Model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ResNetForGrayscale(num_classes=26).to(device)  # ✅ 26 Classes (A-Z)
model.load_state_dict(torch.load("checkpoints/best_resnet_model.pth", map_location=device))
model.eval()  # ✅ Set to Evaluation Mode

# ✅ Image Preprocessing Function
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),  # Convert to grayscale
    transforms.Resize((224, 224)),  # Resize images
    transforms.ToTensor(),  # Convert to tensor
    transforms.Normalize((0.5,), (0.5,))  # Normalize
])

# ✅ Define Class Labels (A-Z)
class_labels = [chr(i) for i in range(65, 91)]  # A-Z ke ASCII codes

# ✅ Open Webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # 💡 Frame ko 180-degree rotate karo agar camera ulta hai
    frame = cv2.rotate(frame, cv2.ROTATE_180)

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # ✅ Process Frame & Detect Hands
    result = hands.process(rgb_frame)

    hand_boxes = []

    if result.multi_hand_landmarks:
        for idx, hand_landmarks in enumerate(result.multi_hand_landmarks):
            
            # ✅ Confidence Score le lo for each detected hand
            confidence = result.multi_handedness[idx].classification[0].score

            x_min, y_min = float("inf"), float("inf")
            x_max, y_max = float("-inf"), float("-inf")

            for lm in hand_landmarks.landmark:
                x, y = int(lm.x * frame.shape[1]), int(lm.y * frame.shape[0])
                x_min, y_min = min(x, x_min), min(y, y_min)
                x_max, y_max = max(x, x_max), max(y, y_max)

            area = (x_max - x_min) * (y_max - y_min)
            center_x = (x_min + x_max) // 2
            center_y = (y_min + y_max) // 2
            hand_boxes.append((x_min, y_min, x_max, y_max, area, center_x, center_y))

        # ✅ Step 2: Select only the LARGEST hand box
        if hand_boxes:
            hand_boxes.sort(key=lambda x: x[4], reverse=True)  # sort by area
            x_min, y_min, x_max, y_max, _, _, _ = hand_boxes[0]  # only biggest hand

            # ✅ Expand bounding box
            width = x_max - x_min
            height = y_max - y_min
            expand_w = int(0.5 * width)
            expand_h = int(0.5 * height)
            x_min = max(0, x_min - expand_w // 2)
            y_min = max(0, y_min - expand_h // 2)
            x_max = min(frame.shape[1] - 1, x_max + expand_w // 2)
            y_max = min(frame.shape[0] - 1, y_max + expand_h // 2)

            # ✅ Crop and Predict
            hand_img = frame[y_min:y_max, x_min:x_max]

            # ✅ Step 1: Collect all detected hand boxes with confidence
            if hand_img.size != 0:
                pil_img = Image.fromarray(cv2.cvtColor(hand_img, cv2.COLOR_BGR2RGB))
                input_tensor = transform(pil_img).unsqueeze(0).to(device)

                with torch.no_grad():
                    output = model(input_tensor)
                    pred_idx = torch.argmax(output, dim=1).item()
                    pred_label = class_labels[pred_idx]

                # ✅ Draw prediction
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                # ✅ Only process if confidence is greater than 60%
                if confidence >= 0.6:
                    cv2.putText(frame, f"Prediction: {pred_label}", (x_min, y_min - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # if result.multi_hand_landmarks:
    #     for hand_landmarks in result.multi_hand_landmarks:
    # if result.multi_hand_landmarks and result.multi_handedness:
    #     for idx, hand_landmarks in enumerate(result.multi_hand_landmarks):
            # ✅ Confidence Score le lo
            # confidence = result.multi_handedness[idx].classification[0].score
            # if confidence < 0.7:
            #     continue  # Skip low-confidence hands
            # # ✅ Extract Hand Bounding Box
            # x_min, y_min = float("inf"), float("inf")
            # x_max, y_max = float("-inf"), float("-inf")

            # for lm in hand_landmarks.landmark:
            #     x, y = int(lm.x * frame.shape[1]), int(lm.y * frame.shape[0])
            #     x_min, y_min = min(x, x_min), min(y, y_min)
            #     x_max, y_max = max(x, x_max), max(y, y_max)

            # # ✅ Increase Bounding Box Size by 50%
            # width = x_max - x_min
            # height = y_max - y_min

            # expand_w = int(0.5 * width)  # 50% extra width
            # expand_h = int(0.5 * height)  # 50% extra height

            # x_min = max(0, x_min - expand_w // 2)  # Expand left
            # y_min = max(0, y_min - expand_h // 2)  # Expand top
            # x_max = min(frame.shape[1] - 1, x_max + expand_w // 2)  # Expand right
            # y_max = min(frame.shape[0] - 1, y_max + expand_h // 2)  # Expand bottom

            # # ✅ Crop Hand Region for Model Prediction
            # hand_img = frame[y_min:y_max, x_min:x_max]

            # if hand_img.size != 0:
            #     # ✅ Convert to PIL Image & Apply Transform
            #     pil_img = Image.fromarray(cv2.cvtColor(hand_img, cv2.COLOR_BGR2RGB))
            #     input_tensor = transform(pil_img).unsqueeze(0).to(device)

            #     # ✅ Predict with CNN Model
            #     with torch.no_grad():
            #         output = model(input_tensor)
            #         pred_idx = torch.argmax(output, dim=1).item()
            #         pred_label = class_labels[pred_idx]

            #     # ✅ Draw Bounding Box & Label
            #     cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            #     cv2.putText(frame, f"Prediction: {pred_label}", (x_min, y_min - 10),
            #                 cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # ✅ Show Output
    cv2.imshow("ASL Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
