import cv2 
import numpy as np
import time
from tkinter import Tk, Button, Label, filedialog

# ------------------ Disease Detection (Improved) ------------------
def detect_disease(image):
    image = cv2.resize(image, (400, 400))

    # ----------- STEP 1: Denoising -----------
    blurred = cv2.GaussianBlur(image, (5,5), 0)

    # ----------- STEP 2: Leaf Segmentation (Green Detection) -----------
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    lower_green = np.array([25, 40, 40])
    upper_green = np.array([90, 255, 255])
    leaf_mask = cv2.inRange(hsv, lower_green, upper_green)

    # Clean leaf mask
    kernel = np.ones((5,5), np.uint8)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel)

    # ----------- STEP 3: Disease Detection (HSV + LAB) -----------
    # HSV (yellow + brown)
    lower_yellow = np.array([15, 80, 80])
    upper_yellow = np.array([35, 255, 255])
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)

    lower_brown = np.array([5, 50, 50])
    upper_brown = np.array([20, 255, 200])
    mask_brown = cv2.inRange(hsv, lower_brown, upper_brown)

    hsv_disease = cv2.bitwise_or(mask_yellow, mask_brown)

    # LAB color space (better color separation)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # Diseased areas tend to have high 'a' values
    _, lab_mask = cv2.threshold(a, 140, 255, cv2.THRESH_BINARY)

    # Combine HSV + LAB
    disease_mask = cv2.bitwise_or(hsv_disease, lab_mask)

    # ----------- STEP 4: Apply only on leaf area -----------
    disease_mask = cv2.bitwise_and(disease_mask, leaf_mask)

    # ----------- STEP 5: Noise Removal -----------
    disease_mask = cv2.morphologyEx(disease_mask, cv2.MORPH_OPEN, kernel)
    disease_mask = cv2.dilate(disease_mask, kernel, iterations=1)

    # ----------- STEP 6: Severity Calculation (IMPORTANT FIX) -----------
    leaf_pixels = np.sum(leaf_mask > 0)
    infected_pixels = np.sum(disease_mask > 0)

    if leaf_pixels == 0:
        infection = 0
    else:
        infection = (infected_pixels / leaf_pixels) * 100

    # ----------- STEP 7: Classification -----------
    if infection < 5:
        label = "Healthy"
        color = (0, 255, 0)
    elif infection < 15:
        label = "Mild Infection"
        color = (0, 255, 255)
    elif infection < 30:
        label = "Moderate Infection"
        color = (0, 165, 255)
    else:
        label = "Severe Infection"
        color = (0, 0, 255)

    # ----------- STEP 8: Contours -----------
    contours, _ = cv2.findContours(disease_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    output = image.copy()
    for cnt in contours:
        if cv2.contourArea(cnt) > 150:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(output, (x, y), (x+w, y+h), color, 2)

    # ----------- STEP 9: Text -----------
    cv2.putText(output, label, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.putText(output, f"Infection: {infection:.2f}%",
                (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    return output, disease_mask, label, infection


# ------------------ Process ------------------
def process_image(image):
    result_img, mask, label, infection = detect_disease(image)

    cv2.imwrite("leaf_result.jpg", image)

    print("Result:", label)
    print("Infection %:", f"{infection:.2f}%")

    cv2.imshow("Leaf Mask", mask)
    cv2.imshow("Result", result_img)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ------------------ Webcam ------------------
def capture_system():
    cap = cv2.VideoCapture(0)
    start_time = time.time()
    delay = 5
    captured = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()
        elapsed = int(time.time() - start_time)
        remaining = delay - elapsed

        if not captured:
            if remaining > 0:
                cv2.putText(display, f"Auto capture in {remaining}s",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0,255,255), 2)
            else:
                captured_frame = frame.copy()
                captured = True

        cv2.imshow("Camera - Press 'c' to capture", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('c'):
            captured_frame = frame.copy()
            captured = True

        if key == 27:
            break

        if captured:
            break

    cap.release()
    cv2.destroyAllWindows()
    process_image(captured_frame)


# ------------------ Gallery ------------------
def select_from_gallery():
    file_path = filedialog.askopenfilename(
        title="Select Leaf Image",
        filetypes=[("Image Files", "*.jpg *.png *.jpeg")]
    )

    if not file_path:
        return

    image = cv2.imread(file_path)
    process_image(image)


# ------------------ GUI ------------------
def create_gui():
    root = Tk()
    root.title("High Accuracy Mulberry Disease Detection")
    root.geometry("400x300")

    Label(root, text="Mulberry Leaf Disease Detection",
          font=("Arial", 14)).pack(pady=20)

    Button(root, text="Capture from Webcam",
           command=capture_system, width=25).pack(pady=10)

    Button(root, text="Select from Gallery",
           command=select_from_gallery, width=25).pack(pady=10)

    Button(root, text="Exit",
           command=root.quit, width=25).pack(pady=10)

    root.mainloop()


# Run
create_gui()