# WORKSHOP 5 – LICENSE PLATE DETECTION USING OPENCV AND HAAR CASCADE CLASSIFIER

### **Developed by:** Sridharan B 
### **Register Number:** 212225230272

## AIM
To detect vehicle number plates in an image using OpenCV and the Haar Cascade Classifier, and mark the detected plates with a green rectangular outline.

## REQUIREMENTS
- Python
- Jupyter Notebook / Anaconda
- OpenCV
- Matplotlib
- Input image (`car.png`)

## EXPLANATION
License plate detection is a computer vision technique used to identify the number plates of vehicles in an image.

In this experiment, the input car image is converted into a grayscale image. The Haar Cascade Classifier is used to detect the number plate. Once detected, a green rectangular outline is drawn around the number plate.

Finally, the original image and the detected output image are displayed side by side using Matplotlib.

## PROCEDURE
1. Import the required libraries.
2. Load the input image (`car.png`).
3. Load the Haar Cascade XML file provided by OpenCV.
4. Convert the input image into grayscale.
5. Detect the number plate using `detectMultiScale()`.
6. Draw a green rectangular outline around the detected number plate.
7. Convert the images from BGR to RGB.
8. Display the original image and output image side by side.
9. Display the total number of detected plates.

## PROGRAM

```python
import cv2
import matplotlib.pyplot as plt

# Load original image
img = cv2.imread("car.png")

if img is None:
    raise FileNotFoundError("car.png not found. Check the image path.")

# Load Haar Cascade XML file
plate_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_russian_plate_number.xml'
)

if plate_cascade.empty():
    raise Exception("Haar Cascade XML file could not be loaded.")

# Detect number plate
def detect_plate(img):
    img_copy = img.copy()

    gray = cv2.cvtColor(img_copy, cv2.COLOR_BGR2GRAY)

    plates = plate_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4
    )

    for (x, y, w, h) in plates:
        # Draw green rectangle around number plate
        cv2.rectangle(
            img_copy,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            3
        )

    print("Number of plates detected:", len(plates))

    return img_copy

# Get output image
result = detect_plate(img)

# Convert BGR to RGB
original_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

# Display original and output images
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.imshow(original_rgb)
plt.title("Original Image")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(result_rgb)
plt.title("Detected Number Plate")
plt.axis('off')

plt.tight_layout()
plt.show()
```

## OUTPUT

<img width="976" height="386" alt="image" src="https://github.com/user-attachments/assets/7e3fbd64-e3fc-4ff4-a5fa-50c7b3eb508c" />


## RESULT
Thus, license plate detection was successfully performed using OpenCV and the Haar Cascade Classifier. The detected number plate was marked with a green rectangular outline, and the original and output images were displayed.
