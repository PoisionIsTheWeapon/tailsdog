import cv2
import numpy as np

def apply_filter(image, ftype):
    img = image.copy()
    if ftype == "red":
        img[:, :, 1] = img[:, :, 0] = 0
    elif ftype == "green":
        img[:, :, 0] = img[:, :, 2] = 0
    elif ftype == "blue":
        img[:, :, 1] = img[:, :, 2] = 0
    elif ftype == "sobel":
        g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        sx = cv2.Sobel(g, cv2.CV_64F, 1, 0, 3)
        sy = cv2.Sobel(g, cv2.CV_64F, 0, 1, 3)
        s = cv2.bitwise_or(sx.astype('uint8'), sy.astype('uint8'))
        img = cv2.cvtColor(s, cv2.COLOR_GRAY2BGR)
    elif ftype == "canny":
        g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        c = cv2.Canny(g, 100, 200)
        img = cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)
    elif ftype == "cartoon":
        g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        g = cv2.medianBlur(g, 5)
        e = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9)
        c = cv2.bilateralFilter(image, 9, 300, 300)
        img = cv2.bitwise_and(c, c, mask=e)
    return img

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    exit()

ftype = "none"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array([0, 20, 70], np.uint8)
    upper = np.array([20, 255, 255], np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) > 500:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
            cx = x + w//2
            cy = y + h//2
            cv2.circle(frame, (cx, cy), 5, (0,0,255), -1)

    if ftype != "none":
        frame = apply_filter(frame, ftype)

    cv2.imshow("Output", frame)

    k = cv2.waitKey(1) & 0xFF
    if k == ord('r'):
        ftype = "red"
    elif k == ord('g'):
        ftype = "green"
    elif k == ord('b'):
        ftype = "blue"
    elif k == ord('s'):
        ftype = "sobel"
    elif k == ord('c'):
        ftype = "canny"
    elif k == ord('t'):
        ftype = "cartoon"
    elif k == ord('o'):
        ftype = "none"
    elif k == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
