import cv2
import numpy as np
import math

def detect_time(image):
  # Image Preprocessing
  img = cv2.imread(image)
  gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
  gray = cv2.GaussianBlur(gray, (5, 5), 0)

  # Hough Circle Transform - Circle detection
  circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, 100,
                             param1=50, param2=30, minRadius=100, maxRadius=300)

  if circles is None:
    raise Exception("No se encontraron circulos")

  circles = np.uint16(np.round(circles))
  x0, y0, r = circles[0][0]

  # Canny Edge Detection
  edges = cv2.Canny(gray, 50, 150)

  # Binary Thresholding and Morphological Operations (Closing)
  _, thresh = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)
  kernel = np.ones((5,5),np.uint8)
  dilation = cv2.dilate(thresh,kernel,iterations = 1)
  erosion = cv2.erode(dilation,kernel,iterations = 1)

  from google.colab.patches import cv2_imshow
  cv2_imshow(erosion)

  # Probabilistic Hough Line Transform - Line detection
  lines = cv2.HoughLinesP(erosion, 1, np.pi / 180, 50, minLineLength=50, maxLineGap=10)

  if lines is None:
    raise Exception("No se encontraron lineas")

  manecillas = []
  for line in lines:
    x1, y1, x2, y2 = line[0]
    # Geometric Filtering
    if abs(x1 - x0) < r * 0.2 and abs(y1 - y0) < r * 0.2:
      # Vector Representation
      dx, dy = x2 - x0, y0 - y2
      # Angle Calculation
      angle = math.degrees(math.atan2(dy, dx))
      # Euclidean Distance
      length = math.sqrt(dx**2 + dy**2)
      manecillas.append((length, angle))

  # Line Sorting by Length - Hand identification by size
  manecillas = sorted(manecillas, key=lambda x: x[0])
  hora_ang, min_ang = manecillas[0][1], manecillas[1][1]

  # Angle Normalization
  def normalize(angle):
    angle = (angle + 360) % 360
    return (90 - angle) % 360

  hora_ang, min_ang = normalize(hora_ang), normalize(min_ang)

  # Angle-to-Time Conversion
  minutos = int(min_ang / 6)
  hora = int(hora_ang / 30) % 12
  if hora == 0:
    hora = 12

  # Fractional Hour Adjustment
  hora += minutos / 60

  return int(hora), minutos

hora, minutos = detect_time('image.jpg')
print(f"La hora detectada es: {hora}:{minutos:02d}")
