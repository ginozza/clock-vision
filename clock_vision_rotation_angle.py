import cv2
import numpy as np 
import math

def detect_time(image, rotation_angle=0):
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
    distance_from_center = math.sqrt((x1 - x0)**2 + (y1 - y0)**2)
    if distance_from_center < r * 0.3:
      # Vector Representation
      dx, dy = x2 - x0, y0 - y2
      # Angle Calculation
      angle = math.degrees(math.atan2(dy, dx))
      # Rotation angle compensation
      adjusted_angle = (angle - rotation_angle + 360) % 360
      # Euclidean Distance
      length = math.sqrt(dx**2 + dy**2)
      manecillas.append((length, adjusted_angle))

  # Line Sorting by Length - Hand identification by size
  manecillas = sorted(manecillas, key=lambda x: x[0], reverse=True)

  if len(manecillas) < 2:
      raise Exception("No se detectaron suficientes manecillas")

  # Hand assignment - Longest is minute hand, second longest is hour hand
  min_ang, hora_ang = manecillas[0][1], manecillas[1][1]

  # Coordinate System Transformation - Convert to clockwise from 12 o'clock
  min_ang_clockwise = (450 - min_ang) % 360
  hora_ang_clockwise = (450 - hora_ang) % 360

  # Angle-to-Time Conversion for minutes
  minutos = int(min_ang_clockwise / 6)

  # Hour Hand Analysis - Multiple calculation approaches for robustness
  estimated_hour = hora_ang_clockwise / 30.0

  if estimated_hour >= 12:
      hora = int(estimated_hour - 12)
  else:
      hora = int(estimated_hour)

  # 12 o'clock Position Handling
  if hora_ang_clockwise >= 0 and hora_ang_clockwise < 30 and minutos > 30:
      hora = 12
  elif hora_ang_clockwise >= 0 and hora_ang_clockwise < 30 and minutos <= 30:
      hora = 12
  elif hora_ang_clockwise >= 330 and hora_ang_clockwise < 360 and minutos > 30:
      hora = 12
  elif hora_ang_clockwise >= 330 and hora_ang_clockwise < 360 and minutos <= 30:
      hora = 11

  # Simplified Hour Calculation - 30-degree sector mapping
  hora = int(hora_ang_clockwise / 30)
  if hora == 0 and hora_ang_clockwise > 15:
      hora = 12
  elif hora == 0 and hora_ang_clockwise <= 15:
      hora = 12
  elif hora > 12:
      hora -= 12

  # Edge Case Handling for hour transitions
  hora = int(hora_ang_clockwise / 30)
  if hora == 0 and hora_ang_clockwise > 330:
      hora = 12
  elif hora == 0 and hora_ang_clockwise <= 30:
      hora = 12
  elif hora > 12:
      hora -= 12
  elif hora == 0:
      if hora_ang_clockwise > 180:
          hora = int((hora_ang_clockwise - 180) / 30) + 6
      else:
          hora = int(hora_ang_clockwise / 30)

  # Final Hour Calculation - Coordinate system normalization
  hour_angle_from_12 = (450 - hora_ang) % 360
  minute_angle_from_12 = (450 - min_ang) % 360

  minutos = int(minute_angle_from_12 / 6)

  # Hour Index Calculation with 12 o'clock adjustment
  hour_index = int(hour_angle_from_12 / 30)

  if hour_index == 0 and hour_angle_from_12 > 330:
      hora = 12
  elif hour_index == 0 and hour_angle_from_12 <= 30:
      hora = 12
  else:
      hora = hour_index

  # 30-degree Sector Analysis
  hora = int(hour_angle_from_12 / 30)

  if hora == 0 and hour_angle_from_12 > 15:
      hora = 12
  elif hora == 0 and hour_angle_from_12 <= 15:
      hora = 12
  elif hora > 12:
      hora -= 12

  # Wrap-around Handling for 12-hour format
  raw_hour = int(hour_angle_from_12 / 30)
  if raw_hour == 0 and hour_angle_from_12 > 330:
      hora = 12
  elif raw_hour == 0 and hour_angle_from_12 <= 30:
      hora = 12
  else:
      hora = raw_hour

  # Hour Estimation with fractional positioning
  estimated_hour = hour_angle_from_12 / 30.0

  if estimated_hour >= 12:
      hora = int(estimated_hour - 12)
  else:
      hora = int(estimated_hour)

  # Final 12 o'clock Position Correction
  if hora == 0 and estimated_hour > 0.5:
       hora = 1
  elif hora == 0 and estimated_hour <= 0.5:
       hora = 12

  # Hour Assignment 
  raw_hour = int(hour_angle_from_12 / 30)

  if raw_hour == 0:
      hora = 12
  else:
      hora = raw_hour

  return hora, minutos

# Function call
hora, minutos = detect_time('image.jpg', rotation_angle)
print(f"La hora detectada es: {hora}:{minutos:02d}")
