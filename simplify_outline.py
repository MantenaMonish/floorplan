import cv2
import os
import numpy as np

input_path = "data/images/imagenew.png"   # your input image
output_path = "data/controls/outline_onlynew.png"

# Read and preprocess
img = cv2.imread(input_path)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blur, 50, 150)

# Find contours (outermost)
contours, hierarchy = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Create a blank white canvas
outline = np.zeros_like(gray)

# Draw only external contours
cv2.drawContours(outline, contours, -1, (255), 2)

cv2.imwrite(output_path, outline)
print(f"✅ Saved simplified outline: {output_path}")
