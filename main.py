import cv2 
import numpy as np
from matplotlib import pyplot as plt

#detect face

face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

img = cv2.imread('football team.jpg',1)    
image_copy = img.copy()
gray = cv2.cvtColor(img , cv2.COLOR_BGR2GRAY)
faces = face_cascade.detectMultiScale(gray ,1.2,5)

for x,y,w,h in faces:
    img = cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)
    
cv2.imshow('detected image',img)
cv2.waitKey(0)
cv2.destroyAllWindows()
print (len(faces))


# detect eyes

eye_cascade = cv2.CascadeClassifier('haarcascade_eye_tree_eyeglasses.xml')


def masked (img,face_vertices):
    mask = np.zeros(img.shape[:2],dtype = np.uint8)
    cv2.fillPoly(mask,face_vertices,255)
    masked_image = cv2.bitwise_and(img, img, mask=mask)
    return masked_image


def eye_detection (img , face_mask):
    gray_mask = cv2.cvtColor(face_mask, cv2.COLOR_BGR2GRAY)

    eyes = eye_cascade.detectMultiScale(gray_mask, 1.1, 4)

    for (x, y, w, h) in eyes:

        cv2.rectangle(img,
                      (x, y),
                      (x + w, y + h),
                      (0, 255, 0), 2)

    img = cv2.addWeighted(img, 0.8, face_mask, 0.4, 0)
    return img

for x,y,w,h in faces:
    
    face_vertices = [ (x,y),
                      (x+w,y),
                     (x+w,y+h),
                      (x,y+h) ]

    face_masked_image = masked(image_copy,np.array([face_vertices],np.int32))

    eye_detected_image = eye_detection(image_copy,face_masked_image)

cv2.imshow('detected image with eyes',eye_detected_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
