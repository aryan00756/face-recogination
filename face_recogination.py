import cv2 as cv 
import numpy as np

haar_cascade = cv.CascadeClassifier("haar_face.xml")

people = ["tom cruise","tom holland","salman khan"]

# features = np.load("feature.npy", allow_pickle=True)
# labels = np.load("labels.npy")

face_recognizer = cv.face.LBPHFaceRecognizer_create()
face_recognizer.read("face_trained.yml")

img = cv.imread(r"D:\face recogination\faces\tom cruise\images.jpg")
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)


# detect the face in the image 
faces_rect = haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
# loop through the faces and draw them in the image
for (x,y,w,h) in faces_rect:
    # draw a rectangle around the face
    face_roi= gray[y:y+h,x:x+h]

    label , confidence = face_recognizer.predict(face_roi)
    # print the label and confidence
    print(f'Label = {people[label]} with a confidence of {confidence}')
    
    cv.putText(img, str(people[label]), (x,y-10), cv.FONT_HERSHEY_COMPLEX , 1.0 , (0 ,255 , 0) , thickness=2)
    cv.rectangle(img, (x,y), (x+w,y+h), (0,255,0) , thickness=2)

cv.imshow("detected face ",img)
cv.waitKey(0)