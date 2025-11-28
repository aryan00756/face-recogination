import os
import cv2 as cv 
import numpy as np

people = ["tom cruise","tom holland","salman khan"]

DIR = r"D:\face recogination\faces"

haar_cascade = cv.CascadeClassifier("haar_face.xml")

features =[]
lables =[]
def create_train():
    for person in people:
        path = os.path.join(DIR,person)
        lable = people.index(person)

        for img in os.listdir(path):
            img_path = os.path.join(path,img)

            img_array= cv.imread(img_path)

            if img_array is None:
                continue 

            gray = cv.cvtColor(img_array, cv.COLOR_BGR2GRAY)

            face_rect = haar_cascade.detectMultiScale(gray , scaleFactor=1.1 , minNeighbors=4)

            for (x,y ,w,h) in face_rect:
                face_roi = gray[y:y+h , x:x+w]
                features.append(face_roi)
                lables.append(lable)


create_train()

print("Training done --------------->")

features = np.array(features,dtype="object")
lables = np.array(lables)

face_recognizer = cv.face.LBPHFaceRecognizer_create()


# train the recognize on the feature list and the labels list 
face_recognizer.train(features, lables)

face_recognizer.save("face_trained.yml")
np.save("features.npy",features)
np.save("lables.npy",lables)