import cv2 as cv
capture=cv.VideoCapture(0) #-- 0 is usually the default camera

#-> now loading the pre-trained classifiers for face detection and eye detection
face_casecade=cv.CascadeClassifier(cv.data.haarcascades+"haarcascade_frontalface_default.xml")
eye_casecade=cv.CascadeClassifier(cv.data.haarcascades + "haarcascade_eye.xml")


#-> starting the infinite loop for the video capture
while True:
    issucess,frame=capture.read() #-> reading the camera frame by frame

    if not issucess:
        print("Cannot read the camera")
        break
    

    gray_frame=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)

     #-> it detect faces and stores them as list of rectangles
     #-> scaleFactor: Parameter specifying how much the image size is reduced at each image scale.
     #-> minNeighbors: Parameter specifying how many neighbors each candidate rectangle should have to retain it.
    faces=face_casecade.detectMultiScale(gray_frame,scaleFactor=1.1,minNeighbors=3)

    for (x,y,w,h) in faces:
        cv.rectangle(frame,(x,y), (x+w,y+h),(0,0,255),thickness=2)

        face_roi=frame[y:y+h,x:x+w] #-> region of interest for the face
        face_roi_gray=gray_frame[y:y+h,x:x+w]

        eyes=eye_casecade.detectMultiScale(face_roi_gray,scaleFactor=1.1,minNeighbors=3 )

        for(ex,ey,ew,eh) in eyes:
            cv.rectangle(face_roi,(ex,ey),(ex+ew,ey+eh),(255,0,0),thickness=2)


    cv.imshow("Live Video",frame)

    #-> now detecting eyes within the face region


    if cv.waitKey(1) & 0xFF==ord('d'):
        break

capture.release()
cv.destroyAllWindows()

