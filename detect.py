from PIL import Image, ImageOps
import tensorflow as tf

import cv2
import numpy as np
import sys


frame = None

#function to predict the input image and return the resulted obtained from the model evaluation
def import_and_predict(image_data, model):
    
        size = (128,128)    #set the size of image
        image = ImageOps.fit(image_data, size, Image.ANTIALIAS) #prepare image with anti_aliasing
        image = image.convert('RGB') #convert image to RGB, Red Green Blue format 
        image = np.asarray(image)    #convert image into array for processing
        image = (image.astype(np.float32) / 255.0) #create image array matrix

        img_reshape = image[np.newaxis,...]        #np.newaxis will create new dimension

        prediction = model.predict(img_reshape)    #give predicted output based on the input image
        
        return prediction                          #return predicted output

# load the trained model
model = tf.keras.models.load_model("C:/Users/jianf/Desktop/Model_2s/Model35_best_model_Cauliflower_Onion.h5")

# to get a video capture object from camera
# 0 to use front camera, 1 to user back camera
# ip address to use phone camera (laggy due to poor network and phone connection)
cap = cv2.VideoCapture(1) 

# function to check camera status, on or off
if (cap.isOpened()):
    print("Camera open sucessfully ")
else:
    cap.open()

while (True):
    # read a video frame by frame
    # read() returns tuple in which 1st item is boolean value
    # either True or False and 2nd item is frame of the video.
    # read() returns False when video is ended so
    # no frame is readed and error will be generated.
    ret, original_frame = cap.read()

    frame = cv2.resize(original_frame, (224, 224))  # resize the frame to size of 224 x 224
    cv2.imwrite(filename='img.jpg', img=original_frame) # save the image taken from camera to local working directory
    image = Image.open('img.jpg')   # open the saved image and pass to variable image

    prediction = import_and_predict(image, model)   # pass the image saved and model loaded into function
                                                    # to predict the accuracy of three classes
                                                    # return the accuracy of 3 classes in array
    
    """
    #used to print out the accuracy of object during testing
    cauliflower = prediction[0][0]*100
    cauliflower = "{:.2f}%".format(cauliflower)
    
    onion = prediction[0][1]*100
    onion = "{:.2f}%".format(onion)
    
    unknown = prediction[0][2]*100
    unknown = "{:.2f}%".format(unknown)
    """

    # prediction from the last line return accuracy in array, eg. [[0.768,0.682,0.999]]
    # np.argmax is used to find the largest arugment in the array and return the index location
    # index 0 represent cauliflower, 1 represent onion and 2 represent unknown
    if np.argmax(prediction) == 0:
        text="Cauliflower: "
    elif np.argmax(prediction) == 1:
        text="Onion: "
    elif np.argmax(prediction) == 2:
        text="Unknown: "

    # draw the text string on the frame 
    cv2.putText(original_frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2) 
    # Display the frame 
    cv2.imshow("Cauliflower_Onion_Unknown", original_frame)

    # press q to exit the live detection and close the camera
    if (cv2.waitKey(1) & 0xFF == ord('q')):
        break;

cap.release()
frame = None
cv2.destroyAllWindows()
sys.exit()
