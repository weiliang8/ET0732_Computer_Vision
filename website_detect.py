import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from keras.models import load_model


def import_and_predict(image_data, model):
    
        size = (128,128)                                         # set image size
        img = ImageOps.fit(image_data, size, Image.ANTIALIAS)    # prepare image with anti_aliasing
        img = img.convert('RGB')                                 # convert image to RGB, Red Green Blue format                          
        img = np.asarray(img)                                    # convert image into array
        img = (img.astype(np.float32) / 255.0)                   # rescaling of image from 0-255 to 0-1

        img_reshape = img[np.newaxis,...]                        # np.newaxis will create new dimension for image

        prediction = model.predict(img_reshape)                  # give predicted output based on the input image
        
        return prediction                                        # return predicted output
    
model = load_model("C:/Users/Weiliang/MLAI_Workspace/Project/Final/Model35_best_model_Cauliflower_Onion.h5")

st.write("""
         # Cauliflower, Onion and Unknown Prediction
         """
         )

st.write("Image classification web app to predict cauliflower, onion and unknown images")

file = st.file_uploader("Please upload an image file", type=['jpg','jpeg', 'png'],accept_multiple_files=True)
#
if file is None:
    st.text("Please upload an image file")
else:
    for img in file:
        image = Image.open(img)
        st.image(image, use_column_width=True)
        prediction = import_and_predict(image, model) #predict the image with trained model
        
        # prediction from the last line return accuracy in array, eg. [[0.768,0.682,0.999]]
        # np.argmax is used to find the largest arugment in the array and return the index location
        # index 0 represent cauliflower, 1 represent onion and 2 represent unknown
        print(np.argmax(prediction))
        if np.argmax(prediction) == 0:
            st.write("It is a Cauliflower!")
        elif np.argmax(prediction) == 1:
            st.write("It is an Onion!")
        else:
            st.write("Unknown!")
    
        st.text("Probability (0: Cauliflower, 1: Onion, 2: Unknown)")
        st.write(prediction)
