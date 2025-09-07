# ===================================================================
# Example : reading, displaying and smoothing an image

# Author : Amir Atapour Abarghouei, amir.atapour-abarghouei@durham.ac.uk

# Copyright (c) 2024 Amir Atapour Abarghouei

# License : LGPL - http://www.gnu.org/licenses/lgpl.html
# ===================================================================
import cv2
import numpy as np
# ===================================================================

# define display window name

windowName = "Original Image" # window name - for the original image
windowName2 = "Smoothed Image" # window name 2 - for the smoothed image

# read an image from the specified file - the cv2.IMREAD_COLOR flag enables reading the image in colour

image = cv2.imread('./Images/beetle.png', cv2.IMREAD_COLOR)

# check that the image has been successfully loaded

if not image is None:

    # performing smoothing on the image using a 5x5 smoothing mark (see manual entry for GaussianBlur())

    blur3 = cv2.GaussianBlur(image,(3,3),30)
    blur5 = cv2.GaussianBlur(image,(5,5),30)
    blur7 = cv2.GaussianBlur(image,(7,7),30)
    top = np.concatenate((image, blur3), axis=1)
    bottom = np.concatenate((blur5, blur7), axis=1)
    
    # flip0 = cv2.flip(image, 0)
    # flip1 = cv2.flip(image, 1)
    # flipN1 = cv2.flip(image, -1)
    # top = np.concatenate((image, flip0), axis=1)
    # bottom = np.concatenate((flip1, flipN1), axis=1)
    
    # imageG = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # can1 = cv2.Canny(imageG, 100, 100)
    # can2 = cv2.Canny(imageG, 10, 200)
    # can3 = cv2.Canny(imageG, 50, 50)
    # top = np.concatenate((imageG, can1), axis=1)
    # bottom = np.concatenate((can2, can3), axis=1)
    
    

    # display the original image and this blurred image in named windows
    all = np.concatenate((top, bottom), axis=0)
    reszied = cv2.resize(all, None, fx = 0.5, fy = 0.5)
    cv2.imshow("All", reszied)
    # cv2.imshow(windowName, image)
    # cv2.imshow(windowName2, blur)

    # start the event loop - essential

    # cv2.waitKey() is a keyboard binding function (argument is the time in milliseconds).
    # It waits for specified milliseconds for any keyboard event.
    # If you press any key in that time, the program continues.
    # If 0 is passed, it waits indefinitely for a key stroke.

    key = cv2.waitKey(0) # wait

    # It can also be set to detect specific key strokes by recording which key is pressed

    # e.g. if user presses "x" then exit and close all windows

    if (key == ord('x')):
        cv2.destroyAllWindows()
else:
    print("No image file was loaded.")
# ===================================================================
