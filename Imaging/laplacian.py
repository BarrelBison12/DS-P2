import cv2
import numpy as np

# ===================================================================
recompute_filter = True
def reset_butterworth_filter(_):
    global recompute_filter
    recompute_filter = True
    return
# read an image from the specified file (in colour)

img = cv2.imread('./Images/beetle.png', cv2.IMREAD_COLOR)

window_name = "laplacian"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

# check it has loaded

if not img is None:

    print("Processing image.")

    cv2.createTrackbar("K", window_name, 0, 100, reset_butterworth_filter)    
    k = cv2.getTrackbarPos("K", window_name)
    
    
    lapImg = cv2.Laplacian(img, -1)
    basicSharp = img - lapImg
    if (recompute_filter):
        betterSharp = img - ((k) * lapImg)
    
    top = np.concatenate((img, lapImg), axis=1)
    bottom = np.concatenate((basicSharp, betterSharp), axis=1)
    all = np.concatenate((top, bottom), axis=0)
    reszied = cv2.resize(all, None, fx = 0.4, fy = 0.4)
    cv2.imshow(window_name, reszied)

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



