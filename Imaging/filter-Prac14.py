import cv2
import numpy as np

# ===================================================================

def g(x, sigma = 10):

    out = (1/(sigma * np.sqrt(2 * np.pi))) * (np.exp(-(x**2)/(2 * sigma**2)))
    # print(out)
    return out

# read an image from the specified file (in colour)

img = cv2.imread('./Images/beetle.png', cv2.IMREAD_COLOR)

# check it has loaded

if not img is None:

    print("Processing and saving image.")

    mask3 = [[g(np.sqrt(2)), g(1), g(np.sqrt(2))],
            [g(1), g(0), g(1)],
            [g(np.sqrt(2)), g(1), g(np.sqrt(2))]]
    
    mask5 = [   [g(2 * np.sqrt(2)), g(np.sqrt(5)),  g(2),   g(np.sqrt(5)),  g(2 * np.sqrt(2))],
                [g(np.sqrt(5)),     g(np.sqrt(2)),  g(1),   g(np.sqrt(2)),  g(np.sqrt(5))],
                [g(2),              g(1),           g(0),   g(1),           g(2)],
                [g(np.sqrt(5)),     g(np.sqrt(2)),  g(1),   g(np.sqrt(2)),  g(np.sqrt(5))],
                [g(2 * np.sqrt(2)), g(np.sqrt(5)),  g(2),   g(np.sqrt(5)),  g(2 * np.sqrt(2))]]
    
    totalSum = 0
    for i in range(0,len(mask5)):
        totalSum += sum(mask5[i]) 
    mask5 = mask5/totalSum
    filtered_img5 = cv2.filter2D(img,-1,mask5)
    
    totalSum = 0
    for i in range(0,len(mask3)):
        totalSum += sum(mask3[i])
    mask3 = mask3/totalSum
    filtered_img3 = cv2.filter2D(img,-1,mask3)
    
    top = np.concatenate((img, filtered_img3), axis=1)
    bottom = np.concatenate((filtered_img5, cv2.GaussianBlur(img, (5,5), 30)), axis=1)
    all = np.concatenate((top, bottom), axis = 0)
    reszied = cv2.resize(all, None, fx = 0.4, fy = 0.4)
    cv2.imshow('normal - filtered', reszied)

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



