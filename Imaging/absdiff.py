import cv2

img1 = cv2.imread('peppers.png', cv2.IMREAD_COLOR)
img2 = cv2.imread('inverted-back-peppers.jpg', cv2.IMREAD_COLOR)

# check it has loaded

if not img1 is None and not img2 is None:

    print("Processing image.")
    
    diff = cv2.absdiff(img1, img2)
    
    for x in range(len(diff)):
        # print(x)
        for y in range(len(diff)):
            # print(y)
            pixVal = diff[y, x]
            # print(pixVal)
            if pixVal[0] != 0:
                print("non-zero blue pixel at: x = ", x, " y = ", y)
            elif pixVal[1] != 0:
                print("non-zero green pixel at: x = ", x, " y = ", y)
            elif pixVal[2] != 0:
                print("non-zero red pixel at: x = ", x, " y = ", y)
    print("image scanned")
    
    cv2.imshow("difference", diff)
    key = cv2.waitKey(0)
    if (key == ord('x')):
        cv2.destroyAllWindows()
else:
    print("No image file was loaded.")