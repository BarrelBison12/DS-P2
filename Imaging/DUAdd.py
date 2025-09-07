import cv2

img = cv2.imread('peppers.png', cv2.IMREAD_COLOR)
mask = cv2.imread('DULogoMask.png', cv2.IMREAD_GRAYSCALE)  # Convert the mask to grayscale
logo = cv2.imread('DULogo.png')

# check if they have loaded successfully
if not img is None and not mask is None and not logo is None:

    print("Processing image.")
    rows,cols,channels = logo.shape
    area = img[0:rows, 0:cols]

    mask_inv = cv2.bitwise_not(mask)

    img1_bg = cv2.bitwise_and(area, area, mask=mask)
    img2_fg = cv2.bitwise_and(logo, logo, mask=mask_inv)
    dst = cv2.add(img1_bg, img2_fg)
    img[0:rows, 0:cols] = dst

    cv2.imshow("overlay", img)
    key = cv2.waitKey(0)
    if key == ord('x'):
        cv2.destroyAllWindows()
else:
    print("No image file was loaded.")
