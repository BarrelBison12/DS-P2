import argparse
import cv2
import numpy as np
import os.path
import sys

###############################################################################
# ARGUMENT PARSER
###############################################################################

# Instantiate the parser
parser = argparse.ArgumentParser()

# Required positional argument
parser.add_argument('xrayPath', type=str)

args = parser.parse_args()

# path to xray images
xrayPath = "./" + args.xrayPath + '/'

# make results directory if it doesn't already exist
if not os.path.exists("./Results"):
    os.makedirs("./Results")

# check if the file path exists
if (os.path.exists(xrayPath)):
    print("file path exists")
else:
    print("the file path you entered does not exist, try again")
    sys.exit()

###############################################################################
# IMAGE PROCESSING LOOP
###############################################################################

for imageName in os.listdir(xrayPath):
    print(imageName)
    # read in the image
    image = cv2.imread(xrayPath + imageName, cv2.IMREAD_COLOR)
    # convert image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    ###########################################################################
    # PERSPECTIVE WARPING
    ###########################################################################

    # apply canny edge detection
    edges = cv2.Canny(image, 60, 160)

    # apply morphology close
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    morph = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    # get contours and keep largest
    contours = cv2.findContours(morph, cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)
    contours = contours[0] if len(contours) == 2 else contours[1]
    bigContour = max(contours, key=cv2.contourArea)

    # find the 4 corners of the image
    corners = cv2.approxPolyDP(bigContour, 100, True)
    adjustedCorners = []
    for corner in corners:
        arr = []
        for num in corner[0]:
            arr.append(num)
        adjustedCorners.append(arr)

    adjustedCorners.sort()
    # coords for current corners
    pts1 = np.float32(adjustedCorners)
    # coords for where the corners need to go
    pts2 = np.float32([[0, 0], [0, 256], [256, 0], [256, 256]])

    # create the transform
    perspTrans = cv2.getPerspectiveTransform(pts1, pts2)

    # warp the image to the new corner positions
    warp = cv2.warpPerspective(image, perspTrans, gray.shape)
    warpGray = cv2.warpPerspective(gray, perspTrans, gray.shape)

    ###########################################################################
    # PRE INPAINTING
    ###########################################################################

    # use Gaussian filter to remove some noise
    gaussImg = cv2.GaussianBlur(warp, (21, 21), 1.5)
    gaussImgGray = cv2.GaussianBlur(warpGray, (21, 21), 1.5)

    ###########################################################################
    # INPAINTING
    ###########################################################################

    # detect the missing circle
    circles = cv2.HoughCircles(gaussImgGray, cv2.HOUGH_GRADIENT_ALT, dp=1.5,
                               minDist=2, param1=1000, param2=0.9)

    if circles is not None:
        circles = np.uint16(np.around(circles))
        for circle in circles[0, :]:
            center = (circle[0], circle[1])  # Center coordinates
            radius = circle[2]  # Radius

            # Draw the circle - used for debugging
            # houghCircles = gaussImg.copy()
            # cv2.circle(houghCircles, center=center, radius=radius + 3,
            #           color=(0, 0, 255), thickness=1, lineType=cv2.LINE_AA)

        # create a mask of the detected circle
        mask = np.zeros(image.shape[:2], dtype="uint8")
        cv2.circle(mask, center=center, radius=radius + 3,
                   color=(255, 255, 255), thickness=-1)

        # fill in the detected area
        filled = cv2.inpaint(gaussImg, mask, 3, cv2.INPAINT_NS)
    else:
        print("No circles detected.")

    ###########################################################################
    # DENOISING
    ###########################################################################

    # use the bilateral filter to remove salt and pepper noise
    bfImg = cv2.bilateralFilter(filled, d=15, sigmaColor=200, sigmaSpace=100)

    # use non-local means filter to remove gaussian noise
    Hstrength = 3
    template = 7
    N = 21
    nlmImg = cv2.fastNlMeansDenoisingColored(bfImg, h=Hstrength, hColor=10,
                                             templateWindowSize=template,
                                             searchWindowSize=N)

    # use CLAHE to increase the dynamic range of each colour channel
    clipLimit = 2
    tileSize = 14

    clahe = cv2.createCLAHE(clipLimit=clipLimit,
                            tileGridSize=(tileSize, tileSize))

    b, g, r = cv2.split(nlmImg)

    # don't apply it to the red channel as it creates more noise
    b = clahe.apply(b)
    g = clahe.apply(g)
    # r = clahe.apply(r)

    output = cv2.merge([b, g, r])

    # use laplacian filter to help sharpen the image
    laplacian = cv2.Laplacian(output, cv2.CV_64F)
    # Convert the result to uint8
    laplacian = np.uint8(np.absolute(laplacian))

    sharp = output - laplacian

    # apply gamma correction to reduce the brightness of the image
    gamma = 1.64
    gammaCorr = ((np.power(output/255, gamma))*255).astype('uint8')

    # apply weighted gaussian sharpening to help make the image clearer
    gaussSharp = cv2.GaussianBlur(gammaCorr, (21, 21), 0.5)
    weightSharp = cv2.addWeighted(gammaCorr, 1.5, gaussSharp, -0.5, 0)

    # turn on to see each image individually
    # key = cv2.waitKey(0)

    #######################################################################
    # SAVE IMAGE
    #######################################################################

    cv2.imwrite('./Results/' + imageName, weightSharp)
