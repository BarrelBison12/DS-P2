import argparse
import cv2
import numpy as np
import os.path
import sys

# Instantiate the parser
parser = argparse.ArgumentParser()

# Required positional argument
parser.add_argument('xrayPath', type=str)

args = parser.parse_args()

xrayPath = "./" + args.xrayPath + '/'

if not os.path.exists("./Results5"):
    os.makedirs("./Results5")

if (os.path.exists(xrayPath)):
    print("file path exists")
else:
    print("the file path you entered does not exist, try again")
    sys.exit()

for imageName in os.listdir(xrayPath):
    print(imageName)
    # print(xrayPath)
    image = cv2.imread(xrayPath + imageName, cv2.IMREAD_COLOR)
    # cv2.imshow('og', image)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    ###################################################################################################################################
    # PERSPECTIVE WARPING
    ###################################################################################################################################

    # apply canny edge detection
    edges = cv2.Canny(image, 60, 160)

    # apply morphology close
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    morph = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    # get contours and keep largest
    contours = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = contours[0] if len(contours) == 2 else contours[1] 
    big_contour = max(contours, key=cv2.contourArea)

    # # draw contour
    # contour = image.copy()
    # cv2.drawContours(contour, [big_contour], 0, (0,0,255), 1)

    # for vertex in big_contour:
    #     contour = cv2.circle(contour, vertex[0], 2, (255,0,0), 2)
    
    # for i in range(0, len(big_contour) - 2):
    #     # Calculate the angle between three points (p1, p2, p3)
    #     v1b = big_contour[i] - big_contour[i+1]
    #     v2b = big_contour[i+2] - big_contour[i+1]
    #     v1 = v1b[0]
    #     v2 = v2b[0]
    #     dot_product = np.dot(v1, v2)
    #     norm_v1 = np.linalg.norm(v1)
    #     norm_v2 = np.linalg.norm(v2)
    #     angle_rad = np.arccos(dot_product / (norm_v1 * norm_v2))
    #     angle_deg = np.degrees(angle_rad)

    #     if (angle_deg >= 85) and (angle_deg <= 95):
    #         contour = cv2.circle(contour, big_contour[i+1][0], 2, (0,255,0), 2)
    
    
    # cv2.imshow('contour', contour)

    corners = cv2.approxPolyDP(big_contour, 100, True)
    # print('Corners', len(corners))
    # print(corners)
    adjustedCorners = []
    for corner in corners:
        # print(corner[0])
        arr = []
        for num in corner[0]:
            arr.append(num)
        adjustedCorners.append(arr)

    adjustedCorners.sort()
    # print(adjustedCorners)

    pts1 = np.float32(adjustedCorners)
    # print(pts1)
    pts2 = np.float32([[0,0],[0,256],[256,0],[256,256]])

    perspTrans = cv2.getPerspectiveTransform(pts1, pts2)

    warp = cv2.warpPerspective(image, perspTrans, gray.shape)
    warpGray = cv2.warpPerspective(gray, perspTrans, gray.shape)

    # cv2.imshow('warp', warp)

    



    ###################################################################################################################################
    # PRE INPAINT
    ###################################################################################################################################

    gaussImg = cv2.GaussianBlur(warp, (21,21), 1.5)
    gaussImgGray = cv2.GaussianBlur(warpGray, (21,21), 1.5)
    # gaussImgGray = cv2.cvtColor(gaussImg, cv2.COLOR_BGR2GRAY)
    
    ###################################################################################################################################
    # INPAINTING
    ###################################################################################################################################

    circles = cv2.HoughCircles(gaussImgGray, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=2, param1=1000, param2=0.9)
    # print(circles)

    houghCircles = gaussImg.copy()
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for circle in circles[0, :]:
            center = (circle[0], circle[1])  # Center coordinates
            radius = circle[2]  # Radius

            # Draw the circle
            cv2.circle(houghCircles, center=center, radius=radius + 3, color=(0, 0, 255), thickness=1, lineType=cv2.LINE_AA)

        # Display the image with circles
        # cv2.imshow('Hough Circles', houghCircles)

        mask = np.zeros(image.shape[:2], dtype="uint8")
        cv2.circle(mask, center=center, radius=radius + 3, color=(255, 255, 255), thickness=-1)
        # cv2.imshow('mask', mask)

        filled = cv2.inpaint(gaussImg, mask, 3, cv2.INPAINT_NS)
        # cv2.imshow('filled', filled)
    else:
        print("No circles detected.")   

    ###################################################################################################################################
    # NOISE FILTERING
    ###################################################################################################################################

    bfImg = cv2.bilateralFilter(filled, d=15, sigmaColor=200, sigmaSpace=100)

    Hstrength = 3
    template = 7
    N = 21
    nlmImg = cv2.fastNlMeansDenoisingColored(bfImg, h = Hstrength, hColor = 10, templateWindowSize = template, searchWindowSize = N)

    # # Apply Sobel filter to compute gradient in x and y directions
    # sobel_x = cv2.Sobel(nlmImg, cv2.CV_64F, 1, 0)
    # sobel_y = cv2.Sobel(nlmImg, cv2.CV_64F, 0, 1)

    # # Compute the gradient magnitude
    # gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    # cv2.imshow('grad_mag', gradient_magnitude)

    laplacian = cv2.Laplacian(nlmImg, cv2.CV_64F)
    # laplacianG = cv2.Laplacian(gaussImgGray, cv2.CV_64F)
    # Convert the result to uint8
    laplacian = np.uint8(np.absolute(laplacian))
    # laplacianG = np.uint8(np.absolute(laplacianG))

    sharp = nlmImg - laplacian # - gradient_magnitude

    # # Clip pixel values to [0, 255]
    # sharp = np.clip(sharp, 0, 255)

    # # Convert to uint8
    # sharp = np.uint8(sharp)

    # sharpGray = gaussImgGray - laplacianG
    # sharpG = cv2.cvtColor(sharp, cv2.COLOR_BGR2GRAY)

    alpha = 0.01
    c = 24

    expCorr = sharp.copy()
    for k in range(0, expCorr.shape[2]):
        for i in range(0, expCorr.shape[1]):  # image width
            for j in range(0, expCorr.shape[0]):  # image height
                expCorr[j, i, k] = int(c * (np.power(1 + alpha, expCorr[j, i, k]) - 1))

    cv2.imshow('expCorr', expCorr)

    logCorr = expCorr.copy()
    logCorr = logCorr / 2
    c = 255 / np.log(1 + np.max(logCorr))
    log_image = c * (np.log(logCorr + 1))
    log_image = np.array(log_image, dtype = np.uint8)
    
    cv2.imshow('logCorr', log_image)

    gamma = 3
    gammaCorr = ((np.power(log_image/255, gamma))*255).astype('uint8')
    cv2.imshow('gamma', gammaCorr)
    

    gaussSharp = cv2.GaussianBlur(gammaCorr, (3,3), 1.25)
    weightSharp = cv2.addWeighted(gammaCorr, 1.5, gaussSharp, -0.5, 0)
    wsGray = cv2.cvtColor(weightSharp, cv2.COLOR_BGR2GRAY)
    cv2.imshow('weight', weightSharp)

    edgeEnd =  cv2.Canny(weightSharp, 60, 160)
    
    edgeEnd = cv2.cvtColor(edgeEnd, cv2.COLOR_GRAY2BGR)
    cv2.imshow('ee', edgeEnd)

    final = weightSharp + edgeEnd
    cv2.imshow('final', final)

    
    

    top = np.concatenate((warp, gaussImg), axis=1)
    bottom = np.concatenate((bfImg, nlmImg), axis=1)
    all = np.concatenate((top, bottom), axis=0)
    cv2.imshow("All", all)
    # cv2.imshow('sharp', sharp)
    # cv2.imshow('sharpG', sharpGray)
    # gScale = np.concatenate((gaussImgGray, laplacianG), axis=1)
    # cv2.imshow('gScale', gScale)

    # key = cv2.waitKey(0)

    ###################################################################################################################################
    # SAVE IMAGE
    ###################################################################################################################################

    cv2.imwrite('./Results5/' + imageName, final)