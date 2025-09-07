Image Processing Coursework

Author: Adam Johnstone
CiS code: GLJD44

Description of Code:

The code contained within the main.py file is structured as follows;
- Argument Parser
- Image Processing Loop
    - Perspective Warping
    - Pre Inpainting
    - Inpainting
    - Denoising
    - Save Image

The Argument Parser is used to parse the location for the image directory when the code is run from the command line. 
A command of the form 'python3 main.py location_of_image_directory' should be used to run the program and provide the Argument Parser with the location of the images to be used.

The Image Processing Loop consists of five sections:

Perspective warping:
This section uses edge and contour detection to find the edges of the of the image and from there uses this to warp the perspective of the image to display it flat and face on.

Pre Inpainting:
This section is used to help reduce the amount of noise contained within the image so that the circle detection within the inpainting process doesn't pick up 'false circles'.

Inpainting:
This section first uses 'HoughCircles' to detect the missing part of the image and once it has been detected then uses the Navier-Stokes inpainting method to fill in the missing section.

Denoising:
This section contains the bulk of the image processing applying functions such as; bilateral filtering, non-local means, CLAHE, Laplacian filtering, gamma correction and image sharpening techniques. These functions help to reduce the noise contained within the image or help to make the image look clearer and reduce blurring.

Save Image:
Once the Image processing has finished the final image is then saved into the Results folder.

References:
Below are links to websites used to help me in the creation of this project

https://stackoverflow.com/questions/20063/whats-the-best-way-to-parse-command-line-arguments
https://stackoverflow.com/questions/73154013/how-to-find-the-vertices-of-a-polygon-from-an-image-using-opencv
https://docs.opencv.org/3.4/da/d54/group__imgproc__transform.html#ga8c1ae0e3589a9d77fffc962c49b22043
https://docs.opencv.org/3.4/da/d6e/tutorial_py_geometric_transformations.html
https://docs.opencv.org/3.4/da/d54/group__imgproc__transform.html#gaf73673a7e8e18ec6963e3774e6a94b87
https://docs.opencv.org/3.4/d3/dc0/group__imgproc__shape.html#ga0012a5fdaea70b8a9970165d98722b4c
https://stackoverflow.com/questions/22656698/perspective-correction-in-opencv-using-python
https://stackoverflow.com/questions/22519545/automatic-perspective-correction-opencv/22550609#22550609
https://docs.opencv.org/4.x/d6/d6e/group__imgproc__draw.html#gaf10604b069374903dbd0f0488cb43670
https://stackoverflow.com/questions/60637120/detect-circles-in-opencv
https://docs.opencv.org/3.4.18/df/d3d/tutorial_py_inpainting.html
https://docs.opencv.org/4.x/dd/d1a/group__imgproc__feature.html#ga47849c3be0d0406ad3ca45db65a25d2d
https://stackoverflow.com/questions/4993082/how-can-i-sharpen-an-image-in-opencv
https://github.com/atapour/ip-python-opencv/blob/main/equalise_clahe.py