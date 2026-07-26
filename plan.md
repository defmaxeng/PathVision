# Planning File

## December 7th, 2025
Steps for today: 
 - understand how lanes are represented in the overhead lidar
 - better understand the transformation from lidar to 2d, test chatgpt prompt
 - use cv2 to overlay a lane on top of an existing lane
 - find the angle of two lanes and that distance away from the center of the car

### Lanes in lidar json?



## December 6th, 2025
continue learning to navigate through NuScenes
 - iterate through the scenes from data - done
 - iterate through samples from each scene - done
 - get "CAM_FRONT" image for each sample - done
 - get "Lidar" for each sample - donem
 - visualize lidar and image - done


Plan for corner-locating neural network
input
 - 2d image
 - locate nearby lanes in the lidar and understand them (straight, bezier, whatever)
 - write logic to locate angle between any two roads at an intersection
 - find the vertex of the angle and the distance of the car to it

<br />
output
 - returns 2d image with the pixles of the corner/other street highlighted in some color

<br />
label (the hard part)
cv2 fill poly the two lines of the road, closed = True?


Steps for today: 
 - understand how lanes are represented in the overhead lidar
 - use cv2 to overlay a lane on top of an existing lane
 - find the angle of two lanes and that distance away from the center of the car
 - 


## December 5th, 2025
Create NUScenes dataloader, but before that, must figure out how to 
 - iterate through the scenes from data
 - iterate through samples from each scene
 - get "CAM_FRONT" image for each sample
 - get "Lidar" for each sample
 - visualize lidar and find 

## November 5th, 2025
Want to access the comma ai dataset, and then analyze the video frame by frame, overlaying my ai predictions onto each part.


## August 17th, 2025
Attempting to fix the pth file

* the pth file was totally okay, it was just saving as a dictionary of dictionaries which I did not realize. I thought it was just a single dictionary.
* However the visualization is still completely off for some reason.


## August 16th, 2025
Implemented residual neural networks, and fixed the folder creation system.

Actually running the neural network isn't working since the pth file might be improperly constructed.


## August 8th, 2025
Today I am going to attempt residual networks.

## August 6th, 2025
I'm decently sure that all this time my pth tests were actually fine. The real problem was that my neural network was giving the same lane prediction for every image because likely it isn't complex enough. 

Improvements for the future:
 - More complex neural network
 - Clean up downsize.py
 - Clean up pth_test.py, delete pth_tests.py
 - make masterfile.py copy itself to each saved model -> done
 - separate nn model into it's own file -> done
 - Batch normalization
 - Residual neural networks


## August 3rd, 2025
Goals:
 - Achieve functioning pth_test


## August 1st, 2025
Goals:
 - Visualize Neural Network overlayed on the image
 - Begin trying augmented reality
 - Start learning OpenStreetMaps
