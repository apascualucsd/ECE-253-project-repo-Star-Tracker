import cv2
import numpy as np
import random, math



_file = "data_1.jpg"
def generate_blur_kernel(kernel_size, number_of_cells, min_value):
    kernel = np.zeros((kernel_size, kernel_size))
    x, y = int((kernel_size - 1)/2),int((kernel_size - 1)/2)
    
    for i in range(number_of_cells):
        kernel[x,y] = max(random.random(),min_value)
        
        x += random.randint(-1,1)
        if(x < 0): x = 0
        if(x > kernel_size - 1) : x = kernel_size - 1
        y += random.randint(-1,1)
        if(y < 0): y = 0
        if(y > kernel_size - 1) : y = kernel_size - 1

    kernel = kernel/np.sum(kernel)
    return kernel

img = cv2.imread(_file)
scale = 0.5
small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


kern = generate_blur_kernel(31,25,0.5)

# Apply the horizontal kernel.
mb = cv2.filter2D(small, -1, kern)

# Save the outputs.
cv2.imwrite(f'{_file[:-4]}_resized.jpg', small)
cv2.imwrite(f'{_file[:-4]}_blur.jpg', mb)
cv2.imwrite(f'{_file[:-4]}_kernel.jpg',(kern / np.max(kern)) * 255)