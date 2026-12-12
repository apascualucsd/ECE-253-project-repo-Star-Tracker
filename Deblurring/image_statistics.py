import sys
import numpy as np
import cv2
from skimage.metrics import structural_similarity as compare_ssim
import matplotlib.pyplot as plt
import photutils


def mse(img1, img2):
    return np.mean(np.square(np.subtract(img1.astype(np.int16), img2.astype(np.int16))))

def main(*args, starAnalysis = False):
    args = args[0]
    
    img1 = cv2.imread(args[1])
    img2 = cv2.imread(args[2])
    # img3 = cv2.imread(args[3])
    # img4 = cv2.imread(args[4])
    
    height1, width1, _ = img1.shape
    height2, width2, _ = img2.shape
    
    #if(height1*width1 < height2*width2):
    img2 = cv2.resize(img2,(width1,height1))
    # img3 = cv2.resize(img3,(width1,height1))
    # img4 = cv2.resize(img4,(width1,height1))
    # else:
    #     img1 = cv2.resize(img1,(width2,height2))
        
        
    print(f"MSE: {mse(img1,img2)}")
    print(f"PSNR: {cv2.PSNR(img1,img2)}")
    
    img1_grey = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    img2_grey = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    # img3_grey = cv2.cvtColor(img3, cv2.COLOR_BGR2GRAY)
    # img4_grey = cv2.cvtColor(img4, cv2.COLOR_BGR2GRAY)
    
    (score, diff) = compare_ssim(img1_grey, img2_grey, full=True)
    diff = (diff * 255).astype("uint8")
    
    print(f"SSIM: {score}")
    if(starAnalysis):
        [bb_top_x, bb_top_y, bb_width, bb_height] = cv2.selectROI("Select Star Patch 1",img1, showCrosshair=False)
        #[bb2_top_x, bb2_top_y, bb2_width, bb2_height] = cv2.selectROI("Select Star Patch 2",img1, showCrosshair=False)
        
        mask = np.zeros(img1.shape[:2])
        for y in range(mask.shape[0]):
            for x in range(mask.shape[1]):
                if((x < bb_top_x or x > bb_top_x + bb_width or y < bb_top_y or y > bb_top_y + bb_height)): #and (x < bb2_top_x or x > bb2_top_x + bb2_width or y < bb2_top_y or y > bb2_top_y + bb2_height)):
                    mask[y,x] = 1
        
        threshold = 15.0
        fwhm = 5.0#full width as half maximum of gaussian kernel

        ratio = 1.0
        theta = 0.0
        sigma_radius = 1.5

        sharplo = 0.05
        sharphi = 1.5

        roundlo = -1.0
        roundhi = 1.0

        exclude_border = False
        peakmax = None
        brightest = None

        DAO = photutils.detection.DAOStarFinder(threshold,fwhm,ratio=ratio,theta=theta,sigma_radius=sigma_radius,sharplo=sharplo,sharphi=sharphi,roundlo=roundlo,roundhi=roundhi,exclude_border=exclude_border,peakmax=peakmax,brightest=brightest)
        #DAO = photutils.detection.IRAFStarFinder(threshold,fwhm)
        
        centroids = DAO.find_stars(img1_grey,mask.astype(bool))
        try: num_stars1 = len(centroids) 
        except: num_stars1 = 0
        for centroid in centroids:
            x_coord, y_coord = int(centroid['xcentroid']), int(centroid['ycentroid'])
            cv2.circle(img1, center=(x_coord,y_coord), radius=4, color=(0, 0, 255), thickness=2)
            
        plt.imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB))
        plt.show()

        
        centroids = DAO.find_stars(img2_grey,mask.astype(bool))
        try: num_stars2 = len(centroids) 
        except: num_stars2 = 0
        for centroid in centroids:
            x_coord, y_coord = int(centroid['xcentroid']), int(centroid['ycentroid'])
            cv2.circle(img2, center=(x_coord,y_coord), radius=4, color=(0, 0, 255), thickness=2)
            
        plt.imshow(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB))
        plt.show()
        
        # centroids = DAO.find_stars(img3_grey,mask.astype(bool))
        # try: num_stars3 = len(centroids) 
        # except: num_stars3 = 0
        # for centroid in centroids:
        #     x_coord, y_coord = int(centroid['xcentroid']), int(centroid['ycentroid'])
        #     cv2.circle(img3, center=(x_coord,y_coord), radius=4, color=(0, 0, 255), thickness=2)
            
        # plt.imshow(cv2.cvtColor(img3, cv2.COLOR_BGR2RGB))
        # plt.show()
        
        # centroids = DAO.find_stars(img4_grey,mask.astype(bool))
        # try: num_stars4 = len(centroids) 
        # except: num_stars4 = 0
        # for centroid in centroids:
        #     x_coord, y_coord = int(centroid['xcentroid']), int(centroid['ycentroid'])
        #     cv2.circle(img4, center=(x_coord,y_coord), radius=4, color=(0, 0, 255), thickness=2)
            
        # plt.imshow(cv2.cvtColor(img4, cv2.COLOR_BGR2RGB))
        # plt.show()
        
        print(f"Numstars (1, 2, 3, 4): {num_stars1} {num_stars2} ")#{num_stars3} {num_stars4}

 
if __name__ == "__main__":
    main(sys.argv, starAnalysis=True)