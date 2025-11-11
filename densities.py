import math
import pandas as pd
import numpy as np
import scipy.stats
from concurrent.futures import ThreadPoolExecutor
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.simplefilter("ignore", category=DeprecationWarning)

#All three different densities used in the experiments for the associated JCR are defined in this file.
#They follow the description and definition of the densities in the JCR paper, please see if any doubts.
#For reproducing the results of the experiments, the functions below must be used. 
#We enseure reproducibility by setting the seed of the random number generator in the sampling functions.


#15 nodes

#Smooth density
def sampling_fifteen_smooth(seed, N = 100):
    np.random.seed(seed)
    sample = np.zeros((N, 15))

    for i in range(0, N):
        sample[i, 0] = np.random.normal(0, 2)

        sample[i,1] = sample[i,0]**2 + np.random.normal(0, 0.5)

        u = np.random.uniform(0, 1)
        if u <= 1/3:
            sample[i,3] = np.random.normal(-4, 0.5)
        elif u <= 2/3:
            sample[i,3] = np.random.normal(0, 1)
        else:
            sample[i,3] = np.random.normal(4, 0.5)
        
        sample[i,2] =1 - 0.5*sample[i,3] + 0.5*sample[i,1] + np.random.normal(0, 1)

        u = np.random.uniform(0, 1)
        if u <= 0.25:
            sample[i,4] = np.random.normal(-10, 2)
        else:
            sample[i,4] = np.random.normal(10, 2)

        sample[i,5] =1/(1 + math.exp(-1 * sample[i, 3])) + np.random.normal(0, 0.5)

        sample[i, 7] = 1/(1 + math.exp(-1 * sample[i, 2])) + np.random.normal(0, 2)

        sample[i, 6] = sample[i, 0]**2 + sample[i, 2]**2 -2*sample[i, 2]*sample[i, 7] + np.random.normal(0, 2)
        
        sample[i, 8] = sample[i , 3]*sample[i, 4] + np.random.normal(0, 1)

        sample[i, 9] = 2 * sample[i, 4] +  np.random.normal(0, 0.5)

        u = np.random.uniform(0, 1)
        if u <= 2/3:
            sample[i, 10] = np.random.normal(10, 2)
        else:
            sample[i, 10] = np.random.normal(0, 1)

        u = np.random.uniform(0, 1)
        if u <= 2/3:
            sample[i, 14] = np.random.normal(-10, 2)
        else:
            sample[i, 14] = np.random.normal(0, 1)
        
        sample[i, 13] = -2*sample[i, 7] + sample[i, 8] + sample[i, 9] + np.random.normal(0, 2) 

        sample[i, 12] = sample[i, 14]**3 - sample[i, 10]**2 + sample[i, 13]**2 -2*sample[i, 8]*sample[i, 9] + 1/(1 + math.exp(-1 * sample[i, 7]))*1/(1 + math.exp(-1 * sample[i, 14])) + np.random.normal(0, 0.5)
        
        sample[i, 11] = 1/(1 + math.exp(-1 * sample[i, 6])) + 1/(1 + math.exp(-1 * sample[i, 5])) - sample[i, 12]**2 + sample[i, 10]**2 + np.random.normal(0, 2)

    return pd.DataFrame(sample, columns = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O'])


def compute_density_part1_fifteen_smooth(x):
    density = scipy.stats.norm(0, 2).pdf(x.iloc[0])
    density *= scipy.stats.norm(x.iloc[0]**2, 0.5).pdf(x.iloc[1])
    return density

def compute_density_part2_fifteen_smooth(x):
    density = (1/3)*scipy.stats.norm(-4, 0.5).pdf(x.iloc[3]) + (1/3)*scipy.stats.norm(0, 1).pdf(x.iloc[3]) + (1/3)*scipy.stats.norm(4, 0.5).pdf(x.iloc[3])
    density *= scipy.stats.norm(1 - 0.5*x.iloc[3] + 0.5*x.iloc[1], 1).pdf(x.iloc[2])
    return density

def compute_density_part3_fifteen_smooth(x):
    density = (1/2)*scipy.stats.norm(-10, 2).pdf(x.iloc[4]) + (1/2)*scipy.stats.norm(10, 2).pdf(x.iloc[4])
    density *= scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[3])), 0.5).pdf(x.iloc[5])
    return density

def compute_density_part4_fifteen_smooth(x):
    density = scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[2])), 2).pdf(x.iloc[7])
    density *= scipy.stats.norm(x.iloc[0]**2 + x.iloc[2]**2 -2*x.iloc[2]*x.iloc[7], 2).pdf(x.iloc[6])
    return density

def compute_density_part5_fifteen_smooth(x):
    density = scipy.stats.norm(x.iloc[3]*x.iloc[4], 1).pdf(x.iloc[8])
    density *= scipy.stats.norm(2 * x.iloc[4], 0.5).pdf(x.iloc[9])
    return density

def compute_density_part6_fifteen_smooth(x):
    density = (2/3)*scipy.stats.norm(10, 2).pdf(x.iloc[10]) + (1/3)*scipy.stats.norm(0, 1).pdf(x.iloc[10])
    density *= (2/3)*scipy.stats.norm(-10, 2).pdf(x.iloc[14]) + (1/3)*scipy.stats.norm(0, 1).pdf(x.iloc[14])
    return density

def compute_density_part7_fifteen_smooth(x):
    density = scipy.stats.norm(-2*x.iloc[7] + x.iloc[8] + x.iloc[9], 2).pdf(x.iloc[13])
    density *= scipy.stats.norm(x.iloc[14]**3 - x.iloc[10]**2 + x.iloc[13]**2 -2*x.iloc[8]*x.iloc[9] + 1/(1 + math.exp(-1 * x.iloc[7]))*1/(1 + math.exp(-1 * x.iloc[14])), 0.5).pdf(x.iloc[12])
    return density

def compute_density_part8_fifteen_smooth(x):
    density = scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[6])) + 1/(1 + math.exp(-1 * x.iloc[5])) - x.iloc[12]**2 + x.iloc[10]**2, 2).pdf(x.iloc[11])
    return density

def log_density_fifteen_smooth(x):
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(compute_density_part1_fifteen_smooth, x),
            executor.submit(compute_density_part2_fifteen_smooth, x),
            executor.submit(compute_density_part3_fifteen_smooth, x),
            executor.submit(compute_density_part4_fifteen_smooth, x),
            executor.submit(compute_density_part5_fifteen_smooth, x),
            executor.submit(compute_density_part6_fifteen_smooth, x),
            executor.submit(compute_density_part7_fifteen_smooth, x),
            executor.submit(compute_density_part8_fifteen_smooth, x)
        ]
        results = [future.result() for future in futures]

    density = results[0]
    for result in results[1:]:
        density *= result

    if density <= 2.22 ** -308:
        density = 2.22 ** -308
    return math.log(density)



#Medium density
def sampling_fifteen_medium(seed, N = 100):
    np.random.seed(seed)
    sample = np.zeros((N, 15))

    for i in range(0, N):
        sample[i, 0] = np.random.normal(0, 2)

        u = np.random.uniform(0, 1)
        if u <= 0.5:
            sample[i,1] = sample[i,0]**2 + np.random.normal(0, 0.5)
        else:
            sample[i,1] = -sample[i,0]**2 + np.random.normal(0, 0.5)

        u = np.random.uniform(0, 1)
        if u <= 1/3:
            sample[i,3] = np.random.normal(-4, 0.5)
        elif u <= 2/3:
            sample[i,3] = np.random.normal(0, 1)
        else:
            sample[i,3] = np.random.normal(4, 0.5)
        
        sample[i,2] =1 - 0.5*sample[i,3] + 0.5*sample[i,1] + np.random.normal(0, 1)

        u = np.random.uniform(0, 1)
        if u <= 0.25:
            sample[i,4] = np.random.normal(-10, 2)
        elif u <= 0.5:
            sample[i,4] = np.random.normal(-3, 1)
        elif u <= 0.75:
            sample[i,4] = np.random.normal(3, 1)
        else:
            sample[i,4] = np.random.normal(10, 2)

        u = np.random.uniform(0, 1)
        if u <= 1/(1 + math.exp(-1 * sample[i, 3])/10)/2 :
            sample[i,5] =sample[i, 3] + np.random.normal(0, 0.5)
        elif u <= 1/(1 + math.exp(-1 * sample[i, 3])/10) :
            sample[i,5] = -sample[i, 3] + np.random.normal(0, 0.5)
        else:
            sample[i, 5] = sample[i, 3]**2 + np.random.normal(0, 0.5)

        u = np.random.uniform(0, 1)
        if u <= 1/(1 + math.exp(-1 * sample[i, 2])/10)/2 :
            sample[i,7] =sample[i, 2] + np.random.normal(0, 0.5)
        elif u <= 1/(1 + math.exp(-1 * sample[i, 2])/10) :
            sample[i,7] = -sample[i, 2] + np.random.normal(0, 0.5)
        else:
            sample[i, 7] = sample[i, 2]**2 + np.random.normal(0, 0.5)

        weights_sum = sample[i, 0]**2 + sample[i, 2]**2 + abs(-2*sample[i, 2]*sample[i, 7])
        u = np.random.uniform(0, 1)
        if u <= sample[i, 0]**2/weights_sum :
            sample[i,6] = np.random.normal(-4, 0.5) 
        elif u <= (sample[i, 0]**2 + sample[i, 2]**2)/weights_sum :
            sample[i,6] = np.random.normal(0, 1)
        else:
            sample[i,6] = np.random.normal(4, 0.5)
        
        weights_sum = abs(sample[i , 3]) + abs(sample[i, 4])
        u = np.random.uniform(0, 1)
        if u <= abs(sample[i, 3])/weights_sum :
            sample[i, 8] = -sample[i , 3]*sample[i, 4] + np.random.normal(0, 1)
        else:
            sample[i, 8] = sample[i , 3]*sample[i, 4] + np.random.normal(0, 1)

        sample[i, 9] = 2 * sample[i, 4] +  np.random.normal(0, 0.5)

        u = np.random.uniform(0, 1)
        if u <= 2/3:
            sample[i, 10] = np.random.normal(10, 2)
        else:
            sample[i, 10] = np.random.normal(0, 1)

        u = np.random.uniform(0, 1)
        if u <= 2/3:
            sample[i, 14] = np.random.normal(-10, 2)
        else:
            sample[i, 14] = np.random.normal(0, 1)

        
        sample[i, 13] = -2*sample[i, 7] + sample[i, 8] + sample[i, 9] + np.random.normal(0, 2) 

        weights_sum = abs(sample[i, 14]) + abs(sample[i, 10]) + abs(sample[i, 13]) + abs(sample[i, 8]) + abs(sample[i, 7])
        u = np.random.uniform(0, 1)
        if u <= abs(sample[i, 14])/weights_sum :
            sample[i, 12] = sample[i, 14]**3 + np.random.normal(0, 0.5)
        elif u <= (abs(sample[i, 14]) + abs(sample[i, 10]))/weights_sum :
            sample[i, 12] = sample[i, 10]**2 + np.random.normal(0, 0.5)
        elif u <= (abs(sample[i, 14]) + abs(sample[i, 10]) + abs(sample[i, 13]))/weights_sum :
            sample[i, 12] = sample[i, 13]**2 + np.random.normal(0, 0.5)
        elif u <= (abs(sample[i, 14]) + abs(sample[i, 10]) + abs(sample[i, 13]) + abs(sample[i, 13]))/weights_sum :
            sample[i, 12] = -2*sample[i, 8]*sample[i, 9] + np.random.normal(0, 0.5)
        else:
            sample[i, 12] = 1/(1 + math.exp(-1 * sample[i, 7]))*1/(1 + math.exp(-1 * sample[i, 14])) + np.random.normal(0, 0.5)

        weights_sum = abs(sample[i, 6]) + abs(sample[i, 5]) + abs(sample[i, 10])
        u = np.random.uniform(0, 1)
        if u <= abs(sample[i, 6])/weights_sum :
            sample[i, 11] = 1/(1 + math.exp(-1 * sample[i, 6])) + sample[i, 12] + np.random.normal(0, 2)
        elif u <= (abs(sample[i, 6]) + abs(sample[i, 5]))/weights_sum :
            sample[i, 11] = -(1/(1 + math.exp(-1 * sample[i, 6])) + 1/(1 + math.exp(-1 * sample[i, 5]))) + np.random.normal(0, 2)  
        else:
            sample[i, 11] = sample[i, 10]**2 + np.random.normal(0, 1)
              

    return pd.DataFrame(sample, columns = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O'])


def compute_density_part1_fifteen_medium(x):
    density = scipy.stats.norm(0, 2).pdf(x.iloc[0])
    density *= 0.5 * scipy.stats.norm(x.iloc[0]**2, 0.5).pdf(x.iloc[1]) + 0.5 * scipy.stats.norm(-x.iloc[0]**2, 0.5).pdf(x.iloc[1])
    return density

def compute_density_part2_fifteen_medium(x):
    density = (1/3)*scipy.stats.norm(-4, 0.5).pdf(x.iloc[3]) + (1/3)*scipy.stats.norm(0, 1).pdf(x.iloc[3]) + (1/3)*scipy.stats.norm(4, 0.5).pdf(x.iloc[3])
    density *= scipy.stats.norm(1 - 0.5*x.iloc[3] + 0.5*x.iloc[1], 1).pdf(x.iloc[2])
    return density

def compute_density_part3_fifteen_medium(x):
    density = 0.25*scipy.stats.norm(-10, 2).pdf(x.iloc[4]) + 0.25*scipy.stats.norm(-3, 1).pdf(x.iloc[4]) + 0.25*scipy.stats.norm(3, 1).pdf(x.iloc[4]) + 0.25*scipy.stats.norm(10, 2).pdf(x.iloc[4])
    density *= (1/(1 + math.exp(-1 * x.iloc[3])/10)/2)*scipy.stats.norm(x.iloc[3], 0.5).pdf(x.iloc[5]) + (1/(1 + math.exp(-1 * x.iloc[3])/10)/2)*scipy.stats.norm(-x.iloc[3], 0.5).pdf(x.iloc[5]) + (1 - 1/(1 + math.exp(-1 * x.iloc[3])/10))*scipy.stats.norm(x.iloc[3]**2, 0.5).pdf(x.iloc[5])
    return density

def compute_density_part4_fifteen_medium(x):
    density = (1/(1 + math.exp(-1 * x.iloc[2])/10)/2)*scipy.stats.norm(x.iloc[2], 0.5).pdf(x.iloc[7]) + (1/(1 + math.exp(-1 * x.iloc[2])/10)/2)*scipy.stats.norm(-x.iloc[2], 0.5).pdf(x.iloc[7]) + (1 - 1/(1 + math.exp(-1 * x.iloc[2])/10))*scipy.stats.norm(x.iloc[2]**2, 0.5).pdf(x.iloc[7])
    weights_sum = x.iloc[0]**2 + x.iloc[2]**2 + abs(-2*x.iloc[2]*x.iloc[7])
    density *= (x.iloc[0]**2/weights_sum)*scipy.stats.norm(-4, 0.5).pdf(x.iloc[6]) + (x.iloc[2]**2/weights_sum)*scipy.stats.norm(0, 1).pdf(x.iloc[6]) + (abs(-2*x.iloc[2]*x.iloc[7])/weights_sum)*scipy.stats.norm(4, 0.5).pdf(x.iloc[6])
    
    return density

def compute_density_part5_fifteen_medium(x):
    density = (abs(x.iloc[3])/(abs(x.iloc[3]) + abs(x.iloc[4])))*scipy.stats.norm(-x.iloc[3]*x.iloc[4], 1).pdf(x.iloc[8]) + (abs(x.iloc[4])/(abs(x.iloc[3]) + abs(x.iloc[4])))*scipy.stats.norm(x.iloc[3]*x.iloc[4], 1).pdf(x.iloc[8])
    density *= scipy.stats.norm(2 * x.iloc[4], 0.5).pdf(x.iloc[9])
    return density

def compute_density_part6_fifteen_medium(x):
    density = (2/3)*scipy.stats.norm(10, 2).pdf(x.iloc[10]) + (1/3)*scipy.stats.norm(0, 1).pdf(x.iloc[10])
    density *= (2/3)*scipy.stats.norm(-10, 2).pdf(x.iloc[14]) + (1/3)*scipy.stats.norm(0, 1).pdf(x.iloc[14])
    return density

def compute_density_part7_fifteen_medium(x):
    density = scipy.stats.norm(-2*x.iloc[7] + x.iloc[8] + x.iloc[9], 2).pdf(x.iloc[13])
    weights_sum = abs(x.iloc[14]) + abs(x.iloc[10]) + abs(x.iloc[13]) + abs(x.iloc[8]) + abs(x.iloc[7])
    density *= (abs(x.iloc[14])/weights_sum)*scipy.stats.norm(x.iloc[14]**3, 0.5).pdf(x.iloc[12]) + (abs(x.iloc[10])/weights_sum)*scipy.stats.norm(x.iloc[10]**2, 0.5).pdf(x.iloc[12]) + (abs(x.iloc[13])/weights_sum)*scipy.stats.norm(x.iloc[13]**2, 0.5).pdf(x.iloc[12]) + (abs(x.iloc[8])/weights_sum)*scipy.stats.norm(-2*x.iloc[8]*x.iloc[9], 0.5).pdf(x.iloc[12]) + (abs(x.iloc[7])/weights_sum)*scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[7]))*1/(1 + math.exp(-1 * x.iloc[14])), 0.5).pdf(x.iloc[12])
    return density

def compute_density_part8_fifteen_medium(x):
    weights_sum = abs(x.iloc[6]) + abs(x.iloc[5]) + abs(x.iloc[10])
    density = (abs(x.iloc[6])/weights_sum)*scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[6])) + x.iloc[12], 2).pdf(x.iloc[11]) + (abs(x.iloc[5])/weights_sum)*scipy.stats.norm(-(1/(1 + math.exp(-1 * x.iloc[6])) + 1/(1 + math.exp(-1 * x.iloc[5]))), 2).pdf(x.iloc[11]) + (abs(x.iloc[10])/weights_sum)*scipy.stats.norm(x.iloc[10]**2, 1).pdf(x.iloc[11])
    return density

def log_density_fifteen_medium(x):
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(compute_density_part1_fifteen_medium, x),
            executor.submit(compute_density_part2_fifteen_medium, x),
            executor.submit(compute_density_part3_fifteen_medium, x),
            executor.submit(compute_density_part4_fifteen_medium, x),
            executor.submit(compute_density_part5_fifteen_medium, x),
            executor.submit(compute_density_part6_fifteen_medium, x),
            executor.submit(compute_density_part7_fifteen_medium, x),
            executor.submit(compute_density_part8_fifteen_medium, x)
        ]
        results = [future.result() for future in futures]

    density = results[0]
    for result in results[1:]:
        density *= result

    if density <= 2.22 ** -308:
        density = 2.22 ** -308
    return math.log(density)




#Rough density
def sampling_fifteen_rough(seed, N = 100):
    np.random.seed(seed)
    sample = np.zeros((N, 15))

    for i in range(0, N):
        sample[i, 0] = np.random.normal(0, 2)

        u = np.random.uniform(0, 1)
        if u <= 1/3:
            sample[i,1] = sample[i,0]**2 + np.random.normal(0, 0.5)
        elif u <= 2/3:
            sample[i,1] = sample[i,0] + np.random.normal(0, 0.5)
        else:
            sample[i,1] = -sample[i,0]**2 + np.random.normal(0, 0.5)

        u = np.random.uniform(0, 1)
        if u <= 1/4:
            sample[i,3] = np.random.normal(-8, 0.5)
        elif u <= 2/4:
            sample[i,3] = np.random.normal(-4, 1)
        elif u <= 3/4:
            sample[i,3] = np.random.normal(4, 1)
        else:
            sample[i,3] = np.random.normal(8, 0.5)
        
        sample[i,2] =1 - 0.5*sample[i,3] + 0.5*sample[i,1] + np.random.normal(0, 1)

        u = np.random.uniform(0, 1)
        if u <= 1/5:
            sample[i,4] = np.random.normal(-10, 2)
        elif u <= 2/5:
            sample[i,4] = np.random.normal(-3, 1)
        elif u <= 3/5:
            sample[i,4] = np.random.normal(0, 1)
        elif u <= 4/5:
            sample[i,4] = np.random.normal(3, 1)
        else:
            sample[i,4] = np.random.normal(10, 2)

        u = np.random.uniform(0, 1)
        if u <= 1/(1 + math.exp(-1 * sample[i, 3])/10)/3 :
            sample[i,5] =sample[i, 3] + np.random.normal(0, 0.5)
        elif u <= 1/(1 + math.exp(-1 * sample[i, 3])/10)*2/3 :
            sample[i,5] = -sample[i, 3] + np.random.normal(0, 0.5)
        elif u <= 1/(1 + math.exp(-1 * sample[i, 3])/10) :
            sample[i,5] = sample[i, 3]**2/10 + np.random.normal(0, 0.5)
        else:
            sample[i, 5] = -sample[i, 3]**2/10 + np.random.normal(0, 0.5)

        u = np.random.uniform(0, 1)
        if u <= 1/(1 + math.exp(-1 * sample[i, 2])/10)/3 :
            sample[i,7] =sample[i, 2] + np.random.normal(0, 0.5)
        elif u <= 1/(1 + math.exp(-1 * sample[i, 2])/10)*2/3 :
            sample[i,7] = -sample[i, 2] + np.random.normal(0, 0.5)
        elif u <= 1/(1 + math.exp(-1 * sample[i, 2])/10) :
            sample[i,7] = sample[i, 2]**2/100 + np.random.normal(0, 0.5)
        else:
            sample[i, 7] = -sample[i, 2]**2/100 + np.random.normal(0, 0.5)

        weights_sum = sample[i, 0]**2 + sample[i, 2]**2 + abs(sample[i, 2]) + abs(sample[i, 7])
        u = np.random.uniform(0, 1)
        if u <= sample[i, 0]**2/weights_sum :
            sample[i,6] = np.random.normal(-4, 0.5) 
        elif u <= (sample[i, 0]**2 + sample[i, 2]**2)/weights_sum :
            sample[i,6] = np.random.normal(-2, 1)
        elif u <= (sample[i, 0]**2 + sample[i, 2]**2 + abs(sample[i, 2]))/weights_sum :
            sample[i,6] = np.random.normal(2, 1)
        else:
            sample[i,6] = np.random.normal(4, 0.5)
        
        weights_sum = sample[i, 4]**2 + sample[i , 3]**2 + abs(sample[i , 3]*sample[i, 4]) 
        u = np.random.uniform(0, 1)
        if u <=  sample[i, 4]**2/weights_sum :
            sample[i, 8] = -sample[i , 3]*sample[i, 4]**2 + np.random.normal(0, 1)
        elif u <= (sample[i, 4]**2 + sample[i , 3]**2)/weights_sum :
            sample[i, 8] = -sample[i , 3]**2*sample[i, 4] + np.random.normal(0, 1)
        else:
            sample[i, 8] = sample[i , 3]*sample[i, 4] + np.random.normal(0, 1)

        sample[i, 9] = 2 * sample[i, 4] +  np.random.normal(0, 0.5)

        u = np.random.uniform(0, 1)
        if u <= 1/3:
            sample[i, 10] = np.random.normal(-10, 1)
        elif u <= 2/3:
            sample[i, 10] = np.random.normal(10, 2)
        else:
            sample[i, 10] = np.random.normal(0, 1)

        u = np.random.uniform(0, 1)
        if u <= 1/3:
            sample[i, 14] = np.random.normal(-5, 2)
        elif u <= 2/3:
            sample[i, 14] = np.random.normal(5, 1)
        else:
            sample[i, 14] = np.random.normal(0, 1)

        
        sample[i, 13] = -2*sample[i, 7] + sample[i, 8] + sample[i, 9] + np.random.normal(0, 2) 

        weights_sum = abs(sample[i, 14]) + abs(sample[i, 10]) + abs(sample[i, 13]) + abs(sample[i, 8]) + abs(sample[i, 7])
        u = np.random.uniform(0, 1)
        if u <= abs(sample[i, 14])/weights_sum :
            sample[i, 12] = sample[i, 14]**3 + np.random.normal(0, 0.5)
        elif u <= (abs(sample[i, 14]) + abs(sample[i, 10]))/weights_sum :
            sample[i, 12] = sample[i, 10]**2 + np.random.normal(0, 0.5)
        elif u <= (abs(sample[i, 14]) + abs(sample[i, 10]) + abs(sample[i, 13]))/weights_sum :
            sample[i, 12] = sample[i, 13]**2 + np.random.normal(0, 0.5)
        elif u <= (abs(sample[i, 14]) + abs(sample[i, 10]) + abs(sample[i, 13]) + abs(sample[i, 13]))/weights_sum :
            sample[i, 12] = -2*sample[i, 8]*sample[i, 9] + np.random.normal(0, 0.5)
        else:
            sample[i, 12] = 1/(1 + math.exp(-1 * sample[i, 7]))*1/(1 + math.exp(-1 * sample[i, 14])) + np.random.normal(0, 0.5)

        weights_sum = abs(sample[i, 6]) + abs(sample[i, 5]) + abs(sample[i, 10]) + abs(sample[i, 6]*sample[i, 5]*sample[i, 10]) 
        u = np.random.uniform(0, 1)
        if u <= abs(sample[i, 6])/weights_sum :
            sample[i, 11] = 1/(1 + math.exp(-1 * sample[i, 6])) + sample[i, 12] + np.random.normal(0, 2)
        elif u <= (abs(sample[i, 6]) + abs(sample[i, 5]))/weights_sum :
            sample[i, 11] = -(1/(1 + math.exp(-1 * sample[i, 6])) + 1/(1 + math.exp(-1 * sample[i, 5]))) + np.random.normal(0, 2)  
        elif u <= (abs(sample[i, 6]) + abs(sample[i, 5]) + abs(sample[i, 10]))/weights_sum :
            sample[i, 11] = sample[i, 10]**2 + np.random.normal(0, 1)
        else: 
            sample[i, 11] = sample[i, 6]*sample[i, 5]*sample[i, 10] + np.random.normal(0, 1)
              

    return pd.DataFrame(sample, columns = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O'])


def compute_density_part1_fifteen_rough(x):
    density = scipy.stats.norm(0, 2).pdf(x.iloc[0])
    density *= 1/3 * scipy.stats.norm(x.iloc[0]**2, 0.5).pdf(x.iloc[1]) + 1/3 * scipy.stats.norm(-x.iloc[0]**2, 0.5).pdf(x.iloc[1]) + 1/3 * scipy.stats.norm(x.iloc[0], 0.5).pdf(x.iloc[1])
    return density

def compute_density_part2_fifteen_rough(x):
    density = (1/4)*scipy.stats.norm(-4, 0.5).pdf(x.iloc[3]) + (1/4)*scipy.stats.norm(4, 1).pdf(x.iloc[3]) + (1/4)*scipy.stats.norm(-8, 0.5).pdf(x.iloc[3]) + (1/4)*scipy.stats.norm(8, 0.5).pdf(x.iloc[3])
    density *= scipy.stats.norm(1 - 0.5*x.iloc[3] + 0.5*x.iloc[1], 1).pdf(x.iloc[2])
    return density

def compute_density_part3_fifteen_rough(x):
    density = 1/5 * scipy.stats.norm(-10, 2).pdf(x.iloc[4]) + 1/5 * scipy.stats.norm(-3, 1).pdf(x.iloc[4]) + 1/5 * scipy.stats.norm(3, 1).pdf(x.iloc[4]) + 1/5 * scipy.stats.norm(10, 2).pdf(x.iloc[4]) + 1/5 * scipy.stats.norm(0, 1).pdf(x.iloc[4])
    density *= (1/(1 + math.exp(-1 * x.iloc[3])/10)/3)*scipy.stats.norm(x.iloc[3], 0.5).pdf(x.iloc[5]) + (1/(1 + math.exp(-1 * x.iloc[3])/10)/3)*scipy.stats.norm(-x.iloc[3], 0.5).pdf(x.iloc[5]) + (1 - 1/(1 + math.exp(-1 * x.iloc[3])/10)/3)*scipy.stats.norm(x.iloc[3]**2/10, 0.5).pdf(x.iloc[5]) + (1 - 1/(1 + math.exp(-1 * x.iloc[3])/10)) * scipy.stats.norm(-x.iloc[3]**2/10, 0.5).pdf(x.iloc[5])
    return density

def compute_density_part4_fifteen_rough(x):
    density = (1/(1 + math.exp(-1 * x.iloc[2])/10)/3)*scipy.stats.norm(x.iloc[2], 0.5).pdf(x.iloc[7]) + (1/(1 + math.exp(-1 * x.iloc[2])/10)/3)*scipy.stats.norm(-x.iloc[2], 0.5).pdf(x.iloc[7]) + (1/(1 + math.exp(-1 * x.iloc[2])/10)/3) * scipy.stats.norm(x.iloc[2]**2/100, 0.5).pdf(x.iloc[7]) + (1 - 1/(1 + math.exp(-1 * x.iloc[2])/10))*scipy.stats.norm(-x.iloc[2]**2/100, 0.5).pdf(x.iloc[7])
    weights_sum = x.iloc[0]**2 + x.iloc[2]**2 + abs(x.iloc[2]) + abs(x.iloc[7])
    density *= (abs(x.iloc[0]**2)/weights_sum)*scipy.stats.norm(-4, 0.5).pdf(x.iloc[6]) + (abs(x.iloc[2]**2)/weights_sum)*scipy.stats.norm(-2, 1).pdf(x.iloc[6]) + (abs(x.iloc[2])/weights_sum)*scipy.stats.norm(2, 1).pdf(x.iloc[6]) + (abs(x.iloc[7])/weights_sum)*scipy.stats.norm(4, 0.5).pdf(x.iloc[6])
    return density

def compute_density_part5_fifteen_rough(x):
    weights_sum = x.iloc[4]**2 + x.iloc[3]**2 + abs(x.iloc[3]*x.iloc[4]) 
    density = x.iloc[4]**2/weights_sum * scipy.stats.norm(-x.iloc[3]*x.iloc[4]**2, 1).pdf(x.iloc[8]) + x.iloc[3]**2/weights_sum * scipy.stats.norm(-x.iloc[3]**2*x.iloc[4], 1).pdf(x.iloc[8]) + abs(x.iloc[3]*x.iloc[4])/weights_sum * scipy.stats.norm(x.iloc[3]*x.iloc[4], 1).pdf(x.iloc[8])
    density *= scipy.stats.norm(2 * x.iloc[4], 0.5).pdf(x.iloc[9])
    return density

def compute_density_part6_fifteen_rough(x):
    density = (1/3)*scipy.stats.norm(10, 2).pdf(x.iloc[10]) + (1/3)*scipy.stats.norm(0, 1).pdf(x.iloc[10]) + (1/3)*scipy.stats.norm(-10, 1).pdf(x.iloc[10])
    density *= (1/3)*scipy.stats.norm(-5, 2).pdf(x.iloc[14]) + (1/3)*scipy.stats.norm(0, 1).pdf(x.iloc[14]) + (1/3)*scipy.stats.norm(5, 1).pdf(x.iloc[14])
    return density

def compute_density_part7_fifteen_rough(x):
    density = scipy.stats.norm(-2*x.iloc[7] + x.iloc[8] + x.iloc[9], 2).pdf(x.iloc[13])
    weights_sum = abs(x.iloc[14]) + abs(x.iloc[10]) + abs(x.iloc[13]) + abs(x.iloc[8]) + abs(x.iloc[7])
    density *= (abs(x.iloc[14])/weights_sum)*scipy.stats.norm(x.iloc[14]**3, 0.5).pdf(x.iloc[12]) + (abs(x.iloc[10])/weights_sum)*scipy.stats.norm(x.iloc[10]**2, 0.5).pdf(x.iloc[12]) + (abs(x.iloc[13])/weights_sum)*scipy.stats.norm(x.iloc[13]**2, 0.5).pdf(x.iloc[12]) + (abs(x.iloc[8])/weights_sum)*scipy.stats.norm(-2*x.iloc[8]*x.iloc[9], 0.5).pdf(x.iloc[12]) + (abs(x.iloc[7])/weights_sum)*scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[7]))*1/(1 + math.exp(-1 * x.iloc[14])), 0.5).pdf(x.iloc[12])
    return density

def compute_density_part8_fifteen_rough(x):
    weights_sum = abs(x.iloc[6]) + abs(x.iloc[5]) + abs(x.iloc[10])+ abs(x.iloc[6]*x.iloc[5]*x.iloc[10]) 
    density = (abs(x.iloc[6])/weights_sum)*scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[6])) + x.iloc[12], 2).pdf(x.iloc[11]) + (abs(x.iloc[5])/weights_sum)*scipy.stats.norm(-(1/(1 + math.exp(-1 * x.iloc[6])) + 1/(1 + math.exp(-1 * x.iloc[5]))), 2).pdf(x.iloc[11]) + (abs(x.iloc[10])/weights_sum)*scipy.stats.norm(x.iloc[10]**2, 1).pdf(x.iloc[11]) + (abs(x.iloc[6]*x.iloc[5]*x.iloc[10])/weights_sum)*scipy.stats.norm(x.iloc[6]*x.iloc[5]*x.iloc[10], 1).pdf(x.iloc[11])
    return density

def log_density_fifteen_rough(x):
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(compute_density_part1_fifteen_rough, x),
            executor.submit(compute_density_part2_fifteen_rough, x),
            executor.submit(compute_density_part3_fifteen_rough, x),
            executor.submit(compute_density_part4_fifteen_rough, x),
            executor.submit(compute_density_part5_fifteen_rough, x),
            executor.submit(compute_density_part6_fifteen_rough, x),
            executor.submit(compute_density_part7_fifteen_rough, x),
            executor.submit(compute_density_part8_fifteen_rough, x)
        ]
        results = [future.result() for future in futures]

    density = results[0]
    for result in results[1:]:
        density *= result

    if density <= 2.22 ** -308:
        density = 2.22 ** -308
    return math.log(density)


##10 nodes


#Smooth density
def sampling_ten_smooth(seed, N = 100):
    np.random.seed(seed)
    sample = np.zeros((N, 10))

    for i in range(0, N):
        sample[i, 0] = np.random.normal(0, 1)
        
        u = np.random.uniform(size=1)
        if u <= 0.5:
            sample[i, 1] = np.random.normal(0, 1)
        elif u <= 0.75:
            sample[i, 1] = np.random.normal(-2, 0.5)
        else:
            sample[i, 1] = np.random.normal(2, 0.5)

        sample[i, 2] = np.random.normal(5 - sample[i, 1]**2, 1)

        sample[i, 3] = np.random.normal(2 + 0.5*sample[i, 0], 0.5)

        sample[i, 4] = np.random.normal(2 - 0.5*sample[i, 0], 0.5)

        sample[i, 5] = sample[i, 0]*sample[i, 1]*sample[i, 4] + np.random.normal(0, 0.5)

        sample[i, 7] = sample[i, 2]**2 + sample[i, 3] + np.random.normal(0, 0.5)

        sample[i, 6] = sample[i, 1]*sample[i, 2]/10 - sample[i, 5]*sample[i, 7]/10 + np.random.normal(0, 1)

        
        sample[i, 8] = np.random.normal(sample[i, 2], 1)

        sample[i, 9] =  1/(1 + math.exp(-1 * sample[i, 4])) + 1/(1 + math.exp(-1 * sample[i, 5]))*sample[i, 7] - sample[i, 6]**2 + sample[i, 8]**2 + np.random.normal(0, 2)

    return pd.DataFrame(sample, columns = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'])


def compute_density_part1_ten_smooth(x):
    density = scipy.stats.norm(0, 1).pdf(x.iloc[0])
    density *= 0.5 * scipy.stats.norm(0, 1).pdf(x.iloc[1]) + 0.25 * scipy.stats.norm(2, 0.5).pdf(x.iloc[1]) + 0.25 * scipy.stats.norm(-2, 0.5).pdf(x.iloc[1])
    return density

def compute_density_part2_ten_smooth(x):
    density = scipy.stats.norm(5 - x.iloc[1]**2, 1).pdf(x.iloc[2])
    return density

def compute_density_part3_ten_smooth(x):
    density = scipy.stats.norm(2 + 0.5*x.iloc[0], 0.5).pdf(x.iloc[3])
    return density

def compute_density_part4_ten_smooth(x):
    density = scipy.stats.norm(2 - 0.5*x.iloc[0], 0.5).pdf(x.iloc[4])
    return density

def compute_density_part5_ten_smooth(x):
    density = scipy.stats.norm(x.iloc[0]*x.iloc[1]*x.iloc[4], 0.5).pdf(x.iloc[5])
    density *=  scipy.stats.norm(x.iloc[2]**2 + x.iloc[3], 0.5).pdf(x.iloc[7])
    return density

def compute_density_part6_ten_smooth(x):
    density = scipy.stats.norm(x.iloc[1]*x.iloc[2]/10 - x.iloc[5]*x.iloc[7]/10, 1).pdf(x.iloc[6])
    density *= scipy.stats.norm(x.iloc[2], 1).pdf(x.iloc[8])
    density *= scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[4])) + 1/(1 + math.exp(-1 * x.iloc[5]))*x.iloc[7] - x.iloc[6]**2 + x.iloc[8]**2, 2).pdf(x.iloc[9])
    return density

def log_density_ten_smooth(x):
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(compute_density_part1_ten_smooth, x),
            executor.submit(compute_density_part2_ten_smooth, x),
            executor.submit(compute_density_part3_ten_smooth, x),
            executor.submit(compute_density_part4_ten_smooth, x),
            executor.submit(compute_density_part5_ten_smooth, x),
            executor.submit(compute_density_part6_ten_smooth, x)
        ]
        results = [future.result() for future in futures]

    density = results[0]
    density *= results[1]
    density *= results[2]
    density *= results[3]
    density *= results[4]
    density *= results[5]

    if density <= 2.22 ** -308:
        density = 2.22 ** -308
    return math.log(density)




#Medium density
def sampling_ten_medium(seed, N = 100):
    np.random.seed(seed)
    sample = np.zeros((N, 10))

    for i in range(0, N):
        sample[i, 0] = np.random.normal(0, 1)
        
        u = np.random.uniform(size=1)
        if u <= 0.5:
            sample[i, 1] = np.random.normal(0, 1)
        elif u <= 0.75:
            sample[i, 1] = np.random.normal(-2, 1)
        else:
            sample[i, 1] = np.random.normal(2, 1)

        sample[i, 2] = np.random.normal(5 - sample[i, 1]**2, 1)

        sample[i, 3] = np.random.normal(2 + 0.5*sample[i, 0], 0.5)

        sample[i, 4] = np.random.normal(2 - 0.5*sample[i, 0], 0.5)

        weights_sum = abs(sample[i, 0] - 1) + abs(sample[i, 1]) + abs(sample[i, 4] - 0.5)
        u = np.random.uniform(size=1)
        if u <= abs(sample[i, 0] - 1)/weights_sum:
            sample[i, 5] = np.random.normal(-2, 0.5)
        elif u <= (abs(sample[i, 0] - 1) + abs(sample[i, 1]))/weights_sum:
            sample[i, 5] = np.random.normal(2, 0.5)
        else:
            sample[i, 5] = np.random.normal(0, 0.5)

        weights_sum = abs(sample[i, 2]) + abs(sample[i, 3])
        u = np.random.uniform(size=1)
        if u <= abs(sample[i, 2])/weights_sum:
            sample[i, 7] = np.random.normal(-2, 1)
        else:
            sample[i, 7] = np.random.normal(2, 1)

        weights_sum = abs(sample[i, 1]) + abs(sample[i, 2]) + abs(sample[i, 5]) + abs(sample[i, 7])
        u = np.random.uniform(size=1)
        if u <= abs(sample[i, 1])/weights_sum:
            sample[i, 6] = np.random.normal(-4, 0.5)
        elif u <= (abs(sample[i, 1]) + abs(sample[i, 2]))/weights_sum:
            sample[i, 6] = np.random.normal(-2, 0.5)
        elif u <= (abs(sample[i, 1]) + abs(sample[i, 2]) + abs(sample[i, 5]))/weights_sum:
            sample[i, 6] = np.random.normal(2, 0.5)
        else:   
            sample[i, 6] = np.random.normal(4, 0.5)
        
        sample[i, 8] = np.random.normal(sample[i, 2], 1)

        weights_sum = abs(sample[i, 4]) + abs(sample[i, 5]) + abs(sample[i, 6]) + abs(sample[i, 7]) + abs(sample[i, 8])
        u = np.random.uniform(size=1)
        if u <= abs(sample[i, 4])/weights_sum:
            sample[i, 9] = np.random.normal(-4, 0.5)
        elif u <= (abs(sample[i, 4]) + abs(sample[i, 5]))/weights_sum:
            sample[i, 9] = np.random.normal(-2, 0.5)
        elif u <= (abs(sample[i, 4]) + abs(sample[i, 5]) + abs(sample[i, 6]))/weights_sum:
            sample[i, 9] = np.random.normal(0, 0.5)
        elif u <= (abs(sample[i, 4]) + abs(sample[i, 5]) + abs(sample[i, 6]) + abs(sample[i, 7]))/weights_sum:
            sample[i, 9] = np.random.normal(2, 0.5)
        else:
            sample[i, 9] = np.random.normal(4, 0.5)

    return pd.DataFrame(sample, columns = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'])


def compute_density_part1_ten_medium(x):
    density = scipy.stats.norm(0, 1).pdf(x.iloc[0])
    density *= 0.25 * scipy.stats.norm(-2, 1).pdf(x.iloc[1]) + 0.25 * scipy.stats.norm(2, 1).pdf(x.iloc[1]) + 0.5 * scipy.stats.norm(0, 1).pdf(x.iloc[1])
    density *= scipy.stats.norm(5 - x.iloc[1]**2, 1).pdf(x.iloc[2])
    density *= scipy.stats.norm(2 + 0.5*x.iloc[0], 0.5).pdf(x.iloc[3])
    density *= scipy.stats.norm(2 - 0.5*x.iloc[0], 0.5).pdf(x.iloc[4])
    return density

def compute_density_part2_ten_medium(x):
    weights_sum = abs(x.iloc[0] - 1) + abs(x.iloc[1]) + abs(x.iloc[4] - 0.5)
    density = abs(x.iloc[0] - 1)/weights_sum * scipy.stats.norm(-2, 0.5).pdf(x.iloc[5]) + abs(x.iloc[1])/weights_sum * scipy.stats.norm(2, 0.5).pdf(x.iloc[5]) + abs(x.iloc[4] - 0.5)/weights_sum * scipy.stats.norm(0, 0.5).pdf(x.iloc[5])
    return density

def compute_density_part3_ten_medium(x):
    weights_sum = abs(x.iloc[2]) + abs(x.iloc[3])
    density = abs(x.iloc[2])/weights_sum * scipy.stats.norm(-2, 1).pdf(x.iloc[7]) + abs(x.iloc[3])/weights_sum * scipy.stats.norm(2, 1).pdf(x.iloc[7])
    return density

def compute_density_part4_ten_medium(x):
    weights_sum = abs(x.iloc[1]) + abs(x.iloc[2]) + abs(x.iloc[5]) + abs(x.iloc[7])
    density = abs(x.iloc[1])/weights_sum * scipy.stats.norm(-4, 0.5).pdf(x.iloc[6]) + abs(x.iloc[2])/weights_sum * scipy.stats.norm(-2, 0.5).pdf(x.iloc[6]) + abs(x.iloc[5])/weights_sum * scipy.stats.norm(2, 0.5).pdf(x.iloc[6]) + abs(x.iloc[7])/weights_sum * scipy.stats.norm(4, 0.5).pdf(x.iloc[6])
    return density

def compute_density_part5_ten_medium(x):
    density = scipy.stats.norm(x.iloc[2], 1).pdf(x.iloc[8])
    return density

def compute_density_part6_ten_medium(x):
    weights_sum = abs(x.iloc[4]) + abs(x.iloc[5]) + abs(x.iloc[6]) + abs(x.iloc[7]) + abs(x.iloc[8])
    density = abs(x.iloc[4])/weights_sum * scipy.stats.norm(-4, 0.5).pdf(x.iloc[9]) + abs(x.iloc[5])/weights_sum * scipy.stats.norm(-2, 0.5).pdf(x.iloc[9]) + abs(x.iloc[6])/weights_sum * scipy.stats.norm(0, 0.5).pdf(x.iloc[9]) + abs(x.iloc[7])/weights_sum * scipy.stats.norm(2, 0.5).pdf(x.iloc[9]) + abs(x.iloc[8])/weights_sum * scipy.stats.norm(4, 0.5).pdf(x.iloc[9])
    return density

def log_density_ten_medium(x):
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(compute_density_part1_ten_medium, x),
            executor.submit(compute_density_part2_ten_medium, x),
            executor.submit(compute_density_part3_ten_medium, x),
            executor.submit(compute_density_part4_ten_medium, x),
            executor.submit(compute_density_part5_ten_medium, x),
            executor.submit(compute_density_part6_ten_medium, x)
        ]
        results = [future.result() for future in futures]

    density = results[0]
    density *= results[1]
    density *= results[2]
    density *= results[3]
    density *= results[4]
    density *= results[5]

    if density <= 2.22 ** -308:
        density = 2.22 ** -308
    return math.log(density)



#Rough density
def sampling_ten_rough(seed, N = 100):
    np.random.seed(seed)
    sample = np.zeros((N, 10))

    for i in range(0, N):
        sample[i, 0] = np.random.normal(0, 1)
        
        u = np.random.uniform(size=1)
        if u <= 0.25:
            sample[i, 1] = np.random.normal(0, 1)
        elif u <= 0.5:
            sample[i, 1] = np.random.normal(-2, 1)
        elif u <= 0.75:
            sample[i, 1] = np.random.normal(2, 1)
        else:  
            sample[i, 1] = np.random.normal(5, 1)

        u = np.random.uniform(size=1)
        if u <= 0.25:
            sample[i, 2] = np.random.normal(5 - sample[i, 1]**2, 1)
        elif u <= 0.5:
            sample[i, 2] = np.random.normal(5 + sample[i, 1]**2, 1)
        else:
            sample[i, 2] = np.random.normal(5 + sample[i, 1]**2/100, 0.5)

        sample[i, 3] = np.random.normal(2 + 0.5*sample[i, 0], 0.5)

        sample[i, 4] = np.random.normal(2 - 0.5*sample[i, 0], 0.5)


        weights_sum = abs(sample[i, 0] - 1) + abs(sample[i, 1]) + abs(sample[i, 4] - 0.5) + 5
        u = np.random.uniform(size=1)
        if u <= abs(sample[i, 0] - 1)/weights_sum:
            sample[i, 5] = np.random.normal(-2, 0.5)
        elif u <= (abs(sample[i, 0] - 1) + abs(sample[i, 1]))/weights_sum:
            sample[i, 5] = np.random.normal(2, 0.5)
        elif u <= (abs(sample[i, 0] - 1) + abs(sample[i, 1]) + abs(sample[i, 4] - 0.5))/weights_sum:
            sample[i, 5] = np.random.normal(0, 0.5)
        else:
            sample[i, 5] = sample[i, 0] + sample[i, 1] + sample[i, 4] + np.random.normal(0, 0.25)

        weights_sum = abs(sample[i, 2]) + abs(sample[i, 3]) + abs(sample[i, 2]*sample[i, 3])
        u = np.random.uniform(size=1)
        if u <= abs(sample[i, 2])/weights_sum:
            sample[i, 7] = np.random.normal(4, 1)
        elif u <= (abs(sample[i, 2]) + abs(sample[i, 3]))/weights_sum:
            sample[i, 7] = np.random.normal(-4, 1)
        else:
            sample[i, 7] = sample[i, 2]*sample[i, 3] + np.random.normal(0, 0.25)

        weights_sum = abs(sample[i, 1]) + abs(sample[i, 2]) + abs(sample[i, 5]) + abs(sample[i, 7])
        u = np.random.uniform(0, 1)
        if u <= abs(sample[i, 1]) / weights_sum:
            sample[i, 6] = sample[i, 1]**3 + np.random.normal(0, 0.5)
        elif u <= (abs(sample[i, 1]) + abs(sample[i, 2])) / weights_sum:
            sample[i, 6] = sample[i, 2]**2 + np.random.normal(0, 0.5)
        elif u <= (abs(sample[i, 1]) + abs(sample[i, 2]) + abs(sample[i, 5])) / weights_sum:
            sample[i, 6] = sample[i, 5]**2 + np.random.normal(0, 0.5)
        else:
            sample[i, 6] = -2 * sample[i, 5] * sample[i, 7] + np.random.normal(0, 0.5)

        
        sample[i, 8] = np.random.normal(sample[i, 2], 1)

        weights_sum = abs(sample[i, 4]) + abs(sample[i, 5]) + abs(sample[i, 6]) + abs(sample[i, 7]) + abs(sample[i, 8]) + 5
        u = np.random.uniform(size=1)
        if u <= abs(sample[i, 4])/weights_sum:
            sample[i, 9] = sample[i, 4]*sample[i, 5] + np.random.normal(0, 0.5)
        elif u <= (abs(sample[i, 4]) + abs(sample[i, 5]))/weights_sum:
            sample[i, 9] = sample[i, 5]**2 + np.random.normal(0, 0.5)
        elif u <= (abs(sample[i, 4]) + abs(sample[i, 5]) + abs(sample[i, 6]))/weights_sum:
            sample[i, 9] = -(1/(1 + math.exp(-1 * sample[i, 6]/100)) + 1/(1 + math.exp(-1 * sample[i, 5]/100))) + np.random.normal(0, 0.5)
        elif u <= (abs(sample[i, 4]) + abs(sample[i, 5]) + abs(sample[i, 6]) + abs(sample[i, 7]))/weights_sum:
            sample[i, 9] = -sample[i,7]**2 + np.random.normal(0, 0.5)
        elif u <= (abs(sample[i, 4]) + abs(sample[i, 5]) + abs(sample[i, 6]) + abs(sample[i, 7]) + abs(sample[i, 8]))/weights_sum:
            sample[i, 9] = 1/(1 + math.exp(-1 * sample[i, 8])) + np.random.normal(0, 0.5)
        else:
            sample[i, 9] = np.random.normal(weights_sum/100, 0.25)

    return pd.DataFrame(sample, columns = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'])


def compute_density_part1_ten_rough(x):
    density = scipy.stats.norm(0, 1).pdf(x.iloc[0])
    density *= 0.25 * scipy.stats.norm(0, 1).pdf(x.iloc[1]) + 0.25 * scipy.stats.norm(-2, 1).pdf(x.iloc[1]) + 0.25 * scipy.stats.norm(2, 1).pdf(x.iloc[1]) + 0.25 * scipy.stats.norm(5, 1).pdf(x.iloc[1])
    density *= 0.25 * scipy.stats.norm(5 - x.iloc[1]**2, 1).pdf(x.iloc[2]) + 0.25 * scipy.stats.norm(5 + x.iloc[1]**2, 1).pdf(x.iloc[2]) + 0.5 * scipy.stats.norm(5 + x.iloc[1]**2/100, 0.5).pdf(x.iloc[2])
    density *= scipy.stats.norm(2 + 0.5*x.iloc[0], 0.5).pdf(x.iloc[3])
    density *= scipy.stats.norm(2 - 0.5*x.iloc[0], 0.5).pdf(x.iloc[4])
    return density

def compute_density_part2_ten_rough(x):
    weights_sum = abs(x.iloc[0] - 1) + abs(x.iloc[1]) + abs(x.iloc[4] - 0.5) + 5
    density = abs(x.iloc[0] - 1)/weights_sum * scipy.stats.norm(-2, 0.5).pdf(x.iloc[5]) + abs(x.iloc[1])/weights_sum * scipy.stats.norm(2, 0.5).pdf(x.iloc[5]) + abs(x.iloc[4] - 0.5)/weights_sum * scipy.stats.norm(0, 0.5).pdf(x.iloc[5]) + 5/weights_sum * scipy.stats.norm(x.iloc[0] + x.iloc[1] + x.iloc[4], 0.25).pdf(x.iloc[5])
    
    return density

def compute_density_part3_ten_rough(x):
    weights_sum = abs(x.iloc[2]) + abs(x.iloc[3]) + abs(x.iloc[2]*x.iloc[3])
    density = abs(x.iloc[2])/weights_sum * scipy.stats.norm(4, 1).pdf(x.iloc[7]) + abs(x.iloc[3])/weights_sum * scipy.stats.norm(-4, 1).pdf(x.iloc[7]) + abs(x.iloc[2]*x.iloc[3])/weights_sum * scipy.stats.norm(x.iloc[2]*x.iloc[3], 0.25).pdf(x.iloc[7])

    return density

def compute_density_part4_ten_rough(x):
    weights_sum = abs(x.iloc[1]) + abs(x.iloc[2]) + abs(x.iloc[5]) + abs(x.iloc[7])
    density = abs(x.iloc[1])/weights_sum * scipy.stats.norm(x.iloc[1]**3, 0.5).pdf(x.iloc[6]) + abs(x.iloc[2])/weights_sum * scipy.stats.norm(x.iloc[2]**2, 0.5).pdf(x.iloc[6]) + abs(x.iloc[5])/weights_sum * scipy.stats.norm(x.iloc[5]**2, 0.5).pdf(x.iloc[6]) + abs(x.iloc[7])/weights_sum * scipy.stats.norm(-2 * x.iloc[7] * x.iloc[5], 0.5).pdf(x.iloc[6])
    
    return density

def compute_density_part5_ten_rough(x):
    density = scipy.stats.norm(abs(x.iloc[2]), 1).pdf(x.iloc[8])
    return density

def compute_density_part6_ten_rough(x):
    weights_sum = abs(x.iloc[4]) + abs(x.iloc[5]) + abs(x.iloc[6]) + abs(x.iloc[7]) + abs(x.iloc[8]) + 5
    density = abs(x.iloc[4])/weights_sum * scipy.stats.norm(x.iloc[4]*x.iloc[5], 0.5).pdf(x.iloc[9]) + abs(x.iloc[5])/weights_sum * scipy.stats.norm(x.iloc[5]**2, 0.5).pdf(x.iloc[9]) + abs(x.iloc[6])/weights_sum * scipy.stats.norm(-(1/(1 + math.exp(-1 * x.iloc[6]/100)) + 1/(1 + math.exp(-1 * x.iloc[5]/100))), 0.5).pdf(x.iloc[9]) + abs(x.iloc[7])/weights_sum * scipy.stats.norm(-x.iloc[7]**2, 0.5).pdf(x.iloc[9]) + abs(x.iloc[8])/weights_sum * scipy.stats.norm(1/(1 + math.exp(-1 * x.iloc[8])), 0.5).pdf(x.iloc[9]) + 5/weights_sum * scipy.stats.norm(weights_sum/100, 0.25).pdf(x.iloc[9])
    return density

def log_density_ten_rough(x):
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(compute_density_part1_ten_rough, x),
            executor.submit(compute_density_part2_ten_rough, x),
            executor.submit(compute_density_part3_ten_rough, x),
            executor.submit(compute_density_part4_ten_rough, x),
            executor.submit(compute_density_part5_ten_rough, x),
            executor.submit(compute_density_part6_ten_rough, x)
        ]
        results = [future.result() for future in futures]

    density = results[0]
    density *= results[1]
    density *= results[2]
    density *= results[3]
    density *= results[4]
    density *= results[5]

    if density <= 2.22 ** -308:
        density = 2.22 ** -308
    return math.log(density)


#5 nodes

#Smooth density 
def sampling_five_smooth(seed, N = 100):
    np.random.seed(seed)
    u = np.random.uniform(size=N)
    sample = np.zeros((N, 5))
    for i in range(0, N):
        sample[i, 0] = np.random.normal(0, 1)
        if u[i] <= 0.5:
            sample[i, 1] = np.random.normal(-2, 2)
        else:
            sample[i, 1] = np.random.normal(2, 2)
        sample[i, 2] = sample[i, 0]*sample[i, 1] + np.random.normal(0, 1)
        sample[i, 3] = np.random.normal(10 + 0.8*sample[i, 2], 0.5)
        sample[i, 4] = 1/(1 + math.exp(-1 * sample[i, 3])) + np.random.normal(0, 0.5)
    return pd.DataFrame(sample, columns = ['A', 'B', 'C', 'D', 'E'])

def compute_density_part1_five_smooth(x):
    return scipy.stats.norm().pdf(x.iloc[0])

def compute_density_part2_five_smooth(x):
    return 0.5 * scipy.stats.norm(-2, 2).pdf(x.iloc[1]) + 0.5 * scipy.stats.norm(2, 2).pdf(x.iloc[1])

def compute_density_part3_five_smooth(x):
    return scipy.stats.norm(x.iloc[0] * x.iloc[1], 1).pdf(x.iloc[2])

def compute_density_part4_five_smooth(x):
    return scipy.stats.norm(10 + 0.8 * x.iloc[2], 0.5).pdf(x.iloc[3])

def compute_density_part5_five_smooth(x):
    return scipy.stats.norm(1 / (1 + math.exp(-1 * x.iloc[3])), 0.5).pdf(x.iloc[4])

def log_density_five_smooth(x):
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(compute_density_part1_five_smooth, x),
            executor.submit(compute_density_part2_five_smooth, x),
            executor.submit(compute_density_part3_five_smooth, x),
            executor.submit(compute_density_part4_five_smooth, x),
            executor.submit(compute_density_part5_five_smooth, x)
        ]
        results = [future.result() for future in futures]

    density = results[0]
    density *= results[1]
    density *= results[2]
    density *= results[3]
    density *= results[4]

    if density <= 2.22 ** -308:
        density = 2.22 ** -308

    return math.log(density)




#Medium density
def sampling_five_medium(seed, N = 100):
    np.random.seed(seed)
    sample = np.zeros((N, 5))

    for i in range(0, N):
        sample[i, 0] = np.random.normal(0, 3)
        u = np.random.uniform(size=1)
        if u <= 0.25:
            sample[i, 1] = np.random.normal(-8, 1)
        elif u <= 0.5:
            sample[i, 1] = np.random.normal(8, 1)
        elif u <= 0.75:
            sample[i, 1] = np.random.normal(-4, 0.5)
        else:
            sample[i, 1] = np.random.normal(4, 0.5)

        weights_sum = sample[i,0]**2 + sample[i,1]**2 + abs(2*sample[i,0]*sample[i,1])
        u = np.random.uniform(size=1)
        if u <= sample[i,0]**2/weights_sum:
            sample[i, 2] = -0.5 * sample[i, 0] + np.random.normal(0 , 1)

        elif u <= (sample[i,0]**2 + sample[i,1]**2)/weights_sum:
            sample[i, 2] = 0.5 * sample[i, 1] + np.random.normal(0, 1)

        else:
            sample[i, 2] = np.random.normal(0, 1)

        sample[i, 3] = np.random.normal(0.5*sample[i, 2], 0.5)
        
        u = np.random.uniform(size=1)
        if u <= 1/(1 + math.exp(-1 * sample[i, 3]/3)):
            sample[i, 4] = np.random.normal(-2, 0.5)
        else:
            sample[i, 4] = np.random.normal(2, 0.5)

    return pd.DataFrame(sample, columns = ['A', 'B', 'C', 'D', 'E'])

def compute_density_part1_five_medium(x):
    return scipy.stats.norm(0, 3).pdf(x.iloc[0])

def compute_density_part2_five_medium(x):
    return 0.25 * scipy.stats.norm(-8, 1).pdf(x.iloc[1]) + 0.25 * scipy.stats.norm(8, 1).pdf(x.iloc[1]) + 0.25 * scipy.stats.norm(-4, 0.5).pdf(x.iloc[1]) + 0.25 * scipy.stats.norm(4, 0.5).pdf(x.iloc[1])

def compute_density_part3_five_medium(x):
    weights_sum = x.iloc[0]**2 + x.iloc[1]**2 + abs(2 * x.iloc[0] * x.iloc[1])
    return (scipy.stats.norm(-0.5 * x.iloc[0], 1).pdf(x.iloc[2]) * x.iloc[0]**2 / weights_sum +
            scipy.stats.norm(0.5 * x.iloc[1], 1).pdf(x.iloc[2]) * x.iloc[1]**2 / weights_sum +
            scipy.stats.norm(0, 1).pdf(x.iloc[2]) * abs(2 * x.iloc[0] * x.iloc[1]) / weights_sum)

def compute_density_part4_five_medium(x):
    return scipy.stats.norm(0.5 * x.iloc[2], 0.5).pdf(x.iloc[3])

def compute_density_part5_five_medium(x):
    return (1 / (1 + math.exp(-1 * x.iloc[3] / 3)) * scipy.stats.norm(-2, 0.5).pdf(x.iloc[4]) +
            (1 - 1 / (1 + math.exp(-1 * x.iloc[3] / 3))) * scipy.stats.norm(2, 0.5).pdf(x.iloc[4]))


def log_density_five_medium(x):
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(compute_density_part1_five_medium, x),
            executor.submit(compute_density_part2_five_medium, x),
            executor.submit(compute_density_part3_five_medium, x),
            executor.submit(compute_density_part4_five_medium, x),
            executor.submit(compute_density_part5_five_medium, x)
        ]
        results = [future.result() for future in futures]

    density = results[0]
    density *= results[1]
    density *= results[2]
    density *= results[3]
    density *= results[4]

    if density <= 2.22 ** -308:
        density = 2.22 ** -308

    return math.log(density)



#Rough density
def sampling_five_rough(seed, N = 100):
    np.random.seed(seed)
    sample = np.zeros((N, 5))

    for i in range(0, N):
        sample[i, 0] = np.random.normal(0, 3)
        u = np.random.uniform(size=1)
        if u <= 0.2:
            sample[i, 1] = np.random.normal(-8, 1)
        elif u <= 0.4:
            sample[i, 1] = np.random.normal(8, 1)
        elif u <= 0.6:
            sample[i, 1] = np.random.normal(-4, 0.5)
        elif u <= 0.8:
            sample[i, 1] = np.random.normal(0, 0.5)
        else:
            sample[i, 1] = np.random.normal(4, 0.5)

        weights_sum = sample[i,0]**2 + sample[i,1]**2 + abs(sample[i,1]) + abs(sample[i,0])
        u = np.random.uniform(size=1)
        if u <= sample[i,0]**2/weights_sum:
            sample[i, 2] = -0.5 * sample[i, 0]**2 + np.random.normal(0 , 1)

        elif u <= (sample[i,0]**2 + sample[i,1]**2)/weights_sum:
            sample[i, 2] = 0.5 * sample[i, 1]**2 + np.random.normal(0, 1)
        elif u <= (sample[i,0]**2 + sample[i,1]**2 + abs(sample[i,0]))/weights_sum:
            sample[i, 2] = 0.5 * sample[i, 0] + np.random.normal(0, 1)

        else:
            sample[i, 2] = -0.5 * sample[i, 1] + np.random.normal(0, 1)

        sample[i, 3] = np.random.normal(0.5*sample[i, 2], 0.5)
        
        u = np.random.uniform(size=1)
        if u <= 1/(1 + math.exp(-1 * sample[i, 3]/3))/2:
            sample[i, 4] = np.random.normal(-2, 0.5)

        elif 1/(1 + math.exp(-1 * sample[i, 3]/3)):
            sample[i, 4] = np.random.normal(0, 0.5)

        else:
            sample[i, 4] = np.random.normal(2, 0.5)

    return pd.DataFrame(sample, columns = ['A', 'B', 'C', 'D', 'E'])

def compute_density_part1_five_rough(x):
    return scipy.stats.norm(0, 3).pdf(x.iloc[0])

def compute_density_part2_five_rough(x):
    return 0.2 * scipy.stats.norm(-8, 1).pdf(x.iloc[1]) + 0.2 * scipy.stats.norm(8, 1).pdf(x.iloc[1]) + 0.2 * scipy.stats.norm(-4, 0.5).pdf(x.iloc[1]) + 0.2 * scipy.stats.norm(0, 0.5).pdf(x.iloc[1]) + 0.2 * scipy.stats.norm(4, 0.5).pdf(x.iloc[1])

def compute_density_part3_five_rough(x):
    weights_sum = x.iloc[0]**2 + x.iloc[1]**2 + abs(x.iloc[1]) + abs(x.iloc[0])
    return (scipy.stats.norm(-0.5 * x.iloc[0]**2, 1).pdf(x.iloc[2]) * x.iloc[0]**2 / weights_sum +
            scipy.stats.norm(0.5 * x.iloc[1]**2, 1).pdf(x.iloc[2]) * x.iloc[1]**2 / weights_sum +
            scipy.stats.norm(0.5 * x.iloc[0], 1).pdf(x.iloc[2]) * abs(x.iloc[0]) / weights_sum +
            scipy.stats.norm(-0.5 * x.iloc[1], 1).pdf(x.iloc[2]) * abs(x.iloc[1]) / weights_sum)

def compute_density_part4_five_rough(x):
    return scipy.stats.norm(0.5 * x.iloc[2], 0.5).pdf(x.iloc[3])

def compute_density_part5_five_rough(x):
    return 1 / (1 + math.exp(-1 * x.iloc[3] / 3))/2 * scipy.stats.norm(-2, 0.5).pdf(x.iloc[4]) + 1 / (1 + math.exp(-1 * x.iloc[3] / 3))/2 * scipy.stats.norm(0, 0.5).pdf(x.iloc[4]) + (1 - 1 / (1 + math.exp(-1 * x.iloc[3] / 3))) * scipy.stats.norm(2, 0.5).pdf(x.iloc[4])

def log_density_five_rough(x):
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(compute_density_part1_five_rough, x),
            executor.submit(compute_density_part2_five_rough, x),
            executor.submit(compute_density_part3_five_rough, x),
            executor.submit(compute_density_part4_five_rough, x),
            executor.submit(compute_density_part5_five_rough, x)
        ]
        results = [future.result() for future in futures]

    density = results[0]
    density *= results[1]
    density *= results[2]
    density *= results[3]
    density *= results[4]

    if density <= 2.22 ** -308:
        density = 2.22 ** -308

    return math.log(density)

