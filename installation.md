# Installation of the Modified PyBNesian Package

## Introduction  
The **PyBNesian** package [1] is an open-source Python library for developing and learning Bayesian networks. Its core is implemented in **C++**, using Apache Arrow for interoperability with Python and **OpenCL** to accelerate certain computations, particularly those related to kernel density estimation (KDE). It supports several types of Bayesian networks, including semiparametric Bayesian networks (SPBNs), which combine parametric and non-parametric conditional probability distributions (CPDs).

In our work, **Dirichlet Process Mixtures within Semiparametric Bayesian Networks: A Novel Conditional Density Estimation Approach [2]**, we introduce a DPM-based approach for estimating non-parametric CPDs as an alternative to the original KDE-based implementation. We investigate different variational inference methods to perform inference over the mixture components and their parameters, including:

- **Coordinate Ascent Variational Inference (CAVI)**
- **Gamma-Prior CAVI (GPCAVI)**
- **Memoized CAVI**
 

Through extensive experimentation, we demonstrated the **enhanced ability of SPBNs** to learn both **parameters and structure** using these methods.  

To implement this approach, we modified the original PyBNesian package by introducing the new **DPM-based CPD** and integrating it into SPBN parameter and structure learning. The modified package is included in this repository and is required to reproduce the experiments presented in [2].

The following guide provides **step-by-step instructions** for manually installing this modified version of PyBNesian.  

---

## Prerequisites  
Ensure you have the following dependencies installed:  

- **Python** 3.8, 3.9, or 3.10 (**recommended: Python 3.10**). Usage of **Anaconda** is recommended.  
- **C++17-compatible compiler**  
- **CMake**  
- **Git**  
- **OpenCL drivers**
- **GPU toolkits CUDA (Nvidia), OneApi (Intel)**

The next detailed guide on installing these components is inspired in **[EDAspy installation guide](https://github.com/VicentePerezSoloviev/EDAspy/blob/master/INSTALLATION.md)**. The **EDAspy** package [3] implements an **estimation of distribution algorithm (EDA)** based on **SPBNs** and the **PyBNesian** package. We acknowledge all the members from Computational Intelligence Group (UPM) for further discussions related to the installation procedure guide.

---

## Dependencies Installation
### Windows
Sometimes, in order to reduce possible inconvenient regarding Windows OS,
a Linux sub-system is installed (https://learn.microsoft.com/es-es/windows/wsl/install). Be aware of the dependencies betweem WSL and host OS Windows for this case and Nvidia GPU. Follow [Ubuntu and Linux sub-systems](#Ubuntu-and-linux-sub-systems)
Otherwise, please follow the next steps.
1. Install Anaconda (**recommended, not necessary**)

2. Download Visual Studio 2022 from https://visualstudio.microsoft.com/es/vs/ 
   2.1. Download the requirements for C++
3. Download Visual Studio Build Tools 2022. Open a Windows Shell as administrator and run:

```bash
winget install "Visual Studio Build Tools 2022"
```

4. Download developer tools for GPU. 

   4.1. For Nvidia, download Nvidia Toolkit (https://developer.nvidia.com/cuda-downloads)

   4.2. For Intel, download OneApi (https://www.intel.com/content/www/us/en/developer/tools/oneapi/toolkits.html)

5. Download OpenCL for windows. This guide explains the installation process: https://windowsreport.com/opencl-install-windows-11/
   
   5.1 You may have dependencies issues with Vulkan SDK and 7zip during installation process. We recommend installing previously:
   
      5.1.1 Download [7zip](https://www.7-zip.org/)
   
      5.1.2 Download [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) 

###  Ubuntu and Linux sub-systems
The following commands ensure that the C++ and OpenCL requirements are satisfied. Also developer tools for GPU must be installed previously:
- For Nvidia, download Nvidia Toolkit (https://developer.nvidia.com/cuda-downloads)
- For Intel, download OneApi (https://www.intel.com/content/www/us/en/developer/tools/oneapi/toolkits.html)
We recommend again installing Anaconda.
```bash
sudo apt update
sudo apt upgrade
sudo apt install cmake
sudo apt install g++
sudo apt install opencl-headers 
sudo apt install ocl-icd-opencl-dev
```
Possible  issues:

- Nvidia drivers: be sure to properly install nvidia drivers and cuda toolkits. Dependecies issues may arise, use older cuda versions in this case (sudo apt install nvidia-cuda-toolkit).
- version `GLIBCXX_3.4.32' not found: this error arises due to the usage of older versions inside conda of libstdc++. Please run
```Ànaconda prompt
conda install -c conda-forge libstdcxx-ng=13 -y
conda update libgcc-ng -y
#Check: GLIBCXX_3.4.32 should be given back as output
strings $CONDA_PREFIX/lib/libstdc++.so.6 | grep GLIBCXX_3.4.32

```

## Installation  
Once all prerequisites are installed, we recommend using **[Anaconda](https://www.anaconda.com/download)** and a **virtual environment**. To install the modified package, open a command-line interface: on Windows, use Anaconda Prompt (if using Anaconda) or Command Prompt (cmd); on Linux/macOS, use a Terminal. Then, activate your virtual environment and run the following commands:

```bash
git clone [repository-url]
cd BandwidthSelection
pip install -r requirements.txt
cd mod_PyBNesian
python setup.py install
```
## References
1. Atienza, D., Bielza, C., Larrañaga, P., 2022a. PyBNesian: An extensible Python package for Bayesian networks. Neurocomputing 504, 204–209.
2. Alejandre, V., Larrañaga, & P.Bielza, C. (in submission). Dirichlet Process Mixtures within Semiparametric Bayesian Networks: A Novel Conditional Density Estimation Approach. Knowledge Based-Systems.
3. Soloviev, V. P., Larrañaga, P., & Bielza, C. (2024). EDAspy: An extensible python package for estimation of distribution algorithms. Neurocomputing, 598, 128043.
