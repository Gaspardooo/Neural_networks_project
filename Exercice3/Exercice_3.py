from PIL import Image
import numpy as np
from matplotlib.pyplot import imshow, get_cmap
import matplotlib.pyplot as plt

# Open the image from the working directory
image = Image.open('gr_cathedrale.png')

# Convert the image into a np.array
X = np.asarray(image)

# Print the information of the data
print("Format : ", X.shape)
print("Nombre de nuances de gris : ", X.max())

# Affiche l'image seule
def affiche_image(image):
    imshow(image,cmap=get_cmap('gray'))
    plt.show()

# Definition d'une fonction qui affiche 2 imges cote a cote
def affiche_deux_images(img1, img2):
  _, axes = plt.subplots(ncols=2)
  axes[0].imshow(img1, cmap=plt.get_cmap('gray'))
  axes[1].imshow(img2, cmap=plt.get_cmap('gray'))
  plt.show()

# Definition d'une fonction qui affiche 3 images cote a cote
def affiche_trois_images(img1, img2, img3):
  _, axes = plt.subplots(ncols=3)
  axes[0].imshow(img1, cmap=plt.get_cmap('gray'))
  axes[1].imshow(img2, cmap=plt.get_cmap('gray'))
  axes[2].imshow(img3, cmap=plt.get_cmap('gray'))
  plt.show()


affiche_image(X)

#%% Exercice 1 : Pooling : Max, Moyen et Median
#%%
"""
Pooling max
"""
def pooling_max(X,ratio_x,ratio_y):
    Dx,Dy=X.shape
    iter_x=int(Dx/ratio_x)
    iter_y=int(Dy/ratio_y)
    Y=[]
    for i in range(iter_x):
        for j in range(iter_y):
            Y.append(np.max(X[i*ratio_x:(i+1)*ratio_x,j*ratio_y:(j+1)*ratio_y]))
    return np.reshape(Y,(iter_x,iter_y))
          
#%%
"""
Pooling moyen
"""
def pooling_moy(X,ratio_x,ratio_y):
    Dx,Dy=X.shape
    iter_x=int(Dx/ratio_x)
    iter_y=int(Dy/ratio_y)
    Y=[]
    for i in range(iter_x):
        for j in range(iter_y):
            Y.append(np.mean(X[i*ratio_x:(i+1)*ratio_x,j*ratio_y:(j+1)*ratio_y]))
    return np.reshape(Y,(iter_x,iter_y))

#%%
"""
Pooling median
"""
def pooling_median(X,ratio_x,ratio_y):
    Dx,Dy=X.shape
    iter_x=int(Dx/ratio_x)
    iter_y=int(Dy/ratio_y)
    Y=[]
    for i in range(iter_x):
        for j in range(iter_y):
            L=np.reshape(X[i*ratio_x:(i+1)*ratio_x,j*ratio_y:(j+1)*ratio_y],(ratio_x*ratio_y,1))
            #on trie en ordre croissant
            L=np.sort(L)
        
            #cas impaire
            if len(L)%2==1: 
                Y.append(L[(len(L)//2)])
            #cas paire
            else:
                Y.append(L[int((len(L)/2)-1)])
                
    return np.reshape(Y,(iter_x,iter_y))

#%%
"""
Test du pooling max
"""
X_max=pooling_max(X,40,36)
affiche_image(X_max)
#%%
"""
Test du pooling moyen
"""
X_moy=pooling_moy(X,40,36)
affiche_image(X_moy)
#%%
"""
Test du pooling médian 
"""
X_median=pooling_median(X,40,36)
affiche_image(X_median)
#%%
"""
Affichage des trois pooling
"""
affiche_trois_images(X_max,X_moy,X_median)
#%% Exercice 2 : Convolution
#%%
"""
Fonction de convolution 1D
"""

def convolution1D(X,F):
    N=len(X)
    H=len(F)
    Z=[]
    
    for i in range(N-H+1):
        z=0
        for h in range(H):
            z+=X[i+H-(h+1)]*F[h]
        Z.append(z)
        
    return Z
        
#%%
"""
Fonction de cross correlation
"""

def cross_correlation1D(X,F):
    N=len(X)
    H=len(F)
    Z=[]
    
    for i in range(N-H+1):
        z=0
        for h in range(H):
            z+=X[i+h]*F[h]
        Z.append(z)
        
    return Z
    
#%%
"""
Definitions des donnees
"""
X_1 = [80,0,0,0,0,0,80]
X_2 = [60,20,10,0,10,20,60]
X_3 = [10,20,30,40,60,70,80]
"""
# Definition des filtres
"""
F_1 = [1,2,1]
F_1_norm = [0.25,0.5,0.25]
F_2 = [-1,2,-1]
F_3 = [0,1,2]
F_3_inv = [2,1,0]
#%%
"""
Ces lignes permettent de tester les fonctions de convolutions et cross_correlation
"""
#%%
"""
Convolution avec F_1
"""

print("Convolution avec F_1 = [1,2,1] et F_1_norm = [0.25,0.5,0.25] :")
print('-------------------------')
print("Convolution X_1*F_1 : ", convolution1D(X_1, F_1)) #[80, 0, 0, 0, 80]
print('-------------------------')
print("Convolution X_1*F_1_norm : ", convolution1D(X_1, F_1_norm)) # [20.0, 0.0, 0.0, 0.0, 20.0]
print('-------------------------')
print("Convolution X_2*F_1 : ", convolution1D(X_2, F_1)) #[110, 40, 20, 40, 110]
print('-------------------------')
print("Convolution X_2*F_1_norm : ", convolution1D(X_2, F_1_norm)) #[27.5, 10.0, 5.0, 10.0, 27.5]
print('-------------------------')
print("Convolution X_3*F_1 : ", convolution1D(X_3, F_1)) #[80, 120, 170, 230, 280]
print('-------------------------')
print("Convolution X_3*F_1_norm : ", convolution1D(X_3, F_1_norm),'\n') #[20.0, 30.0, 42.5, 57.5, 70.0]

#%%Convolution avec F_2
print("Convolution avec F_2 = [-1,2,-1]") #[-1,2,-1]
print('-------------------------')
print("Convolution X_1*F_2 : ", convolution1D(X_1, F_2)) #[-80, 0, 0, 0, -80]
print('-------------------------')
print("Convolution X_2*F_2 : ", convolution1D(X_2, F_2)) #[-30, 0, -20, 0, -30]
print('-------------------------')
print("Convolution X_3*F_2 : ", convolution1D(X_3, F_2),'\n') #[0, 0, -10, 10, 0] 

#%%Convolution avec F_3
print("Convolution avec F_3 = [0,1,2]")
print('-------------------------')
print("Convolution X_1*F_3 : ", convolution1D(X_1, F_3)) #[160, 0, 0, 0, 0]
print('-------------------------')
print("Convolution X_2*F_3 : ", convolution1D(X_2, F_3)) #[140, 50, 20, 10, 40]
print('-------------------------')
print("Convolution X_3*F_3 : ", convolution1D(X_3, F_3)) #[40, 70, 100, 140, 190]
print('-------------------------')
print("Convolution X_3*F_3_inv : ", convolution1D(X_3, F_3_inv),'\n') #[80, 110, 160, 200, 230]

#%% Comparaison entre convolution et cross_correlation
print("Comparaison entre convolution et convolution sur filtres inverses")
print('-------------------------')
print("Convolution X_2*F_3 : ", convolution1D(X_2, F_3)) #[140, 50, 20, 10, 40]
print('-------------------------')
print("Convolution X_2*F_3_inv : ", cross_correlation1D(X_2, F_3_inv)) #[140, 50, 20, 10, 40]

#%% Exercice 2 : Padding
#%%
"""
Fonction de convolution 1D padding 
"""
def convolution1D_padding(X,F):
    N=len(X)
    H=len(F)
    Z=[]
    
    for i in range(N):
        z=0
        for h in range(H):
            
            if (i+(H-1)-h-int(H/2)) in range(N):
                z+=X[i+(H-1)-h-int(H/2)]*F[h]
            #quand on a dépassé la fenêtre
            else:
                pass
            
        Z.append(z)
        
    return Z
    

#%%
"""
Test de convolution1D_padding
"""
F_1 = [1,2,1]
X_1 = [80,0,0,0,0,0,80]
print("Convolution X_1*F_1 : ", convolution1D_padding(X_1, F_1)) #[160, 80, 0, 0, 0, 80, 160]



#%% Exercice 2 : Stride
#%%
"""
Fonction de convolution 1D stride 
"""
def convolution1D_stride(X,F,k):
    N=len(X)
    H=len(F)
    Z=[]
    
    for i in range(int((N-H)/k)+1):
        z=0
        for h in range(H):
            z+=X[i*k+(H-1)-h]*F[h]
        Z.append(z)
        
    return Z
    

#%% 
"""
Test de convolution1D_stride
"""
F_1 = [1,2,1]
X_1 = [80,0,0,10,0,0,1,0,0,10,0,0,80]
print("Convolution X_1*F_1 : ", convolution1D_stride(X_1, F_1,2)) #[80, 20, 1, 1, 20]


#%%
"""
Fonction de cross correlation 2D
"""
def cross_correlation2D(X,F):
    Dx,Dy=X.shape
    Hx,Hy=F.shape
    Z=np.ones((Dx-Hx+1,Dy-Hy+1))

    for i in range(Dx-Hx+1):
        for j in range(Dy-Hy+1):
            
            z=0
            for k in range(Hx):
                for e in range(Hy):
                    z+=X[i+k][j+e]*F[k][e]
            Z[i][j]=z
        
    return Z

#%% 
"""
Fonction qui applique le filtre F à une image X et les affiches
"""

def applique_filtre(X, F):
    X_filtre=cross_correlation2D(X, F)
    affiche_deux_images(X,X_filtre)
            
        
#%% Filtres à tester sur l'image X_pool qui est obtenue par pooling sur l'image

s = 5
filtre_1 = np.ones((s,s))/100

filtre_2 = np.array([[0.0625, 0.125, 0.0625],
                     [0.125, 0.25, 0.125],
                     [0.0625, 0.125, 0.0625]])

filtre_3 = np.array([[-1, -2, -1],
                     [0, 0, 0],
                     [1, 2, 1]])

filtre_4 = np.array([[2, 0, -2],
                     [4, 0, -4],
                     [2, 0, -2]])

filtre_5 = np.array([[0, 0, 0],
                    [-1, 1, 0],
                    [0, 0, 0]])

# Faire varier la valeur centrale entre 0 et -200
filtre_5 = np.array([[0, 1, 0],
                     [1, -200, 1],
                     [0, 1, 0]])

filtre_6 = np.array([[1, 1, 1],
                     [1, -200, 1],
                     [1, 1, 1]])


# Faire varier la valeur centrale entre 0 et 200
filtre_7 = np.array([[0, -1, 0],
                     [-1, 10, -1],
                     [0, -1, 0]])

filtre_8 = np.array([[-1, -1, -1],
                     [-1, 10, -1],
                     [-1, -1, -1]])


filtre_9 = np.array([[0, 0, -1, 0, 0],
                     [0, 0, -1, 0, 0],
                     [-1, -1, 10, -1, -1],
                     [0, 0, -1, 0, 0],
                     [0, 0, -1, 0, 0]])

#%% 
"""
Test des filtres
"""
X_pool=pooling_moy(X,40,36)
#X_pool=pooling_median(X,40,36)
#X_pool=pooling_max(X,40,36)
#%%
""" 
Filtre1
"""
applique_filtre(X_pool, filtre_1)
#%% 
"""
Filtre2
"""
applique_filtre(X_pool, filtre_2)
#%% 
"""
Filtre3
"""
applique_filtre(X_pool, filtre_3)
#%% 
"""
Filtre4
"""
applique_filtre(X_pool, filtre_4)
#%% 
"""
Filtre5
"""
applique_filtre(X_pool, filtre_5)
#%% 
"""
Filtre6
"""
applique_filtre(X_pool, filtre_6)
#%% 
"""
Filtre7
"""
applique_filtre(X_pool, filtre_7)
#%% 
"""
Filtre8
"""
applique_filtre(X_pool, filtre_8)
#%% 
"""
Filtre9
"""
applique_filtre(X_pool, filtre_9)

