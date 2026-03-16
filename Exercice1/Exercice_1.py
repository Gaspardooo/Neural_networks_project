import numpy as np
import matplotlib.pyplot as plt 

#%% Introduction : Lecture des jeux de données fournis 
def readdataset2d(fname):
    with open(fname, "r") as file:
        X, T = [], []
        for l in file:
            x = l.strip().split()
            X.append((float(x[0]), float(x[1])))
            T.append(int(x[2]))
        T = np.reshape(np.array(T), (-1,1)) 
        
    return np.array(X), T

#%% Import du jeu de données d'entrainement
X_train, T_train = readdataset2d("nuage_exercice_1")
N, D = X_train.shape
plt.scatter(X_train[:,0], X_train[:,1], c=T_train, s = 10)
plt.show()
#%% Import du jeu de données de test
X_test, T_test = readdataset2d("nuage_test_exercice_1")
N, D = X_test.shape
plt.scatter(X_test[:,0], X_test[:,1], c=T_test, s = 10)
plt.show()
#%% Question1
#%%
"""
Vous retrouverez ci dessous toutes les fonctions nous servant à créer et entrainner un réseau de neuronnes
à partir d'une liste de dimension D
"""
#%% 
"""
Fonction sigmoide
"""
def sigma(x):
    return 1/(1+np.exp(-x))

#%% 
"""
Fonction de prediction
""" 

def predit_proba(X,W,b):
    return sigma(np.dot(X,W)+b)

#%% 
"""
Fonction de prediction de classe
"""

def predit_classe(Y):
    return np.round(Y)

#%% 
"""
Fonction pour le calcul du taux de précision
"""

def taux_precision(C, T):
    N = len(T)
    return np.sum(np.equal(T, C))*100/N

#%% 
"""
Fonction d'erreur d'entropie
"""
def cross_entropy(Y,T):
    N = len(Y)
    J = 0
    for i in range(N):
        if T[i] == 1:
            if np.log(Y[i]) == 0.0:
                continue
            else :
                J -= np.log(Y[i])
        else :
            if np.log(1-Y[i]) == 0.0:
                continue
            else :
                J -= np.log(1-Y[i])
    return J

#%% 
"""
Initialise les paramètres du réseaux
"""

def creer_parametres(dimension):
    W=[]
    B=[]
    #création des matrice de poids et des biais
    for k in range(len(dimension)-1): 
        W.append(np.random.uniform(-2,2,(dimension[k],dimension[k+1])))
        B.append(np.random.uniform(1))
        
    
    return W,B

#%% 
"""
Fonction pour initialiser le réseaux en créeant les paramètres et calculant les données intermédiares 
"""
def initialise_reseau(X,dimension):
    W,B=creer_parametres(dimension)
    Z=[predit_proba(X, W[0], B[0])]
    for k in range(1,len(W)):
        Z.append(predit_proba(Z[-1], W[k], B[k]))
    Y=Z[-1]
    Z.pop()
    return W,B,Z,Y


#%% 
"""
Fonction pour la mise à jour des paramètres et des biais 
"""
def updateWB(W,B,X,Z,Y,T,lr):
    #on applique la formule du cours en faisant les calculs de droite à gauche 
    delta=Y-T
    for k in range(len(W)-1,0,-1):
        W[k][:]-=lr*np.dot(np.transpose(Z[k-1]),delta)
        B[k]-=lr*delta.sum()
        delta=np.dot(delta,np.transpose(W[k]))*Z[k-1]*(1-Z[k-1])
        
    W[0][:]-=lr*np.dot(np.transpose(X),delta)
    B[0]-=lr*delta.sum()
    
    
    
#%% 
"""
Mise a jour de Y et Z
"""
def updateYZ(X,Y,Z,W,B):
    #calcul de gauche à droite
    Z[0][:]=predit_proba(X, W[0], B[0])
    for k in range(1,len(W)-1):
        Z[k][:]=predit_proba(Z[k-1], W[k], B[k])
    Y[:]=predit_proba(Z[-1], W[-1], B[-1])
    
        
#%% 
"""
Fonction pour entrainner le réseau avec lr fixe 
le mode quiet permet d'afficher ou non l'erreur au cours de l'execution
"""
def training(X,T,dimension,lr,nb_iter,int_affiche,quiet=False):
    print("Initialisation ...")
    W,B,Z,Y=initialise_reseau(X,dimension)
    suite_erreur = [cross_entropy(Y,T)]
    print("Entrainement ...")
    for i in range(nb_iter):
        #pour suivre l'avancement de l'entrainement 
        if i % (nb_iter // 10) == 0:
            print(f"{(i / nb_iter) * 100:.0f} % de l'entraînement effectué")
        updateWB(W,B,X,Z,Y,T,lr)
        updateYZ(X,Y,Z,W,B)
        if i % int_affiche == 0:
            erreur_iter = cross_entropy(Y, T)
            suite_erreur.append(erreur_iter)
            if not quiet:
                print("Erreur cross_entropy a l'iteration ", i+1 ," : " , erreur_iter)
            
    return suite_erreur,W,B

#%%
"""
Fonction optimale pour entrainner le réseau avec lr qui varie au cours de l'entrainement 
le mode quiet permet d'afficher ou non l'erreur au cours de l'execution
"""
def training_opt(X,T,dimension,lr,nb_iter,int_affiche,quiet=False):
    print("Initialisation ...")
    W,B,Z,Y=initialise_reseau(X,dimension)
    suite_erreur = [cross_entropy(Y,T)]
    print("Entrainement ...")
    for i in range(nb_iter):
        updateWB(W,B,X,Z,Y,T,lr)
        updateYZ(X,Y,Z,W,B)
        if i % int_affiche == 0:
            if i % (nb_iter // 10) == 0:
                print(f"{(i / nb_iter) * 100:.0f} % de l'entraînement effectué")
            erreur_iter = cross_entropy(Y, T)
            suite_erreur.append(erreur_iter)
            if not quiet:
                print("Erreur cross_entropy a l'iteration ", i+1 ," : " , erreur_iter)
        #si l'erreur se met à osciller on réduit le lr
        if suite_erreur[-1] - 5 > suite_erreur[-2] :
            lr = lr*0.999
                
    return suite_erreur,W,B

#%% Question 2
#%%
D1=[2, 3, 3, 3, 1]
D2=[2, 7, 7, 7, 1]
D3=[2, 15, 15, 1]
D4=[2, 3, 15, 15, 1]
D5=[2, 15, 15, 3, 1]
D6=[2, 40, 1]
D7=[2, 20, 20, 1]
D8=[2,5,4,4,4,4,1]

#%%
"""
Fonction pour determiner le nombre de scalaire (on ne compte pas les biais dans cette fonctions)
"""
def calcul_nombre_scalaires(dimension):
    nb_scalaires=0
    for k in range(len(dimension)-1):
        nb_scalaires+=dimension[k]*dimension[k+1]
    return nb_scalaires

#%%
"""
Calcul du nombre de scalaires
""" 

print("pour la liste "+str(D1)+" il a "+str(calcul_nombre_scalaires(D1))+" scalaires")
print("pour la liste "+str(D2)+" il a "+str(calcul_nombre_scalaires(D2))+" scalaires")
print("pour la liste "+str(D3)+" il a "+str(calcul_nombre_scalaires(D3))+" scalaires")
print("pour la liste "+str(D4)+" il a "+str(calcul_nombre_scalaires(D4))+" scalaires")
print("pour la liste "+str(D5)+" il a "+str(calcul_nombre_scalaires(D5))+" scalaires")
print("pour la liste "+str(D6)+" il a "+str(calcul_nombre_scalaires(D6))+" scalaires")
print("pour la liste "+str(D7)+" il a "+str(calcul_nombre_scalaires(D7))+" scalaires")
print("pour la liste "+str(D8)+" il a "+str(calcul_nombre_scalaires(D8))+" scalaires")

#%% Question3
#%%
"""
Fonction calculant le taux de précision du réseaux à partir de ses paramètres optimisés
"""
def mesure_performance(X,T,W,B):
    #on calcul la prédiction Y
    Z=predit_proba(X, W[0], B[0])
    for k in range(1,len(W)):
        Z=predit_proba(Z, W[k], B[k])
    #on extrait les classe de Y et on compare   
    C=predit_classe(Z)
    print("Taux de précison final : "+str(taux_precision(C, T))+" % ")
    return taux_precision(C, T)

#%% 
"""
Fonction qui affiche de l'evolution de l'entropie au cours des itérations
"""

def affiche_erreur(suite_erreur,D=""):
    plt.plot(suite_erreur,label=("réseaux "+str(D)))
    plt.title("Evolution de l'erreur d'entropie au cours de l'entrainement")
    plt.xlabel("Nombre d'itération (en centaine d'itération)")
    plt.ylabel("Erreur d'entropie")
    plt.legend()
    plt.show()
    
#%% 
"""
Fonction qui affiche la prédiction du réseau
"""

def affiche_prediction(X,W,B,D=""):
    Z=predit_proba(X, W[0], B[0])
    for k in range(1,len(W)):
        Z=predit_proba(Z, W[k], B[k])
    C=predit_classe(Z)
    plt.scatter(X[:,0], X[:,1], c=C, s = 10)
    plt.title("prédiction du réseau"+str(D))
    plt.show()
    
#%%
"""
Cellule pour entrainer avec le lr fixe et visualiser les prédictions des réseaux 
"""
#%% reseau 1
suite_erreur,W,B=training(X_train, T_train, D1, lr=0.001, nb_iter=80000, int_affiche=100,quiet=True)
mesure_performance(X_test, T_test, W, B)
affiche_erreur(suite_erreur,D1)
affiche_prediction(X_test, W, B,D1)
#%% reseau 2
suite_erreur,W,B=training(X_train, T_train, D2, lr=0.0006, nb_iter=30000, int_affiche=100,quiet=True)
mesure_performance(X_test, T_test, W, B)
affiche_erreur(suite_erreur,D2)
affiche_prediction(X_test, W, B,D2)
#%% reseau 3
suite_erreur,W,B=training(X_train, T_train, D3, lr=0.0006, nb_iter=30000, int_affiche=100,quiet=True)
mesure_performance(X_test, T_test, W, B)
affiche_erreur(suite_erreur,D3)
affiche_prediction(X_test, W, B,D3)
#%% reseau 4
suite_erreur,W,B=training(X_train, T_train, D4, lr= 0.0006, nb_iter=30000, int_affiche=100,quiet=True)
mesure_performance(X_test, T_test, W, B)
affiche_erreur(suite_erreur,D4)
affiche_prediction(X_test, W, B,D4)
#%% reseau 5
suite_erreur,W,B=training(X_train, T_train, D5, lr=0.0006, nb_iter=80000, int_affiche=100,quiet=True)
mesure_performance(X_test, T_test, W, B)
affiche_erreur(suite_erreur,D5)
affiche_prediction(X_test, W, B,D5)
#%% reseau 6
suite_erreur,W,B=training(X_train, T_train, D6, lr=0.0006, nb_iter=20000, int_affiche=100,quiet=True)
mesure_performance(X_test, T_test, W, B)
affiche_erreur(suite_erreur,D6)
affiche_prediction(X_test, W, B,D6)
#%% reseau 7
suite_erreur,W,B=training(X_train, T_train, D7, lr=0.0006, nb_iter=30000, int_affiche=100,quiet=True)
mesure_performance(X_train, T_train, W, B)
affiche_erreur(suite_erreur,D7)
affiche_prediction(X_test, W, B,D7)

#%% reseau 8
suite_erreur,W,B=training(X_train, T_train, D8, lr=0.001, nb_iter=30000, int_affiche=100,quiet=True)
mesure_performance(X_test, T_test, W, B)
affiche_erreur(suite_erreur,D8)
affiche_prediction(X_test, W, B,D8)
   
#%%
"""
Cellule pour entrainer avec le lr dynamique et visualiser les prédictions des réseaux 
"""
#%% reseau 1
suite_erreur,W,B=training_opt(X_train, T_train, D1, lr=0.001, nb_iter=80000, int_affiche=100,quiet=True)
mesure_performance(X_test, T_test, W, B)
affiche_erreur(suite_erreur,D1)
affiche_prediction(X_test, W, B,D1)
#%% reseau 2
suite_erreur,W,B=training_opt(X_train, T_train, D2, lr=0.0006, nb_iter=30000, int_affiche=100,quiet=True)
mesure_performance(X_test, T_test, W, B)
affiche_erreur(suite_erreur,D2)
affiche_prediction(X_test, W, B,D2)
#%% reseau 3
suite_erreur,W,B=training_opt(X_train, T_train, D3, lr=0.0006, nb_iter=30000, int_affiche=100,quiet=True)
mesure_performance(X_test, T_test, W, B)
affiche_erreur(suite_erreur,D3)
affiche_prediction(X_test, W, B,D3)
#%% reseau 4
suite_erreur,W,B=training_opt(X_train, T_train, D4, lr= 0.0006, nb_iter=30000, int_affiche=100,quiet=True)
mesure_performance(X_test, T_test, W, B)
affiche_erreur(suite_erreur,D4)
affiche_prediction(X_test, W, B,D4)
#%% reseau 5
suite_erreur,W,B=training_opt(X_train, T_train, D5, lr=0.0006, nb_iter=80000, int_affiche=100,quiet=True)
mesure_performance(X_test, T_test, W, B)
affiche_erreur(suite_erreur,D5)
affiche_prediction(X_test, W, B,D5)
#%% reseau 6
suite_erreur,W,B=training_opt(X_train, T_train, D6, lr=0.0006, nb_iter=20000, int_affiche=100,quiet=True)
mesure_performance(X_test, T_test, W, B)
affiche_erreur(suite_erreur,D6)
affiche_prediction(X_test, W, B,D6)
#%% reseau 7
suite_erreur,W,B=training_opt(X_train, T_train, D7, lr=0.0005, nb_iter=30000, int_affiche=100,quiet=True)
mesure_performance(X_train, T_train, W, B)
affiche_erreur(suite_erreur,D7)
affiche_prediction(X_test, W, B,D7)

#%% reseau 8
suite_erreur,W,B=training_opt(X_train, T_train, D8, lr=0.0001, nb_iter=30000, int_affiche=100,quiet=True)
mesure_performance(X_test, T_test, W, B)
affiche_erreur(suite_erreur,D8)
affiche_prediction(X_test, W, B,D8)    