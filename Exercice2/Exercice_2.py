import numpy as np
import matplotlib.pyplot as plt 

#%% Lecture des jeux de données fournis 
def readdataset2d(fname):
    with open(fname, "r") as file:
        X, T = [], []
        for l in file:
            x = l.strip().split()
            X.append((float(x[0]), float(x[1])))
            T.append(int(x[2]))
        T = np.reshape(np.array(T), (-1,1)) 
    return np.array(X), T

#%% 
"""
Fonction convertit de la question 2
"""
def convertit(T):
    K=int(np.max(T))+1  #les classes sont numéroté de 0 à K-1 d'ou le +1
    N=int(len(T))
    M=np.zeros((N,K))
    for k in range(len(T)):
        M[k][T[k]]=1
    return M

#%%
"""
Fonction softmax
"""
def softmax(A):
    N,D=A.shape
    D=np.sum(np.exp(A),axis=1) #somme selon les lignes
    S=np.exp(A)
    for k in range(N):
        S[k][:]=S[k][:]/D[k]
    return S
    
#%%
"""
Fonction de prediction
""" 
def predit_proba(X,W,b):
    return softmax(np.dot(X,W)+b)
#%% 

"""
Fonction de prédiction de classe , on choisit comme classe la classe ayant la probabilté la plus élevé 
"""
def predit_classe(Y):
    n,p=Y.shape
    C=np.zeros((n,p))
    for k in range(n):
        C[k][np.argmax(Y[k])]=1  #on prend la classe ayant la probabilté la plus élevé
    return C 


#%% 
"""
Nouvelle fonction d'erreur d'entropie
"""

def cross_entropy(Y, T):
    return -np.sum(T * np.log(Y))

#%%
"""
Un pas de descente de gradient
"""
def updateWb(W,b,X,Y,T,lr):
    D,K=W.shape
    W -= lr*(X.transpose()).dot((Y-T))
    b[0]-=lr*(Y - T).sum(axis=0)
       
#%%
"""
Algorithme de régression logistique 
"""
def regression_logistique(X,T_train,lr,nb_iter,int_affiche,quiet=False):
    T=convertit(T_train)
    N,D=X.shape
    N,K=T.shape
    W=np.random.normal(1,size=(D,K))
    b=np.random.normal(1,size=(1,K))
    Y=predit_proba(X, W, b)
    suite_erreur=[cross_entropy(Y, T)]
    for i in range(nb_iter):
        updateWb(W,b,X,Y,T,lr)
        Y[:] = predit_proba(X, W, b)
        if i % int_affiche == 0:
            erreur_iter = cross_entropy(Y, T)
            suite_erreur.append(erreur_iter)
            if not quiet:
                print("Erreur cross_entropy à l'iteration ", i+1 ," : " , erreur_iter) 
    C=predit_classe(Y)
    return suite_erreur,C,W,b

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
Fonction calculant le taux de précision du réseaux
"""
def taux_precision(C,T):
    #on converti C en M pour qu'il soit sous la forme originel de T pour pouvoir appliqué np.equal
    M=[]
    for k in range(len(C)):
        M.append(np.argmax(C[k]))
    N = len(T)
    
    M=np.reshape(M,(N,1))
    return np.sum(np.equal(M,T))*100/N
    
    
#%%
"""
Fonction qui affiche la prédiction du réseau
"""
def affiche_prediction(X,C,D=""):
    #création d'une liste de classe pour l'affichage 
    COLORS=[]
    for k in range(len(X)):
        COLORS.append(np.argmax(C[k]))
        
    plt.scatter(X[:,0], X[:,1], c=COLORS, s = 30)
    plt.title("prédiction du réseau"+str(D))
    plt.show() 
    
#%%
"""
Fonction pour afficher les droites de la régression logistique 
"""

def affiche_droite(X,C,W,b):
    COLORS=['green','blue','yellow','purple','cyan']
    
    for k in range(len(X)):
        plt.scatter(X[k,0], X[k,1], c=COLORS[np.argmax(C[k])], s = 30)
    
    #pour conserver la même echelle que sur l'affichage des données 
    x_min, x_max = np.min(X[:, 0]) - 1, np.max(X[:, 0]) + 1
    y_min, y_max = np.min(X[:, 1]) - 1, np.max(X[:, 1]) + 1
    
    
    x_axis = np.linspace(x_min,x_max, 100)
    for k in range(len(W[0])):
        y_axis = -b[0][k]/W[1][k] - (W[0][k]/W[1][k])*x_axis
        plt.plot(x_axis, y_axis,c=COLORS[k])
        
    #pour garder la même echelle selon l'axe Y
    plt.ylim(y_min, y_max) 
    
    plt.title("prédiction du réseau avec droite de séparation")
    plt.show()
    
    
#%% 
"""
 Import du jeu de données probleme_4_classes
"""

X_train, T_train = readdataset2d("probleme_4_classes")
plt.scatter(X_train[:,0], X_train[:,1], c=T_train, s = 30)
plt.show()

"""
Appplication de l'algorithme de régression logistique au probleme_4_classes 
"""
suite_erreur,C,W,b=regression_logistique(X_train, T_train,0.01,1000,100,quiet=True)
affiche_erreur(suite_erreur)
print("Taux de précision final : "+str(taux_precision(C, T_train))+" % ")
affiche_prediction(X_train, C)
affiche_droite(X_train, C, W, b)





#%% 
"""
 Import du jeu de données probleme_5_classes
"""
X_train, T_train = readdataset2d("probleme_5_classes")
plt.scatter(X_train[:,0], X_train[:,1], c=T_train, s = 30)
plt.show()


"""
Appplication de l'algorithme de régression logistique au probleme_5_classes 
"""
suite_erreur,C,W,b=regression_logistique(X_train, T_train,0.01,1000,100,quiet=True)
affiche_erreur(suite_erreur)
print("Taux de précision final : "+str(taux_precision(C, T_train))+" % ")
affiche_prediction(X_train, C)
affiche_droite(X_train, C, W, b)


    


#%%
"""
On créer des fonctions nous permettant de créer un réseau de neurones dense a partir d'une liste
de dimension comme dans l'exercie 1
"""

#%%
"""
Fonction de prédiction pour les couches intermédiaires
"""
def sigma(x):
    return 1/(1+np.exp(-x))

def predit_proba_int(X,W,b):
    return sigma(np.dot(X,W)+b)

#%%

"""
Fonction pour initialiser les paramètres de nos couches aléatoirement 
"""

def creer_parametres(D):
    W=[]
    B=[]
    #initialisation aléatoire des poids et des biais
    for k in range(len(D)-1): 
        W.append(np.random.normal(-2,2,size=(D[k],D[k+1])))
        #pour la dernière couche
        if k==len(D)-2:
            B.append(np.random.normal(-2,2,size=(1,D[k+1])))
        #pour les couches intermédiaires
        else:
            B.append(np.random.normal(1))
        
    
    return W,B

#%%
"""
Fonction pour initialiser le réseaux en créeant les paramètres et calculant les données intermédiares 
"""

def initialise_reseau(X,D):
    W,B=creer_parametres(D)
    Z=[predit_proba_int(X, W[0], B[0])]
    for k in range(1,len(W)-1):
        Z.append(predit_proba_int(Z[-1], W[k], B[k]))
    Y=predit_proba(Z[-1], W[-1], b[-1])
    return W,B,Z,Y

#%%
"""
Fonction mettre à jour nos paramètres dans un réseaux dense 
"""
def updateWB(W,B,X,Z,Y,T,lr):
    #on fait la mise à jour de droite à gauche en appliquant la formule du cours et de l'enoncé 
    
    delta=Y-T
    updateWb(W[-1], B[-1],Z[-1],Y,T,lr) 
    delta=np.dot(delta,np.transpose(W[-1]))*Z[-1]*(1-Z[-1])
    
    for k in range(len(W)-2,0,-1):
        W[k][:]-=lr*np.dot(np.transpose(Z[k-1]),delta)
        B[k]-=lr*delta.sum()
        delta=np.dot(delta,np.transpose(W[k]))*Z[k-1]*(1-Z[k-1])
        
    W[0][:]-=lr*np.dot(np.transpose(X),delta)
    B[0]-=lr*delta.sum()
    
#%%
"""
Fonction mettre à jour nos données intermédiaire
"""

def updateYZ(X,Y,Z,W,B):
    #on fait la mise à jour de gauche à droite
    
    Z[0][:]=predit_proba_int(X, W[0], B[0])
    
    for k in range(1,len(W)-2):
        Z[k][:]=predit_proba(Z[k-1], W[k], B[k])
        
    Y[:]=predit_proba(Z[-1], W[-1], B[-1])

#%%
"""
Fonction pour entrainner notre réseau et obtenir les paramètres optimisé
"""

def training_opt(X,T_train,dimension,lr,nb_iter,int_affiche,quiet=False):
    
    print("Initialisation ...")
    T=convertit(T_train)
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
            #si l'erreur se met a osciller
            if suite_erreur[-1] - 5 > suite_erreur[-2] :
                lr = lr*0.999
               
    C=predit_classe(Y)
    
    return suite_erreur,W,B,C

#%%
"""
 Import du jeu de données probleme_6_classes
"""
X_train, T_train = readdataset2d("probleme_6_classes")
plt.scatter(X_train[:,0], X_train[:,1], c=T_train, s = 30)
plt.show()


"""
Entrainement et évaluation des performance d'un réseau dense D qui fonctionne bien sur le problème à 6 classes
"""


D=[2,70,5] #réseau qui fonctionne bien

suite_erreur,W,B,C=training_opt(X_train,T_train,D,0.005,10000,100,quiet=True)
print("taux de précision final :"+ str(taux_precision(C, T_train))+" % ")
affiche_erreur(suite_erreur,D)
affiche_prediction(X_train, C,D)


#%%
