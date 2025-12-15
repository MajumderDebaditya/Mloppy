import numpy as np
import math as mt
import pandas as pd

max_iter=1000
learn=0.5
gamma=1
df=pd.read_csv(r"C:\Users\majum\Downloads\movie_train_data.csv") #Give the training data csv link here
y = df.iloc[:, -1]




def z(i,t,w,x): #the z in the sigmoidal function
    S=0
    n=x.shape[1]
    for k in range(n):
        S+=x[i][k]*w[t][k]
    return S

def sigmoid(z): #literally the formula
    return 1/(1+mt.e**(-z))

def loss_diff(i,j,t,w,x): #computes MSE gradient using chain rule
    z0=z(i,t,w,x)
    y_hat=sigmoid(z0)
    return (y_hat-y[i])*y_hat*(1-y_hat)*x[i][j]

def dowL(j,t,w,x): #Gives overall loss computed for the various instances of features
    S=0
    m=x.shape[0]
    for i in range(m):
        S+=loss_diff(i,j,t,w,x)
    S/=m
    return S

def grad_descent(weight,x): #gradient descent
    w=weight.copy()
    t=0
    n=x.shape[1]
    while(t<max_iter-1):
        for j in range(n):
            w[t+1][j]=w[t][j]-learn*dowL(j,t,w,x)
        t+=1
    return w[-1]

def momentum_grad_descent(weight,updte,x): #momentum grad descent
    w=weight.copy()
    update=updte.copy()
    t=0
    n=x.shape[1]
    while(t<max_iter-1):
        for j in range(n):
            if(t!=0):
                update[t][j]=gamma*update[t-1][j]+learn*dowL(j,t,w,x)
            else:
                update[t][j]=learn*dowL(j,t,w,x)
            w[t+1][j]=w[t][j]-update[t][j]
        t+=1
    return w[-1]

def NAG(weight, updte, lookahead,x): #Nesterov acc grad descent
    w = weight.copy()
    update = updte.copy()
    la = lookahead.copy()
    t = 0

    while t < max_iter - 1:
        for j in range(x.shape[1]):

            if t == 0:
                la[t][j] = w[t][j]
            else:
                la[t][j] = w[t][j] - gamma * update[t-1][j]

        for j in range(x.shape[1]):
            if t == 0:
                update[t][j] = learn * dowL(j, t, la,x)
            else:
                update[t][j] = gamma * update[t-1][j] + learn * dowL(j, t, la,x)

            w[t+1][j] = w[t][j] - update[t][j]

        t += 1

    return w[-1]

dft=pd.read_csv(r"C:\Users\majum\Downloads\movie_test_data.csv")
xt = dft.iloc[:, :-1].to_numpy()
xt = np.c_[np.ones(xt.shape[0]), xt]
yt = dft.iloc[:, -1]

def predict(wet): #gets weights and predicts the output in form of sigmoidal output and binary output
    wt=wet.copy()
    wt = wt.reshape(1, -1)
    h=xt.shape[0]
    pred=np.zeros(h)
    binry=pred.copy()
    for i in range(h):
        zed=z(i,0,wt,xt)
        pred[i]=sigmoid(zed)
        if(pred[i]>0.5): #the sigmoidal output is passed through another activation function for the threshold value of 0.5
            binry[i]=1
        else:
            binry[i]=0
    return pred,binry






def loss_sig(pr): #computes loss for sigmoidal values
    S=0
    n=len(pr)
    for i in range(n):
        S+=(yt[i]-pr[i])**2
    S/=2
    return S

def loss_bin(br): #computes loss for binary values
    return np.sum(np.abs(yt-br))/2

#if you multiplied the output of this one by 2 you would get the number of predictions that failed







