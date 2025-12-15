from uyu import grad_descent,momentum_grad_descent,NAG,predict,loss_sig,loss_bin
import pandas as pd
import numpy as np
max_iter=1000
df=pd.read_csv(r"C:\Users\majum\Downloads\movie_train_data.csv")
x = df.iloc[:, :-1].to_numpy()
y = df.iloc[:, -1]

x = np.c_[np.ones(x.shape[0]), x]
size=x.shape[1]
w_uni=np.zeros((max_iter,size))
update_uni=np.zeros((max_iter-1,size))
lookahead=w_uni.copy()



dft=pd.read_csv(r"C:\Users\majum\Downloads\movie_test_data.csv")
xt = dft.iloc[:, :-1].to_numpy()
xt = np.c_[np.ones(xt.shape[0]), xt]
yt = dft.iloc[:, -1]

w1=grad_descent(w_uni,x)
w2=momentum_grad_descent(w_uni,update_uni,x)
w3=NAG(w_uni,update_uni,lookahead,x)

p1,b1=predict(w1)
p2,b2=predict(w2)
p3,b3=predict(w3)

print(loss_sig(p1))
print(loss_sig(p2))
print(loss_sig(p3))

print(loss_bin(b1))
print(loss_bin(b2))
print(loss_bin(b3))

#for the values of learning rate =0.5 and gamma=1, the vanilla grad descent gives a loss of 0.6 but it predicts every binary output correctly as shown by the number 0
#momentum descent has the lowest loss in the magnitudes of ten raised to the power minus 26 and again predicts every binary output correctly
#NA descent also has a very low loss and again predicts every binary output correct for the training data
#Since the latter two have losses very very less compared to vanilla, it is safe to say that they are better for this specific case where i fine tuned learning rate to 0.5
#and gamma to 1
