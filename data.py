import math as m

step = 0.1
current = -2
maxi = 2
x = []

while (current <= maxi):
    x.append(current)
    current += step

y_0 = [] # class 0 function

for X in x:
    y = m.exp(-X / 4) * m.cos(X + 10)
    y_0.append(y)

y_1 = [] # class 1 function

for X in x:
    y = -X ** 2 + 4
    y_1.append(y)

Y = [] # full dataset to be exported to network_base.py

for idx in range(0,len(x)):
    temp_list = []
    temp_list.append(x[idx])
    temp_list.append(y_0[idx])
    temp_list.append(0)
    Y.append(temp_list)

for idx in range(0,len(x)):
    temp_list = []
    temp_list.append(x[idx])
    temp_list.append(y_1[idx])
    temp_list.append(1)
    Y.append(temp_list)