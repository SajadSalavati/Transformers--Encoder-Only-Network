#%% Define the training adn testing data
import numpy as np
import torch
import scipy.io
from matplotlib import pyplot as plt
from keras.models import Sequential 
from keras.layers import Dense
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from keras import backend as K
from keras.callbacks import LearningRateScheduler
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import pandas as pd
import math

#%% Importing data

# Load the CSV file into a pandas DataFrame
df = pd.read_csv('data2_complete.csv', header=0)

# Assign the columns to variables
time = df.iloc[:, 0].to_numpy().reshape(-1,1)  # Assumes the first column is the time column
v = df.iloc[:, 1].to_numpy().reshape(-1,1)  # Assumes the second column is the velocity column
nu = df.iloc[:, 2].to_numpy().reshape(-1,1)  # Assumes the third column is the temperature column

## plotting the Nusselt of 10 of cases
# fig, ax = plt.subplots()
# ax.plot(time, v)
# ax.plot(time, nu)
# plt.show()

#%% Reshaping

Expanded_input = np.concatenate((time, v, nu), axis=1)
Expanded_output = nu
rows2keep = len(Expanded_input)

#%%Scaling
input_scaler = MinMaxScaler(feature_range=(0, 1))
Expanded_input_scaled = input_scaler.fit_transform(Expanded_input)

output_scaler = MinMaxScaler(feature_range=(0, 1))
Expanded_output_scaled = output_scaler.fit_transform(Expanded_output)



# # plotting the Nusselt of 10 of cases
# fig, ax = plt.subplots()
# ax.plot(Expanded_input_scaled[:,1])
# ax.plot(Expanded_input_scaled[:,2])
# plt.show()
#%% Create the LSTM input :
    
time_window = 20

x_train = []
y_train = []

for j in range (0, len(Expanded_input_scaled), rows2keep):
    for i in range(0,rows2keep - time_window -1): 
        x_train.append( Expanded_input_scaled[j+i : (j+i+time_window) , :] ) 
        y_train.append( Expanded_output_scaled[j+i+time_window+1,0]) 
total_x = np.array(x_train)
total_y = np.array(y_train).reshape(-1,1)

#%%Splitting train and test
Test_split = 0.5

x_train = total_x[:int(Test_split * total_x.shape[0]),:,:]
y_train = total_y[:int(Test_split * total_y.shape[0])]

x_test = total_x[int(Test_split * total_x.shape[0]):, :,:]
y_test = total_y[int(Test_split * total_y.shape[0]):]

# Convert data to PyTorch tensors
x_train = torch.tensor(x_train[:9600], dtype=torch.float32)
y_train = torch.tensor(y_train[:9600], dtype=torch.float32)
x_test = torch.tensor(x_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

#%%NN

batch_size = 200
num_epochs = 1000


class TransformerModel(nn.Module):
    def __init__(self, input_dim, output_dim, seq_len, nhead, num_layers, d_model, dim_feedforward, dropout):
        super(TransformerModel, self).__init__()
        self.output_dim = output_dim
        self.seq_len = seq_len
        self.encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=num_layers)
        self.input_fc = nn.Linear(input_dim, d_model)
        self.output_fc = nn.Linear(time_window*d_model, output_dim)

    def forward(self, x):
        # print(x.shape)
        # x has shape [batch_size, seq_len, input_dim]
        x = self.input_fc(x)
        l = len(x)
        # print(x.shape)
        # x has shape [batch_size, seq_len, d_model]
        x = x.transpose(0, 1) # [seq_len, batch_size, d_model]
        # print(x.shape)
        x = self.transformer_encoder(x)
        # print(x.shape)
        # x has shape [seq_len, batch_size, d_model]
        x = x.transpose(0,1)
        # print(x.shape)
        x = x.reshape(l,-1) # [batch_size, seq_len*d_model]
        # print(x.shape)
        x = self.output_fc(x)
        # print(x.shape)
        # x has shape [batch_size, output_dim]
        return x

# Assuming you have X of shape [19980, 20, 3] and y of shape [19980, 1]
model = TransformerModel(input_dim=3, output_dim=1, seq_len=200, nhead=8, num_layers=6, d_model=128, dim_feedforward=512, dropout=0.2)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.00001)


# checkpoint = torch.load('my_gpt_model.pt')
# model.load_state_dict(checkpoint['model_state_dict'])
# optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
# epoch = checkpoint['epoch']

train_losses = []
test_losses = []

# Train loop
for epoch in range(1000):
    running_loss = 0.0
    for i in range(0, x_train.shape[0], batch_size):
        optimizer.zero_grad()
        batch_X = x_train[i:i+batch_size]
        batch_y = y_train[i:i+batch_size]
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * batch_X.size(0)
        
    epoch_loss = running_loss / x_train.shape[0]
    train_losses.append(epoch_loss)

    model.eval()
    with torch.no_grad():
        test_X = x_test
        outputs = model(test_X)
        test_loss = criterion(outputs, y_test)
        test_losses.append(test_loss.item())
        
    print('Epoch [{}/{}], Loss Train: {:.4f}, Loss Test: {:.4f}'.format(epoch+1, num_epochs, epoch_loss, test_loss.item()))




# Save your model and optimizer
torch.save({
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'epoch': num_epochs
}, 'my_gpt_model.pth')


# model.load_state_dict(torch.load('my_gpt_model.pth'))






#%%Prediction with predicted data (Nu predicted is used for each prediction)
with torch.no_grad():
    x = x_test[0:1,:,:]
    x = torch.tensor(x, dtype=torch.float32)
    model.eval()
    predict = model(x)
    pred_final = []
    
    for i in range (1,x_test.shape[0]):
        pred_final.append(predict)
        x = x_test[i:i+1, :, :]
        x = torch.tensor(x, dtype=torch.float32)
        x[-1,-1,-1] = predict
        predict = model(x)

pred_final = torch.stack(pred_final).detach().numpy().flatten()

pred_final_unscaled = output_scaler.inverse_transform(pred_final.reshape(-1,1))
    

# Create a plot
plt.plot(pred_final, label='NN Prediction')
plt.plot(y_test, label='Actual Data')

# Add title and legend
plt.title('Plot of Two Tensors')
plt.legend()

# Show the plot
plt.show()
































