import torch 
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class QNetwork(nn.Module):
    def __init__(self, state_size, action_size, seed, fc1_unit=128,
                 fc2_unit = 128):
        super(QNetwork,self).__init__()
        self.seed = torch.manual_seed(seed)
        self.fc0_1 = nn.Linear(3 ,64)
        self.fc0_11 = nn.Linear(64 ,64)
        self.fc0_2 = nn.Linear(4 ,64)
        self.fc0_22 = nn.Linear(64 ,64)
        
        self.lstm = nn.LSTM(input_size=state_size,hidden_size=fc1_unit,num_layers=1, 
                            batch_first=True)
        self.fc_lstm= nn.Linear(fc1_unit,fc1_unit)
        
        self.fc1 = nn.Linear(state_size,fc1_unit)
        self.fc2 = nn.Linear(fc1_unit,fc2_unit)
        # self.fc2_0 = nn.Linear(fc2_unit,fc2_unit)
        # self.fc2_1 = nn.Linear(fc2_unit,fc2_unit)
        self.fc3 = nn.Linear(fc2_unit,action_size)
        
        self.iteration = 0
        
    def forward(self,x):
        # x = state
        
        # print(x)
        x0 = x[:, 0:3]
        x1 = x[:, 3:]
        
        x0 = F.relu(self.fc0_1(x0))
        x0 = F.relu(self.fc0_11(x0))
        
        x1 = F.relu(self.fc0_2(x1))
        x1 = F.relu(self.fc0_22(x1))
        
        t = torch.cat((x0,x1), -1)
        
        # print("========================================")
        # print(self.iteration)
        self.iteration += 1
        # print(x1.shape)
        # print(t.shape)
        
        # x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(t))
        
        # x = F.relu(self.fc2_0(x))
        # x = F.relu(self.fc2_1(x))
        return self.fc3(x)
    
    def _forward(self, x):
        x, (hn, cn) = self.lstm(x)
        # print(x)
        # x = x[0][:,-1,:]
        # print(x)
        x = F.relu(self.fc_lstm(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)