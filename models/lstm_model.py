import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class LSTMRegressor(nn.Module):
    """
    LSTM-based regression model for predicting next-day returns.

    Usess stacked LSTM layers to capture temporal dependencies,
    followed by a linear layer which maps final hidden state to a
    scalar prediction.
    """
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        """
        input_size:
        Number of features per timestep.
        
        hidden_size=64:
        controls model capacity, chosen as a balance between expressiveness and overfitting risk
        for a relatively small feature set.
        
        num_layers=2:
        allows hierarchial temporal feature extraction while keeping model shallow enough 
        to avoid overfitting on limited financial data.

        dropout=0.2:
        regularisation applied between layers to improve generalisation and reduce overfitting.
        """
        super(LSTMRegressor, self).__init__()

        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            dropout     = dropout, #applied between layers, not after last
            batch_first = True #input shape: (batch, sequence, features)              
        )

        #Final linear layer: maps from hidden state to a single predicted return
        #hidden_size -> 1 output
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        """
        Uses the final timestep output as a summary of the sequence
        """
        out, (hidden, cell) = self.lstm(x)

        #Take only the last timestep's output
        last_output = out[:, -1, :] #shape: (batch_size, hidden_size)
        prediction  = self.fc(last_output) #shape: (batch_size, 1)
        return prediction.squeeze(-1) #shape: (batch_size,)


class LSTMClassifier(nn.Module):
    """
    LSTM-based classifier for predicting market direction (up or down)

    Outputs a probability via sigmoid, which is thresholded
    to generate trading signals.
    """
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super(LSTMClassifier, self).__init__()

        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            dropout     = dropout,
            batch_first = True
        )
        self.fc      = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()
        #Sigmoid squashes output to (0, 1), interpretable as P(market goes up)
        #If output > 0.5: predict up (+1), else predict down (-1)

    def forward(self, x):
        out, _ = self.lstm(x)
        last   = out[:, -1, :]
        return self.sigmoid(self.fc(last)).squeeze(-1)


def train_lstm(model, X_train, y_train, task='regression',
               epochs=50, batch_size=64, learning_rate=1e-3):
    """
    Train LSTM model for regression or classification.

    Uses Adam otpimisation with mini batch updates
    Includes gradient clipping to stabilise training and prevent exploding gradients in sequential models.
    """
    #Convert numpy arrays to pytorch tensors
    #tensors are pytorch equivalent of numpy arrays but with GPU support
    #and automatic gradient computation
    X_tensor = torch.FloatTensor(X_train)
    y_tensor = torch.FloatTensor(y_train)

    #TensorDataset pairs inputs with targets so DataLoader can batch them
    dataset = TensorDataset(X_tensor, y_tensor)

    #DataLoader handles batching, shuffling, and parallel loading
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    #Loss function
    if task == 'regression':
        criterion = nn.MSELoss()
        #MSE = mean((predicted - actual)^2)
        #Penalises large errors heavily due to squaring
    else:
        criterion = nn.BCELoss()
        #Binary Cross Entropy: standard loss for binary classification
        #BCE = -[y*log(p) + (1-y)*log(1-p)]
        #Labels must be 0 or 1, so we remap: -1 -> 0, +1 -> 1
        y_tensor = (y_tensor + 1) / 2  # converts {-1, 1} to {0, 1}
        dataset= TensorDataset(X_tensor, y_tensor)
        dataloader= DataLoader(dataset, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    #model.parameters() returns all learnable weights and biases
    #Adam tracks momentum (first moment) and variance (second moment)
    #of gradients to adapt each parameter's learning rate

    model.train() #puts model in training mode (enables dropout)

    for epoch in range(epochs):
        epoch_loss = 0.0
        for X_batch, y_batch in dataloader:
            optimizer.zero_grad()
            #Clear gradients from previous batch.
            #cause pyTorch accumulates gradients by default so we must reset
            #each batch or gradients pile up incorrectly

            predictions= model(X_batch)
            loss= criterion(predictions, y_batch)

            loss.backward()
            #Backpropagation: computes gradient of loss with respect
            #to every parameter via the chain rule.

            #Gradient clipping: caps gradient magnitude at 1.0 to prevent exploding gradients
            #Without this LSTM gradients can/will explode during backprop

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            #Updates each parameter: w = w - lr * gradient

            epoch_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}  Loss: {epoch_loss/len(dataloader):.6f}")

    model.eval()  #switches off dropout for inference
    return model


def predict_lstm(model, X_test, task='regression'):
    """
    Generates predictions from trained LSTM model.
    
    Evaluation mode disables dropout and gradient tracking 
    for efficient and stable inference.
    """
    model.eval()
    with torch.no_grad():
        X_tensor    = torch.FloatTensor(X_test)
        raw_output  = model(X_tensor).numpy()

    if task == 'regression':
        return raw_output #predicted return values
    else:
        #Convert sigmoid probability to -1/+1 signal for classification
        return np.where(raw_output > 0.5, 1.0, -1.0)