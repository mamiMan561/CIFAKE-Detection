import torch
import numpy as np

from tqdm.auto import tqdm

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0
    
    for images, labels in tqdm(train_loader, desc="Training", leave=False):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad() # reset gradients
        
        outputs = model(images) # forward pass
        
        loss = criterion(outputs, labels) # compute loss
        loss.backward() # backward pass
        optimizer.step() # update weights
        
        running_loss+= loss.item() * images.size(0) 
        
        predicted_classes = outputs.argmax(dim=1)
        correct_predictions += (predicted_classes == labels).sum().item()
        total_predictions += labels.size(0)
        
    epoch_loss = running_loss / total_predictions
    epoch_accuracy = correct_predictions / total_predictions
    
    return epoch_loss, epoch_accuracy


def evaluate(model, val_loader, criterion, device):
    model.eval()
    
    running_loss = 0.0
    correct_pred = 0
    total_pred = 0
    
    with torch.no_grad():
        
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            
            loss = criterion(outputs, labels)
            running_loss += (loss.item() * images.size(0))
            
            predictions = outputs.argmax(dim=1)
            correct_pred += (predictions == labels).sum().item()
            total_pred += labels.size(0)
        
    epoch_loss = running_loss / total_pred
    epoch_accuracy = correct_pred / total_pred
        
    return epoch_loss, epoch_accuracy        


def evaluate_metrics(model, data_loader, device):
    model.eval()
    
    all_labels = []
    all_predictions = []
    all_probabilities = []
    
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device) 
            outputs = model(images)
            
            probabilities = torch.softmax(outputs, dim=1) # get the probabilities for each row
            predictions = outputs.argmax(dim=1) # convert the outputs probabilities to predicted classes (0 or 1)
            
            # convert the tensors to numpy arrays by moving them from GPU to CPU
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            # all_probabilities.extend(probabilities.cpu().numpy())
            all_probabilities.extend(probabilities[:, 0].cpu().numpy())
            
    
    all_labels = np.array(all_labels)
    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)
    
    metrics = {
        "accuracy": accuracy_score(all_labels, all_predictions),
        "precision": precision_score(all_labels, all_predictions,pos_label=0, zero_division=0),
        "recall": recall_score(all_labels, all_predictions,pos_label=0, zero_division=0),
        "f1": f1_score(all_labels, all_predictions,pos_label=0, zero_division=0),
        "roc_auc": roc_auc_score((all_labels == 0).astype(int), all_probabilities),
        "confusion_matrix": confusion_matrix(all_labels, all_predictions, labels=[0, 1])
    }
    
    return metrics           
