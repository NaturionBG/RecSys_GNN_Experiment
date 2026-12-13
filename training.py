import pandas as pd
import numpy as np
import torch as th
import joblib
from models import EdgeClassifier, train_GNN
import mlflow
from safetensors.torch import save_file

vocabs = joblib.load('./transforms_/vocabulary_sizes.joblib')
graph = th.load('./transforms_/pyg_graph.pt', weights_only=False)

if __name__ == '__main__':
  mlflow.set_experiment('GNN RecSys EXP.')
  # Можете сказать, что модель маленькая - но это сделано с той же целью экономии памяти + избежания переобучения (так как у меня нет within-training валидации)!
  model = EdgeClassifier(vocabs['microcat'], vocabs['region'], vocabs['location'], hidden_dim=32, emb_dim=16)
  train_GNN(model, graph, batch_size=2048, workers = 4, epochs = 8)
  # Сохраняем... Если хочется сохранить локально - меняем директорию
  save_file(model.state_dict(), 'D:/Models/model.safetensors')