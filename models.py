import torch as th
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv, GATv2Conv, GraphConv
from torch.nn.functional import normalize
from torch_geometric.loader import LinkNeighborLoader
import mlflow
import tqdm
from torch.optim.lr_scheduler import CosineAnnealingLR


class GNNEncoder(nn.Module):
  def __init__(self, mcat_vocab: int, reg_vocab: int, loc_vocab: int, emb_dim: int = 16, hidden_dim: int = 32) -> None:
    super().__init__()
    
    self.emb_dim = emb_dim
    self.hidden_dim = hidden_dim

    self.emb_mcat = nn.Embedding(mcat_vocab, emb_dim)
    self.emb_reg = nn.Embedding(reg_vocab, emb_dim)
    self.emb_loc = nn.Embedding(loc_vocab, emb_dim)
    
    in_channels = 7 + emb_dim * 3
    
    self.residual_projection = nn.Linear(hidden_dim * 2, hidden_dim, bias=False)
    
    self.conv1 = GATv2Conv(in_channels, hidden_dim, edge_dim=3, heads=2, concat=True)
    self.layer1_norm = nn.LayerNorm(hidden_dim * 2)
    self.layer1_act = nn.SiLU()
    self.conv2 = GATv2Conv(hidden_dim * 2, hidden_dim, edge_dim=3, heads=2, concat=False)
    self.layer2_norm = nn.LayerNorm(hidden_dim)
    
    self.slope = nn.Parameter(th.tensor(1.0), requires_grad=True)
    self.bias = nn.Parameter(th.tensor(0.0), requires_grad=True)

    # ДА, модель маленькая, иначе можно напоротся на Over-Smoothing!

  def forward(self, data: Data) -> th.Tensor:
    X = th.cat([data.x, self.emb_mcat(data.microcat), self.emb_reg(data.region), self.emb_loc(data.location)], dim=-1)
    
    out = self.conv1(X, data.edge_index, edge_attr=data.edge_attr)
    out = self.layer1_norm(out)
    out = self.layer1_act(out)
    
    h1 = self.residual_projection(out)
    
    out = self.conv2(out, data.edge_index, edge_attr=data.edge_attr)
    out = self.layer2_norm(out + h1)

    return normalize(out, 2, dim = -1)


class EdgeClassifier(nn.Module):
  def __init__(self, mcat_vocab: int, reg_vocab: int, loc_vocab: int, emb_dim: int = 16, hidden_dim: int = 32) -> None:
    super().__init__()
    
    self.encoder = GNNEncoder(mcat_vocab, reg_vocab, loc_vocab, emb_dim, hidden_dim)
  
  def forward(self, data: Data) -> th.Tensor:
    
    Z = self.encoder(data)
    
    row, col = data.edge_label_index
    
    score = (Z[row] * Z[col]).sum(dim=-1) * th.exp(self.encoder.slope) + self.encoder.bias
    # Cosine Similarity!!!!
    
    return score

def train_GNN(model: EdgeClassifier, full_data: Data, epochs: int = 5, device: str = 'cuda', batch_size: int = 1024, workers: int = 2) -> None:
  model = model.to(device)
  
  adam_params = []
  muon_params = []
  
  for name, param in model.named_parameters():
    if param.ndim == 2 and 'emb_' not in name:
      muon_params.append(param)
    else:
      adam_params.append(param)
  
  optimizer_muon = th.optim.Muon(muon_params, weight_decay=0.5, lr=0.02)
  optimizer_adam = th.optim.AdamW(adam_params, lr=0.005, weight_decay=0.08)
  
  # Делим параметры на Muon & AdamW, повышаем регуляризацию.
  
  loss = nn.BCEWithLogitsLoss().to(device)
  
  train_loader = LinkNeighborLoader(
    full_data,
    num_neighbors=[10, 5],
    edge_label_index = full_data.edge_index,
    neg_sampling_ratio=1.0,
    batch_size = batch_size,
    shuffle = True,
    num_workers = workers,
    persistent_workers = True,
    prefetch_factor = 4,
    pin_memory=True,
    
  )
  
  total_steps = len(train_loader) * epochs
  sched_muon = CosineAnnealingLR(optimizer_muon, T_max=total_steps, eta_min=0.00001)
  sched_adam = CosineAnnealingLR(optimizer_adam, T_max=total_steps, eta_min=0.00001)
  
  with mlflow.start_run():
    c = 0
    for ep in range(epochs):
      
      model.train()
      
      for i, batch in enumerate(tqdm.tqdm(train_loader, desc=f"Epoch {ep+1}/{epochs}", leave=False, mininterval = 5.0)):
        c+=1
        batch = batch.to(device, non_blocking=True)

        with th.amp.autocast('cuda', dtype=th.bfloat16): # уменьшает потребление памяти!
          
          # Тупого рандомного сэмплирования лоадера не достаточно. Нужно специально создавать "сложные негативы", чтобы модель хоть как-то училась
          with th.no_grad():
            Z = model.encoder(batch)

            B = batch.edge_label.size(0) // 2
            pos_src = batch.edge_label_index[0, :B]
            pos_dst = batch.edge_label_index[1, :B]

            Z_src = Z[pos_src]
            Z_dst = Z[pos_dst]
            sim_matrix = (Z_src @ Z_dst.T) * th.exp(model.encoder.slope) + model.encoder.bias

            mc_src = batch.microcat[pos_src].unsqueeze(1)
            mc_dst = batch.microcat[pos_dst].unsqueeze(0)
            rg_src = batch.region[pos_src].unsqueeze(1)
            rg_dst = batch.region[pos_dst].unsqueeze(0)

            sim_matrix[(mc_src != mc_dst) | (rg_src != rg_dst)] = -th.inf
            sim_matrix.fill_diagonal_(-th.inf)

            valid_mask = th.isfinite(sim_matrix).any(dim=1)
            hard_neg_dst = pos_dst[sim_matrix.argmax(dim=1)]
            hard_edges = th.stack([pos_src[valid_mask], hard_neg_dst[valid_mask]], dim=0)

          batch.edge_label_index = th.cat([batch.edge_label_index, hard_edges], dim=1)
          batch.edge_label = th.cat([batch.edge_label, th.zeros(valid_mask.sum(), device=device)])
          
          pred = model(batch)
          
          err = loss(pred.float(), batch.edge_label.float())
        
        err.backward()
        optimizer_muon.step()
        optimizer_adam.step()
        
        sched_muon.step()
        sched_adam.step()
        
        optimizer_muon.zero_grad(set_to_none=True)
        optimizer_adam.zero_grad(set_to_none=True)
        if c % 500 == 0:
          mlflow.log_metric('train loss', err.detach().item(), step = c//500)
        
    
    
  
        
        
        
        
    
  