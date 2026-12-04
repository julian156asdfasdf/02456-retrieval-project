import torch
import torch.nn as nn

from ..retrievers.utils import get_device


class DPRLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.device = get_device()

    
    def forward(self, queries: torch.tensor, documents: torch.tensor):
        # We add dividing by the sqrt of the queries size
        sim_matrix = (queries @ documents.T) / queries.shape[1] ** 0.5

        # We can rewrite the equation from the project description
        # With ln(a/b) = ln(a) - ln(b)
        positives = torch.diag(sim_matrix)
        
        loss = -positives + torch.logsumexp(sim_matrix, dim=1)
        return torch.mean(loss)
