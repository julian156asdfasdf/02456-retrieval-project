import torch
import torch.nn as nn
import random
import torch
import torch.nn.functional as F
from src.evaluation.metrics import Evaluate

from src.training.loss import DPRLoss
from tqdm import tqdm
from ..retrievers.utils import get_device

class evaluator:
    def __init__(self, encoder_documents, encoder_queries, batch_size, save_dir):
        self.device = get_device()
        self.encoder_documents = encoder_documents.to(self.device)
        self.encoder_queries = encoder_queries.to(self.device)

        self.encoder_documents.load_state_dict(torch.load(save_dir + r'\encoder_documents_best.pt'))
        self.encoder_queries.load_state_dict(torch.load(save_dir + r'\encoder_queries_best.pt'))

        self.batch_size = batch_size


    def encode(self, texts, encoder):
        vecs = []
        with torch.no_grad():
            for i in tqdm(range(0, len(texts), self.batch_size)):
                vecs.append(encoder(texts[i:i + self.batch_size]).cpu())
        return torch.cat(vecs)    


    def eval(self, queries, documents, k=10):
        doc_ids   = [id for ids in documents["document_id"] for id in ids]
        doc_texts = [text for texts in documents["text"] for text in texts]

        d_vecs = self.encode(doc_texts, self.encoder_documents)                        
        q_vecs = self.encode([q.text for q in queries], self.encoder_queries)

        scores = q_vecs @ d_vecs.T                            
        top = scores.topk(k, dim=1).indices              

        outerlist = []
        for q, row in zip(queries, top):

            relevant = set(q.relevant_document_ids)
            retrieved = [doc_ids[j] in relevant for j in row]

            outerlist.append(retrieved)

        print(Evaluate(outerlist,queries))



        