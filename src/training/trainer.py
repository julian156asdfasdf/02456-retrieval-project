import torch
import torch.nn as nn
import random
import torch
import torch.nn.functional as F
import os
import copy

from src.training.loss import DPRLoss
from tqdm import tqdm
from ..retrievers.utils import get_device

from pathlib import Path
import matplotlib.pyplot as plt
from src.evaluation.metrics import Evaluate

class Trainer:
    def __init__(self, encoder_documents, encoder_queries, lr=1e-4, batch_size=32, epochs=1, save_path = r'C:\Users\julia\Desktop\3_semester\deep learning\02456-retrieval-project\outputs\encoder\checkpoints'):
        self.device = get_device()
        self.encoder_documents = encoder_documents.to(self.device)
        self.encoder_queries = encoder_queries.to(self.device)
        params = list(self.encoder_documents.parameters()) + list(self.encoder_queries.parameters())
        
        self.batch_size = batch_size
        self.epochs = epochs
        self.criterion = DPRLoss().to(self.device)
        self.optimizer = torch.optim.AdamW(params, lr=lr)
        self.save_path = save_path


    def train(self, train_queries, val_queries, documents, k):
        self.doc_text = {}
        for ids, texts in zip(documents["document_id"], documents["text"]):
            for id, text in zip(ids, texts):
                self.doc_text[id] = text

        loss_history = []
        recall_history = []    
        os.makedirs(self.save_path, exist_ok=True)

        for epoch in range(self.epochs):
            self.encoder_documents.train()
            self.encoder_queries.train()
            train_loss = self.one_train_epoch(train_queries)
            self.encoder_documents.eval()
            self.encoder_queries.eval()

            val_recall = self.one_validation_epoch(val_queries, documents, k, epoch)

            loss_history.append(train_loss)
            recall_history.append(val_recall)

            if val_recall >= max(recall_history):
                best_doc_encoder = copy.deepcopy(self.encoder_documents.state_dict())
                best_query_encoder = copy.deepcopy(self.encoder_queries.state_dict())





            torch.save(self.encoder_documents.state_dict(), self.save_path + rf'\encoder_documents_epoch_{epoch}.pt')
            torch.save(self.encoder_queries.state_dict(), self.save_path + rf'\encoder_queries_epoch_{epoch}.pt')

            print(f"epoch {epoch + 1} loss {train_loss} validation top-{k} recall: {val_recall}")

        torch.save(best_doc_encoder, self.save_path + rf'\encoder_documents_best.pt')
        torch.save(best_query_encoder, self.save_path + rf'\encoder_queries_best.pt')

        epochs = range(1, len(loss_history) + 1)
        fig, (loss_ax, recall_ax) = plt.subplots(
        2, 1, sharex=True, figsize=(6, 4), layout="constrained"
        )

        loss_ax.plot(epochs, loss_history, marker="o")
        loss_ax.set_ylabel("Mean training loss")

        recall_ax.plot(epochs, recall_history, marker="o")
        recall_ax.set_ylabel(f"Validation Recall@{k}")
        recall_ax.set_xlabel("Epoch")
        recall_ax.set_xticks(list(epochs))

        fig.savefig(Path(self.save_path) / f"{Path(self.save_path).name}.pdf")  # dpr_experiment_1.pdf
        plt.close(fig)

    def one_train_epoch(self, queries):

        random.shuffle(queries)
        total, n_batches = 0.0, 0
        for i in tqdm(range(0, len(queries), self.batch_size)):
            batch = queries[i:i+self.batch_size]

            q_texts = [q.text for q in batch]
            ids = [random.choice([d for d in q.relevant_document_ids]) for q in batch] # the dog was big   # doc10, doc50, doc147, ... min dist(q1, relevant docs)
            d_texts = [self.doc_text[d] for d in ids]

            q_vecs = self.encoder_queries(q_texts).to(self.device)
            d_vecs = self.encoder_documents(d_texts).to(self.device)

            loss = self.criterion(q_vecs, d_vecs)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total += loss.item()
            n_batches += 1
        return total / n_batches


    def one_validation_epoch(self, val_queries, documents, k):
        doc_ids = [id for ids in documents["document_id"] for id in ids]  
        doc_texts = [text for texts in documents["text"] for text in texts]

        d_vecs = self.encode(doc_texts, self.encoder_documents)                        
        q_vecs = self.encode([q.text for q in val_queries], self.encoder_queries)

        scores = q_vecs @ d_vecs.T                            
        top = scores.topk(k, dim=1).indices              

        relevancies = []
        for query, row in zip(val_queries, top):
            relevant_ids = set(query.relevant_document_ids)
            relevancies.append([doc_ids[index] in relevant_ids for index in row])

        return Evaluate(relevancies, val_queries)["recall"]

    def one_validation_epoch(self, val_queries, documents, k, epoch):
        doc_ids = [id for ids in documents["document_id"] for id in ids]  
        doc_texts = [text for texts in documents["text"] for text in texts]

        d_vecs = self.encode(doc_texts, self.encoder_documents, attention_map_label = f'attention_map_validation_document_epoch_{epoch}')                        
        q_vecs = self.encode([q.text for q in val_queries], self.encoder_queries, attention_map_label = f'attention_map_validation_query_epoch_{epoch}')

        scores = q_vecs @ d_vecs.T                            
        top = scores.topk(k, dim=1).indices              

        relevancies = []
        for query, row in zip(val_queries, top):
            relevant_ids = set(query.relevant_document_ids)
            relevancies.append([doc_ids[index] in relevant_ids for index in row])

        return Evaluate(relevancies, val_queries)["recall"]



    def encode(self, texts, encoder, attention_map_label):
        vecs = []
        with torch.no_grad():
            for i in tqdm(range(0, len(texts), self.batch_size)):
                vecs.append(encoder(texts[i:i + self.batch_size], i >= len(texts) - self.batch_size, attention_map_label).cpu())
        return torch.cat(vecs)    




