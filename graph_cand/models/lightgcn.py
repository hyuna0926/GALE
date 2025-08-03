from utils.parse import args
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd

class LightGCN(nn.Module):
    def __init__(self, num_user, num_item, adj):
        super(LightGCN, self).__init__()
        self.num_user = num_user
        self.num_item = num_item
        self.embedding_dim = args.embedding_dim
        self.n_layers = args.n_layers
        self.adj = adj # 인접행렬
        
        # 사용자와 아이템 임베딩 벡터를 랜덤 초기화
        self.user_embeds = nn.Parameter(
            nn.init.xavier_uniform_(torch.empty(self.num_user, self.embedding_dim))
        )
        self.item_embeds = nn.Parameter(
            nn.init.xavier_uniform_(torch.empty(self.num_item, self.embedding_dim))
        )
        
    def forward(self, adj):
        # 사용자 및 아이템 임베딩을 하나로 결합
        # 초기 임베딩을 embeds_list에 저장하여 gcn 레이어별 임베딩을 쌓음
        embeds = torch.concat([self.user_embeds, self.item_embeds], axis=0)
        embeds_list = [embeds]
        for layer in range(self.n_layers):
            embeddings = torch.spmm(adj.cuda(), embeds_list[-1]) # torch.spmm: 희소행렬-밀집벡터 곱셈셈
            embeds_list.append(embeddings)
        
        # 모든 레이어의 임베딩을 쌓은 후(torch.stack), 합산하여 최종 임베딩 만듦
        all_embeddings = torch.stack(embeds_list, dim=0)
        all_embeddings = torch.sum(all_embeddings, dim=0)
        self.final_embeds = all_embeddings # 최종 사용자 및 아이템 임베딩
        
        return all_embeddings[: self.num_user], all_embeddings[self.num_user :]
     
    def cal_loss(self, batch_data): # bpr, 정규화 부분
        # BPR 손실 계산 함수
        user_embeds, item_embeds = self.forward(self.adj)
        ancs, poss, negs = batch_data
        anc_embeds = user_embeds[ancs] # 사용자
        pos_embeds = item_embeds[poss] # 긍정 아이템
        neg_embeds = item_embeds[negs] # 부정 아이템
        
        # 긍정 아이템과 부정 아이템에 대한 점수 계산, 차이 손실 정의
        pos_scores = torch.sum(anc_embeds*pos_embeds, dim=1)
        neg_scores = torch.sum(anc_embeds*neg_embeds, dim=1)
        diff_scores = pos_scores - neg_scores
        
        # BRP loss 계산
        loss = -torch.mean(torch.log(torch.sigmoid(diff_scores)))
        
        # 정규화
        reg_loss = args.weight_decay * (
            anc_embeds.norm(2).pow(2)
            + pos_embeds.norm(2).pow(2)
            + neg_embeds.norm(2).pow(2)
        )
        
        return loss + reg_loss
    
    def full_predict(self, batch_data, top_k=30):
        user_embeds, item_embeds = self.forward(self.adj)
        users, _ = batch_data

        if users is None or len(users) == 0:
            raise ValueError("No users provided for prediction.")
        if isinstance(users, list):
            users = torch.LongTensor(users).to(user_embeds.device)

        pck_user_embeds = user_embeds[users]
        full_preds = pck_user_embeds @ item_embeds.T
        # 🔥 여기 추가: top-k item 인덱스 계산
        _, top_items = torch.topk(full_preds, k=top_k, dim=1)
        return full_preds, top_items
    
    # def full_predict(self, batch_data, top_k=30):
    #     # 추천 점수 계산
    #     user_embeds, item_embeds = self.forward(self.adj)
    #     users, _ = batch_data
    #     pck_user_embeds = user_embeds[users]
    #     full_preds = pck_user_embeds @ item_embeds.T # 사용자 임베딩, 아이템 임베딩 내적 점수
    #     # 상위 top_k 아이템 인덱스 추출 (각 사용자별)
    #     print(f"Total items: {self.num_item}, Requested top_k: {top_k}")

    #     _, top_items = torch.topk(full_preds, k=top_k, dim=1)
    #     return full_preds, top_items # 점수가 높을수록 사용자가 아이템을 선호할 가능성이 높음
    