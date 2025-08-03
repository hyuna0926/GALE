import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.parse import args

class NGCF(nn.Module):
    def __init__(self, num_user, num_item, adj):
        super(NGCF, self).__init__()
        self.num_user = num_user
        self.num_item = num_item
        self.embedding_dim = args.embedding_dim
        self.n_layers = args.n_layers
        self.adj = adj  # scipy sparse or torch.sparse adjacency
        self.weight_decay = args.weight_decay
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1) User / Item 임베딩 초기화
        self.user_embeds = nn.Parameter(
            nn.init.xavier_uniform_(torch.empty(self.num_user, self.embedding_dim))
        )
        self.item_embeds = nn.Parameter(
            nn.init.xavier_uniform_(torch.empty(self.num_item, self.embedding_dim))
        )

        # 2) 각 레이어별 weight matrices for sum and bi-interaction
        #    W_gc: sum (graph convolution) 항 가중치
        #    W_bi: bi-interaction 항 가중치
        self.W_gc = nn.ParameterList()
        self.W_bi = nn.ParameterList()
        for _ in range(self.n_layers):
            self.W_gc.append(nn.Parameter(
                nn.init.xavier_uniform_(torch.empty(self.embedding_dim, self.embedding_dim))
            ))
            self.W_bi.append(nn.Parameter(
                nn.init.xavier_uniform_(torch.empty(self.embedding_dim, self.embedding_dim))
            ))
        
        # Move the model to proper device
        self.to(self.device)

    def forward(self, adj=None):
        if adj is None:
            adj = self.adj
        
        # Ensure adjacency matrix is on the correct device
        if isinstance(adj, torch.Tensor) and adj.device != self.device:
            adj = adj.to(self.device)
            
        # 1) 초기 임베딩 합치기
        all_embeddings = torch.cat([self.user_embeds, self.item_embeds], dim=0)  # (U+I, d)
        embeddings_list = [all_embeddings]

        # 2) 레이어별 전파
        for layer in range(self.n_layers):
            # sparse adjacency × 현재 임베딩
            side_embeds = torch.sparse.mm(adj, embeddings_list[-1]) if adj.is_sparse else torch.mm(adj, embeddings_list[-1])
            
            # sum 卷積 (GC) 항
            sum_embed = torch.matmul(side_embeds, self.W_gc[layer])
            # bi-interaction 항
            bi_embed = torch.matmul(embeddings_list[-1] * side_embeds, self.W_bi[layer])
            
            # 합산 후 비선형 활성화, 정규화
            layer_embed = F.leaky_relu(sum_embed + bi_embed)
            layer_embed = F.normalize(layer_embed, p=2, dim=1)
            
            embeddings_list.append(layer_embed)

        # 3) 레이어별 임베딩을 합산해 최종 임베딩 생성
        final_embeds = torch.stack(embeddings_list, dim=0).sum(dim=0)  # (U+I, d)
        self.final_embeds = final_embeds

        # 분리하여 반환
        user_final, item_final = final_embeds[:self.num_user], final_embeds[self.num_user:]
        return user_final, item_final

    def cal_loss(self, batch_data):
        """BPR 손실 + L2 정규화"""
        user_embeds, item_embeds = self.forward()
        ancs, poss, negs = batch_data  # 모두 LongTensor
        
        # Ensure tensors are on the correct device
        ancs = ancs.to(self.device)
        poss = poss.to(self.device)
        negs = negs.to(self.device)
        
        anc_e = user_embeds[ancs]
        pos_e = item_embeds[poss]
        neg_e = item_embeds[negs]

        pos_scores = torch.sum(anc_e * pos_e, dim=1)
        neg_scores = torch.sum(anc_e * neg_e, dim=1)
        loss_bpr = -torch.mean(F.logsigmoid(pos_scores - neg_scores))

        reg = self.weight_decay * (
            anc_e.norm(2).pow(2) +
            pos_e.norm(2).pow(2) +
            neg_e.norm(2).pow(2)
        )
        return loss_bpr + reg

    def full_predict(self, batch_data, top_k=30):
        """
        batch_data: (users, _)
        users는 list[int] 또는 LongTensor
        """
        # 1) batch_data에서 users만 꺼내기
        users, _ = batch_data

        # 2) forward로부터 유저/아이템 최종 임베딩 얻기
        user_embeds, item_embeds = self.forward()

        # 3) users를 LongTensor로 변환
        if isinstance(users, list):
            users = torch.LongTensor(users).to(self.device)
        elif isinstance(users, torch.Tensor) and users.device != self.device:
            users = users.to(self.device)

        # 4) 유저 임베딩과 아이템 임베딩으로 스코어 계산 & Top-K 추출
        u_emb = user_embeds[users]            # (batch, d)
        scores = torch.matmul(u_emb, item_embeds.T)  # (batch, num_item)
        _, top_items = torch.topk(scores, k=top_k, dim=1)

        return scores, top_items