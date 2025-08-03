import os
import torch
import pickle
from utils.parse import args
from utils.metrics import Metric
from models.lightgcn import LightGCN
from models.ngcf import NGCF
from utils.data_handler import DataHandler
import json
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
print("gpu", args.gpu)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("using device:", device)

def save_topk_for_users(model, user_list, file_name, top_k=30):
    batch_data = (torch.LongTensor(user_list).to(device), None)
    model.eval()
    with torch.no_grad():
        _, top_items = model.full_predict(batch_data, top_k=top_k)

    topk_dict = {
        int(user_id): top_items[i].tolist()
        for i, user_id in enumerate(user_list)
    }
    with open(file_name, "w") as f:
        json.dump(topk_dict, f, indent=2)
    print(f"✅ {file_name} 저장 완료 (유저 수: {len(user_list)})")

def save_embedding(tensor, path):
    with open(path, "wb") as f:
        pickle.dump(tensor, f)

class TrainGNN:
    def __init__(self):
        print(f"GNN model: {args.model}") # LightGCN
        # print(f"Dataset: {args.dataset}") # amazon
        self.trn_loader, self.val_loader, self.tst_loader = DataHandler().load_data()
        self.trn_mat, self.val_mat, self.tst_mat = DataHandler().load_mat()
        self.trn_adj = DataHandler().create_adjacency_matrix(
            f"../data_amazon/{args.category}/total_trn.csv"
        )
        with open(f"../data_amazon/{args.category}/para_dict.pickle", "rb") as file:
            self.para_dict = pickle.load(file)
        self.user_num = self.para_dict["user_num"]
        self.item_num = self.para_dict["item_num"]
        self.metric = Metric()
        self.user_embeds_path = f"../data_amazon/{args.category}/user_emb_trn.pkl"
        self.item_embeds_path = f"../data_amazon/{args.category}/item_emb_trn.pkl"

        self.val_user_embeds_path = f"../data_amazon/{args.category}/user_emb_val.pkl"
        self.val_item_embeds_path = f"../data_amazon/{args.category}/item_emb_val.pkl"

        self.tst_user_embeds_path = f"../data_amazon/{args.category}/user_emb_tst.pkl"
        self.tst_item_embeds_path = f"../data_amazon/{args.category}/item_emb_tst.pkl"
    
    def train(self):
        # error 추적, 디버깅 지원
        # 오류추적을 활성화하면 추가적인 연산이 필요하므로 학습속도가 느려질 수 있음
        torch.autograd.set_detect_anomaly(True)
        
        # 모델 초기화
        if args.model == "LightGCN":
            model = LightGCN(self.user_num, self.item_num, self.trn_mat) 
        elif args.model == "NGCF":
            model = NGCF(self.user_num, self.item_num, self.trn_mat)   
        model = model.to(device)
        
        # 옵티마이저 초기화
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        best_hit = 0.0
        patience = 0
        
        # 모델 학습
        for epoch in range(args.n_epochs):
            total_loss = 0
            model.train()
            for batch in self.trn_loader:
                for i in batch:
                    i = i.to(device)
                optimizer.zero_grad()
                loss = model.cal_loss(batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            # 평가, early   stop
            model.eval()
            result= self.metric.eval(
                model, self.val_loader, self.para_dict["val_user_nb"]
            )
            
            current_hit  = result['hit'].item()
            current_recall = result["recall"].item()
            current_ndcg   = result["ndcg"].item()
            current_precision = result["precision"].item()
            current_mrr = result["mrr"].item()
            if current_hit  > best_hit:
                patience = 0
                best_hit = current_hit
                recall = result["recall"].item()
                ndcg = result["ndcg"].item()
                precision = result["precision"].item()
                mrr = result["mrr"].item()
                # ✅ 임베딩 저장 (trn/val/tst)
                embedding_paths = {
                    "trn": (self.user_embeds_path, self.item_embeds_path, self.trn_mat),
                    "val": (self.val_user_embeds_path, self.val_item_embeds_path, self.val_mat),
                    "tst": (self.tst_user_embeds_path, self.tst_item_embeds_path, self.tst_mat),
                }
                for _, (u_path, i_path, mat) in embedding_paths.items():
                    u_emb, i_emb = model.forward(mat)
                    save_embedding(u_emb, u_path)
                    save_embedding(i_emb, i_path)

                # ✅ 추천 결과 저장 (trn/val/tst)
                recommendation_targets = {
                    "train": self.trn_loader.dataset.user_list,
                    "val": self.val_loader.dataset.user_list,
                    "test": self.tst_loader.dataset.user_list
                }
                for name, user_list in recommendation_targets.items():
                    save_topk_for_users(model, user_list, f"../data_amazon/{args.category}/topk_{name}.json")

            print(
                f"Epoch {epoch} → Hit: {current_hit:.4f} (Best: {best_hit:.4f}), "
                f"Recall: {current_recall:.4f}, NDCG: {current_ndcg:.4f}, Precision: {current_precision:.4f}, MRR: {current_mrr:.4f}, "
                f"Patience: {patience}/10"
            )
            if patience >= 10:
                break 
            patience += 1
        print("Training finished")
        print(
            f"Best Recall: {recall:.4f}, NDCG: {ndcg:.4f}, Precision: {precision:.4f}, MRR: {mrr:.4f}, Hit: {best_hit:.4f}"
        )
        # training finished 이후에
        final_test_result = self.metric.eval(model, self.tst_loader, self.para_dict["tst_user_nb"])
        print("Test performance →",
                f"Recall: {final_test_result['recall'].item():.4f}, ",
                f"NDCG: {final_test_result['ndcg'].item():.4f}, ",
                f"Precision: {final_test_result['precision'].item():.4f}", 
                f"MRR: {final_test_result['mrr'].item():.4f}", 
                f"Hit: {final_test_result['hit'].item():.4f}"
            )
def main():
    model = TrainGNN()
    model.train()

if __name__ == "__main__":
    main()            