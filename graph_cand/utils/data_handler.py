import torch
import random
import pickle
import pandas as pd
import numpy as np
import scipy.sparse as sp
from torch.utils.data import Dataset, DataLoader
from scipy.sparse import coo_matrix, csr_matrix
from utils.parse import args
from torch.utils.data import DistributedSampler

class Dataset(Dataset):
    def __init__(self, user_list, item_list):
        self.user_list = user_list
        self.item_list = item_list

    def __len__(self):
        return len(self.user_list)

    def __getitem__(self, index):
        # 특정 인덱스에 해당하는 사용자와 아이템 반환
        return self.user_list[index], self.item_list[index]


class TripleData(Dataset):
    # 사용자, 긍정, 부정 아이템 데이터 구조를 처리
    def __init__(self, user_list, pos_item_list, neg_item_list):
        self.user_list = user_list
        self.pos_item_list = pos_item_list
        self.neg_item_list = neg_item_list

    def __len__(self):
        return len(self.user_list)

    def __getitem__(self, index):
        # 특정 인덱스에 해당하는 사용자, 긍정, 부정 아이템 반환 
        return (
            self.user_list[index],
            self.pos_item_list[index],
            self.neg_item_list[index],
        )


class DataHandler:
    def __init__(self):
        predir =f"../data_amazon/{args.category}/"
        with open(f"../data_amazon/{args.category}/para_dict.pickle", "rb") as file:
            self.para_dict = pickle.load(file)
        self.user_num = self.para_dict["user_num"]
        self.item_num = self.para_dict["item_num"]
        self.trn_path = predir + "total_trn.csv"
        self.val_path = predir + "total_val.csv"
        self.tst_path = predir + "total_tst.csv"

    def load_csv(self, file_path):
        """return user, item as list"""
        df = pd.read_csv(file_path)
        user_list = df["user"].tolist()
        item_list = df["item"].tolist()
        return user_list, item_list

    def load_csv_with_negative_sampling(self, file_path):
        """return user, item as list"""
        df = pd.read_csv(file_path)
        user_list = df["user"].tolist()
        pos_item_list = df["item"].tolist()

        all_items = df["item"].unique()
        user_interacted_items = df.groupby("user")["item"].apply(set).to_dict() # 상호작용한 데이터셋

        neg_item_list = []
        for index, row in df.iterrows():
            user = row["user"]
            user_items = user_interacted_items[user] 
            negative_item = random.choice(all_items)
            while negative_item in user_items: # 상호작용된 아이템은 제외
                negative_item = random.choice(all_items)
            neg_item_list.append(negative_item)
        # 1:1:1 대응 유저, 구매한 아이템, 구매하지 않은 아이템 중 하나
        return user_list, pos_item_list, neg_item_list

    def create_adjacency_matrix(self, file):
        # 희소행렬 만듦
        user_list, item_list = self.load_csv(file)
        # Create coo matrix
        adj_matrix = coo_matrix(
            (np.ones(len(user_list)), (user_list, item_list)),
            shape=(self.user_num, self.item_num),
        )
        '''
        출력
        Row indices: [2342  7121 12752 ... 10250  8604 13580]
        Column indices: [2915 4169 9800 ... 5301 5908 4871]
        Data values: [1. 1. 1. ... 1. 1. 1.]
        '''
        return adj_matrix

    def make_torch_adj(self, adj_matrix):
        # 희소행렬을 pytorch로 처리 가능한 희소 텐서로 변환
        # 그래프 신경망(GNN)에서 학습할 수 있도록 사용자-아이템 그래프 데이터를 변환
        a = csr_matrix((self.user_num, self.user_num)) # 사용자-사용자 관계
        b = csr_matrix((self.item_num, self.item_num)) # 아이템-아이템 관계

        # adj: 사용자-아이템 관계, adj.T: 아이템-아이템 관계
        # 사용자와 아이템 노드를 결합하여 이분 그래프 생성
        mat = sp.vstack(
            [sp.hstack([a, adj_matrix]), sp.hstack([adj_matrix.transpose(), b])]
        )
        
        # 이분 그래프 정규화: 
        # 정규화하는 이유: 그래프 데이터의 노드는 연결된 엣지(상호작용)의 수(차수)에 따라 값이 편향
        # gnn에서 노드 차수의 영향을 줄이고 학습을 안정하기 위함
        mat = (mat != 0) * 1.0
        degree = np.array(mat.sum(axis=-1)) # 각 노드의 차수 계산
        d_inv_sqrt = np.reshape(np.power(degree, -0.5), [-1]) # 차수의 역제곱근을 정규화 계수
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0 # 정규화계수 대각 행렬 형태 저장
        d_inv_sqrt_mat = sp.diags(d_inv_sqrt) # 정규화 행렬 생성성
        mat = mat.dot(d_inv_sqrt_mat).transpose().dot(d_inv_sqrt_mat).tocoo() # 대칭 정규화

        # make torch tensor
        # 파이토치 희소 텐서로 변환
        # 일반적인 밀집 행렬로 변환하면 메모리 사용량이 폭발적으로 증가하기 때문에, 희소 행렬 형태로 그래프 구조를 효율적으로 다룰 수 있음
        idxs = torch.from_numpy(np.vstack([mat.row, mat.col]).astype(np.int64))
        vals = torch.from_numpy(mat.data.astype(np.float32))
        shape = torch.Size(mat.shape)
        return torch.sparse.FloatTensor(idxs, vals, shape) # gnn의 입력으로 사용됨

    def load_data(self):
        # trn, val, tst 로드하여 각가 파이토치 데이터로더로 변환
        # load training triple batch
        user_list, pos_item_list, neg_item_list = self.load_csv_with_negative_sampling(self.trn_path)
        trn_dataset = TripleData(user_list, pos_item_list, neg_item_list)
        trn_loader = DataLoader(trn_dataset, batch_size=args.batch_size, shuffle=True)

        # load validation batch
        user_list, item_list = self.load_csv(self.val_path)
        val_dataset = Dataset(user_list, item_list)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=True)

        # load testing batch
        user_list, item_list = self.load_csv(self.tst_path)
        tst_dataset = Dataset(user_list, item_list)
        tst_loader = DataLoader(tst_dataset, batch_size=args.batch_size, shuffle=True)

        return trn_loader, val_loader, tst_loader

    def load_mat(self):
        trn_mat = self.create_adjacency_matrix(self.trn_path)
        val_mat = self.create_adjacency_matrix(self.val_path)
        tst_mat = self.create_adjacency_matrix(self.tst_path)

        trn_mat = self.make_torch_adj(trn_mat)
        val_mat = self.make_torch_adj(val_mat)
        tst_mat = self.make_torch_adj(tst_mat)
        
        # gnn의 입력으로 사용됨
        return trn_mat, val_mat, tst_mat

    def load_data_ddp(self, rank=0, world_size=1):
        # --- Training data ---
        user_list, pos_item_list, neg_item_list = self.load_csv_with_negative_sampling(self.trn_path)
        trn_dataset = TripleData(user_list, pos_item_list, neg_item_list)
        # trn_sampler = DistributedSampler(trn_dataset, num_replicas=world_size, rank=rank, shuffle=True)
        # trn_loader = DataLoader(trn_dataset, batch_size=args.batch_size, sampler=trn_sampler)

        # --- Validation data ---
        user_list, item_list = self.load_csv(self.val_path)
        val_dataset = Dataset(user_list, item_list)
        # val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)
        # val_loader = DataLoader(val_dataset, batch_size=args.batch_size, sampler=val_sampler)

        # --- Test data ---
        user_list, item_list = self.load_csv(self.tst_path)
        tst_dataset = Dataset(user_list, item_list)
        # tst_sampler = DistributedSampler(tst_dataset, num_replicas=world_size, rank=rank, shuffle=False)
        # tst_loader = DataLoader(tst_dataset, batch_size=args.batch_size, sampler=tst_sampler)

        return trn_dataset, val_dataset, tst_dataset

