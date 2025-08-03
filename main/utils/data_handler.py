import torch
import pickle
from torch.utils.data import Dataset
from typing import List
import pandas as pd
import random
import json
from parse import args

class TextDataset(Dataset):
    def __init__(self, data: List):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def collate_fn(batch):
    """
    batch: list of samples, where each sample is either
      (user_emb, item_emb, text)
    or
      (user_emb, item_emb, text, answer)
    Returns padded embeddings and texts, plus answers if present.
    """
    has_answer = len(batch[0]) == 4
    user_embs, item_embs, texts = zip(*[b[:3] for b in batch])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    user_embs = torch.stack([
        ue if isinstance(ue, torch.Tensor) else torch.tensor(ue)
        for ue in user_embs
    ]).to(device)
    item_tensors = [
        ie if isinstance(ie, torch.Tensor) else torch.tensor(ie)
        for ie in item_embs
    ]
    max_len = max(t.shape[0] for t in item_tensors)
    padded_items = torch.stack([
        torch.cat([t.to(device), torch.zeros(max_len - t.shape[0], t.shape[1], device=device)], dim=0)
        for t in item_tensors
    ])
    if has_answer:
        answers = [b[3] for b in batch]
        return user_embs, padded_items, list(texts), answers
    else:
        return user_embs, padded_items, list(texts)

class DataHandler:
    def __init__(self, args):
        self.system_prompt = (
            "You are a recommendation engine.\n"
            "<USER_EMBED> represents the user's historical embedding vector of past interactions.\n"
            "Each <ITEM_EMBED{i}> represents the embedding vector for a previously interacted item.\n"
            f"Your task: from the provided candidate item titles, choose exactly {args.hit_rate_count} titles.\n"
            "Output ONLY the titles separated by '||', with no extra commentary.\n"
        )
        # Load embeddings
        with open(f"../data_amazon/{args.category}/user_emb_trn.pkl", "rb") as f:
            self.user_emb = pickle.load(f)
        with open(f"../data_amazon/{args.category}/item_emb_trn.pkl", "rb") as f:
            self.item_emb = pickle.load(f)
        with open(f"../data_amazon/{args.category}/user_emb_val.pkl", "rb") as f:
            self.user_emb_val = pickle.load(f)
        with open(f"../data_amazon/{args.category}/item_emb_val.pkl", "rb") as f:
            self.item_emb_val = pickle.load(f)
        with open(f"../data_amazon/{args.category}/user_emb_tst.pkl", "rb") as f:
            self.user_emb_tst = pickle.load(f)
        with open(f"../data_amazon/{args.category}/item_emb_tst.pkl", "rb") as f:
            self.item_emb_tst = pickle.load(f)
        # Load top-k dicts
        with open(f"../data_amazon/{args.category}/topk_train.json", "r") as f:
            self.topk_train = json.load(f)
        with open(f"../data_amazon/{args.category}/topk_val.json", "r") as f:
            self.topk_val = json.load(f)
        with open(f"../data_amazon/{args.category}/topk_test.json", "r") as f:
            self.topk_tst = json.load(f)
        # Load item id->title mapping
        self.item_df = pd.read_csv(f"../data_amazon/{args.category}/item_total.csv")
        self.id2title = dict(zip(self.item_df['item'], self.item_df['title']))
        # Params
        self.item_max_count = args.item_max_count
        self.negative_count = args.negative_count
    
    def get_all_items(self):
        return self.item_df.title.tolist()
    
    def load_data(self):
        try:
            trn = pd.read_csv(f'../data_amazon/{args.category}/total_trn.csv').sort_values('review_time')
            val = pd.read_csv(f'../data_amazon/{args.category}/total_val.csv').sort_values('review_time')
            tst = pd.read_csv(f'../data_amazon/{args.category}/total_tst.csv').sort_values('review_time')
        except:
            trn = pd.read_csv(f'../data_amazon/{args.category}/total_trn.csv')
            val = pd.read_csv(f'../data_amazon/{args.category}/total_val.csv')
            tst = pd.read_csv(f'../data_amazon/{args.category}/total_tst.csv')
        return trn, val, tst

    def _build_dataset(self, df: pd.DataFrame, ds_type: str):
        dataset = []
        user_items = df.groupby('user')['item'].agg(list)
        for user, group in df.groupby('user'):
            # 1) 원본 순서 유지하며 중복 제거
            raw_hist = user_items[user]
            history = []
            for it in raw_hist:
                if it not in history:
                    history.append(it)

            # 2) effective_count 계산:
            #    - 충분하면 self.item_max_count
            #    - 부족하면 (len(history) - 1)  (최소 1 이상이라 가정)
            if len(history) >= self.item_max_count + 1:
                effective_count = self.item_max_count
            else:
                # 히스토리가 1개 이하라면 effective_count=1, 아니면 len(history)-1
                effective_count = max(len(history) - 1, 1)

            # 3) 마지막 (effective_count)개는 past, 그 뒤 하나는 target
            seq = history[-(effective_count + 1):]
            # past = seq[:-1]
            target = seq[-1]
            
            available_history = history[:-1]  # 정답 제외한 나머지
            # history 길이 제한
            if len(available_history) >= args.max_history_len:
                past = available_history[-args.max_history_len:]  # 최근 10개만
            else:
                past = available_history  # 전체 사용

            # 4) 임베딩／top-k 불러오기
            if ds_type == 'trn':
                emb_user = self.user_emb[user]
                emb_items = self.item_emb[past]
                topk_ids = self.topk_train.get(str(user), [])
            elif ds_type == 'val':
                emb_user = self.user_emb_val[user]
                emb_items = self.item_emb_val[past]
                topk_ids = self.topk_val.get(str(user), [])
            else:
                emb_user = self.user_emb_tst[user]
                emb_items = self.item_emb_tst[past]
                topk_ids = self.topk_tst.get(str(user), [])

            dataset += self._create_sample(
                user, past, target, topk_ids, ds_type, emb_user, emb_items
            )

        return dataset
    
    def _create_sample(self, user, past, target, topk_ids, ds_type, user_vec, item_vecs):
        message = 'user record: <USER_EMBED>'
        unknown_ids = []
        # Titles from id2title mapping
        for idx, it in enumerate(past):
            it = int(it)
            title = self.id2title.get(it, "unknown")
            message += f"\nitem record{idx+1}: <ITEM_EMBED{idx+1}> title{idx+1}: {title}"
        # Negative sampling
        negs = list(set(topk_ids) - set(past))
        negs = random.sample(negs, min(self.negative_count, len(negs)))
        neg_titles = []
        for n in negs:
            n = int(n)
            title = self.id2title.get(n, "unknown")
            if not isinstance(title, str):
                # print(f"[NaN Title Detected] ID: {n}, Raw title: {title} ({type(title)})")
                title = "unknown"
            neg_titles.append(title)
        # print('target', target)
        ans_title = self.id2title.get(target, "Unknown")
        candidates = neg_titles + [ans_title]
        random.shuffle(candidates)

        # print(candidates)
        safe_candidates = [str(c) if isinstance(c, str) else "Unknown" for c in candidates]
        # print("candidates",safe_candidates)
        message += f"\nWe have candidate items: {' || '.join(safe_candidates)}"
        if ds_type == 'trn':
            ans_list = random.sample(neg_titles, args.hit_rate_count-1) + [ans_title]
            random.shuffle(ans_list)
            # print(ans_list)
            message += f"\nThe answer is: <RESULT> {' || '.join(ans_list)}"
            prompt = f"<s>[INST] <<SYS>>{self.system_prompt}<</SYS>>{message}[/INST]"
            return [(user_vec, item_vecs, prompt)]
        else:
            message += "\nThe answer is: <RESULT>"
            prompt = f"<s>[INST] <<SYS>>{self.system_prompt}<</SYS>>{message}[/INST]"
            return [(user_vec, item_vecs, prompt, ans_title)]

    def prompt(self):
        trn, val, tst = self.load_data()
        return (
            TextDataset(self._build_dataset(trn, 'trn')),
            TextDataset(self._build_dataset(val, 'val')),
            TextDataset(self._build_dataset(tst, 'tst'))
        )
