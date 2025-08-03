import torch, pickle
import numpy as np

class Metric(object):
    def __init__(self):
        self.metrics = ["recall", "ndcg", "precision", "mrr", "hit"]
        # self.k = [30]
        self.k = [1,30]

    def recall(self, test_data, r, k): # K개의 추천 중 실제 정답(ground truth)이 얼마나 포함되었는지
        right_pred = r[:, :k].sum(1)
        recall_n = np.array([len(test_data[i]) for i in range(len(test_data))])
        recall = np.sum(right_pred / recall_n)
        return recall
    
    def hit(self, test_data, r, k):  # Top-K 추천 안에 정답이 하나라도 있으면 Hit
        hits = (r[:, :k].sum(1) > 0).astype(int)
        hit_score = np.sum(hits) 
        return hit_score
    
    def precision(self, r, k): # K개의 추천 중 실제 정답의 비율
        right_pred = r[:, :k].sum(1)
        precis_n = k
        precision = np.sum(right_pred) / precis_n
        return precision

    def mrr(self, r, k): # 추천된 아이템 중 첫 번째 정답이 얼마나 높은 순위에 있는지
        pred_data = r[:, :k]
        scores = 1.0 / np.arange(1, k + 1)
        pred_data = pred_data * scores
        pred_data = pred_data.sum(1)
        return np.sum(pred_data)

    def ndcg(self, test_data, r, k): # 	추천된 순위에 따라 중요도를 고려한 정답 포함 여부
        assert len(r) == len(test_data)
        pred_data = r[:, :k]

        test_matrix = np.zeros((len(pred_data), k))
        for i, items in enumerate(test_data):
            length = k if k <= len(items) else len(items)
            test_matrix[i, :length] = 1
        max_r = test_matrix
        idcg = np.sum(max_r * 1.0 / np.log2(np.arange(2, k + 2)), axis=1)
        dcg = pred_data * (1.0 / np.log2(np.arange(2, k + 2)))
        dcg = np.sum(dcg, axis=1)
        idcg[idcg == 0.0] = 1.0
        ndcg = dcg / idcg
        ndcg[np.isnan(ndcg)] = 0.0
        return np.sum(ndcg)

    def get_label(self, test_data, pred_data):
        """
        Converts the ground truth data and predicted data into a binary format for evaluation.
        """
        r = []
        for i in range(len(test_data)):
            ground_true = test_data[i]
            predict_topk = pred_data[i]
            pred = list(map(lambda x: x in ground_true, predict_topk))
            pred = np.array(pred).astype("float")
            r.append(pred)
        return np.array(r).astype("float")

    def eval_batch(self, data, topks):
        sorted_items = data[0].numpy()
        ground_true = data[1]
        r = self.get_label(ground_true, sorted_items)

        result = {}
        for metric in self.metrics:
            result[metric] = []

        for k in topks:
            for metric in result:
                if metric == "recall":
                    result[metric].append(self.recall(ground_true, r, k))
                if metric == "ndcg":
                    result[metric].append(self.ndcg(ground_true, r, k))
                if metric == "precision":
                    result[metric].append(self.precision(r, k))
                if metric == "mrr":
                    result[metric].append(self.mrr(r, k))
                if metric == "hit":
                    result[metric].append(self.hit(ground_true, r, k))  # ← 추가된 부분

        for metric in result:
            result[metric] = np.array(result[metric])

        return result

    def eval(self, model, dataloader, ground_true):
        result = {}
        for metric in self.metrics:
            result[metric] = np.zeros(len(self.k))

        batch_ratings = []  
        batch_user_ids = []
        ground_truths = []
        test_user_count = 0
        test_user_num = len(dataloader.dataset.user_list)
        for _, tem in enumerate(dataloader):
            if not isinstance(tem, list):
                tem = [tem]
            test_user = tem[0].numpy().tolist()
            batch_user_ids.extend(test_user) 
            batch_data = list(map(lambda x: x.long(), tem))
            # predict result
            with torch.no_grad():
                batch_pred, top_items= model.full_predict(batch_data)
            test_user_count += batch_pred.shape[0]
            batch_ratings.append(top_items.cpu())
            # ground truth
            ground_truth = []
            for user_idx in test_user:
                ground_truth.append(ground_true[user_idx])
            ground_truths.append(ground_truth)
        assert test_user_count == test_user_num

        # 계산에 사용할 형태로 batch_ratings를 이어 붙임 (list of Tensor -> 하나의 Tensor)
        all_ratings = torch.cat(batch_ratings, dim=0)

        # calculate metrics
        data_pair = zip(batch_ratings, ground_truths)
        eval_results = []
        for _data in data_pair:
            eval_results.append(self.eval_batch(_data, self.k))
        for batch_result in eval_results:
            for metric in self.metrics:
                result[metric] += batch_result[metric] / test_user_num

        # --- 사용자별 top-k 추천 결과 딕셔너리 생성 ---
        # batch_user_ids와 이어 붙인 all_ratings를 이용해서 생성
        # topk_dict = {}
        # # all_ratings: shape = [전체 사용자 수, k]
        # all_ratings_np = all_ratings.numpy()
        # for idx, user in enumerate(batch_user_ids):
        #     topk_dict[user] = all_ratings_np[idx].tolist()
        
        # print(f"[DEBUG] total users: {len(batch_user_ids)}, top-k rows: {all_ratings_np.shape[0]}")
        # for idx, user in enumerate(batch_user_ids):
        #     topk_dict[user] = all_ratings_np[idx].tolist()

        # print("[DEBUG] topk_dict sample:", dict(list(topk_dict.items())[:3]))  # 앞에 몇 개만 출력

        return result#, topk_dict