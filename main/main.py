import os
import pickle
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from models.generate import Recommender
from peft import get_peft_model, LoraConfig, TaskType
import random
import numpy as np
from tqdm import tqdm
from utils.data_handler import DataHandler, collate_fn
from parse import args
from utils.evaluate import evaluate_recommendation, log_epoch_metrics
import gc
from pathlib import Path

torch.cuda.empty_cache()


def set_seed(seed=42, local_rank=0):
    """모든 random seed를 고정하는 함수"""
    # Python random 모듈
    random.seed(seed + local_rank)
    
    # NumPy random
    np.random.seed(seed + local_rank)
    
    # PyTorch random
    torch.manual_seed(seed + local_rank)
    torch.cuda.manual_seed(seed + local_rank)
    torch.cuda.manual_seed_all(seed + local_rank)  # 멀티 GPU 환경
    
    # CUDA 관련 재현성 설정
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Python 해시 randomization 방지
    os.environ['PYTHONHASHSEED'] = str(seed + local_rank)

# 재귀적으로 텐서를 detach하는 함수
def recursive_detach(data):
    if torch.is_tensor(data):
        return data.detach()
    elif isinstance(data, list):
        return [recursive_detach(x) for x in data]
    elif isinstance(data, tuple):
        return tuple(recursive_detach(x) for x in data)
    elif isinstance(data, dict):
        return {k: recursive_detach(v) for k, v in data.items()}
    return data

# 데이터셋 래퍼: __getitem__에서 모든 텐서를 detach
class DetachDataset(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
    def __getitem__(self, index):
        data = self.dataset[index]
        return recursive_detach(data)
    def __len__(self):
        return len(self.dataset)
    
    
class LLM_EMB:
    def __init__(self, device, local_rank):
        self.device = device
        self.local_rank = local_rank
        
        # 3. 모델을 해당 GPU로 옮기고 DDP 래핑
        model = Recommender(args, device=self.device).to(self.device)
        
        # ✅ LoRA 설정
        if args.model_name == "microsoft/Phi-4-mini-instruct":
            lora_config = LoraConfig(
                r=8,
                lora_alpha=16,
                target_modules=["qkv_proj"],  
                lora_dropout=0.1,
                bias="none",
            )
        else:
            lora_config = LoraConfig(
                r=8,
                lora_alpha=16,
                target_modules=["q_proj", "k_proj", "v_proj"],  
                lora_dropout=0.1,
                bias="none",
            )
            
        # ✅ 모델에 LoRA 적용 - DDP로 감싸기 전에 먼저 적용
        model = get_peft_model(model, lora_config)
        
        # DDP로 모델 감싸기
        self.model = DDP(model, device_ids=[local_rank], output_device=local_rank)
        
        if dist.get_rank() == 0:
            self.model.module.print_trainable_parameters()
        
        self.data_handler = DataHandler(args)
        train_dataset, val_dataset, test_dataset = self.data_handler.prompt()

        train_dataset = DetachDataset(train_dataset)
        val_dataset = DetachDataset(val_dataset)
        test_dataset = DetachDataset(test_dataset)

        workers = 0
        train_sampler = DistributedSampler(train_dataset, shuffle=True, seed=args.seed)
        self.trn_loader = DataLoader(train_dataset,
                                     batch_size=args.batch_size,
                                     sampler=train_sampler,
                                     num_workers=workers,
                                     collate_fn=collate_fn)
        val_sampler = DistributedSampler(val_dataset, shuffle=False, seed=args.seed)
        self.val_loader = DataLoader(val_dataset,
                                     batch_size=args.batch_size,
                                     sampler=val_sampler,
                                     num_workers=workers,
                                     collate_fn=collate_fn)
        test_sampler = DistributedSampler(test_dataset, shuffle=False, seed=args.seed)
        self.tst_loader = DataLoader(test_dataset,
                                     batch_size=args.batch_size,
                                     sampler=test_sampler,
                                     num_workers=workers,
                                     drop_last=False,
                                     collate_fn=collate_fn)
        self.total_item = self.data_handler.get_all_items() 

        self.result_dir = Path(f"../result/{args.category}/{args.result}")
        if dist.get_rank() == 0:
            self.result_dir.mkdir(exist_ok=True, parents=True)
        dist.barrier()  # 디렉토리 생성 동기화
        
        self.user_embedding_converter_path = self.result_dir / f"user_converter_{args.best_epoch}.pkl"
        self.item_embedding_converter_path = self.result_dir / f"item_converter_{args.best_epoch}.pkl"
        self.tst_predictions_path = self.result_dir / f"tst_predictions_{args.best_epoch}.pkl"
        self.tst_references_path = self.result_dir / "tst_references.pkl"
        self.tst_candidates_path = self.result_dir / "tst_candidates.pkl"
        self.metrics_csv = self.result_dir / "epoch_metrics.csv"

    def train(self):
        # 체크포인트 경로
        checkpoint_path = self.result_dir / f"best_model_{args.best_epoch}.pth"
        if checkpoint_path.exists():
            if dist.get_rank() == 0:
                print("Resuming training from checkpoint...")
                
            # 모델 로드 - DDP에서는 module에 접근
            state_dict = torch.load(checkpoint_path, map_location=self.device)
            if isinstance(self.model, DDP):
                self.model.module.load_state_dict(state_dict)
            else:
                self.model.load_state_dict(state_dict)
                
            # 컨버터 로드
            if isinstance(self.model, DDP):
                self.model.module.user_embedding_converter.load_state_dict(
                    torch.load(self.user_embedding_converter_path, map_location=self.device)
                )
                self.model.module.item_embedding_converter.load_state_dict(
                    torch.load(self.item_embedding_converter_path, map_location=self.device)
                )
            else:
                self.model.user_embedding_converter.load_state_dict(
                    torch.load(self.user_embedding_converter_path, map_location=self.device)
                )
                self.model.item_embedding_converter.load_state_dict(
                    torch.load(self.item_embedding_converter_path, map_location=self.device)
                )

        # DDP에서는 module에 접근하여 파라미터를 가져옴
        if isinstance(self.model, DDP):
            optimizer = torch.optim.AdamW(self.model.module.parameters(), lr=args.lr, weight_decay=1e-5)
        else:
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=args.lr, weight_decay=1e-5)
            
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2, verbose=True)
        grad_accum_steps = 4

        for epoch in range(args.epochs):
            # sampler에 epoch 전달 (shuffle 재시작)
            self.trn_loader.sampler.set_epoch(epoch)
            self.model.train()
            total_loss = 0.0

            for i, batch in enumerate(self.trn_loader):
                user_embed, item_embed, input_text = batch
                
                if i == 0 and dist.get_rank() == 0:  # 랭크 0에서만 출력
                    print("user embed size: ", user_embed.size(), user_embed.dim())
                    print("item embed size: ", item_embed.size(), item_embed.dim())

                # 데이터를 현재 디바이스로 이동
                user_embed = user_embed.to(self.device)
                item_embed = item_embed.to(self.device)
                
                # input_text 처리
                if isinstance(input_text, torch.Tensor):
                    input_text = input_text.to(self.device)

                with torch.amp.autocast("cuda", enabled=True):
                    # DDP에서는 .module을 통해 원래 모델에 접근
                    if isinstance(self.model, DDP):
                        input_ids, outputs, result_positions = self.model.module.forward(user_embed, item_embed, input_text)
                    else:
                        input_ids, outputs, result_positions = self.model.forward(user_embed, item_embed, input_text)
                    
                    # 생성된 텐서들을 현재 디바이스로 명시적으로 이동
                    input_ids = input_ids.to(self.device)
                    # outputs가 텐서라면 디바이스 이동
                    if isinstance(outputs, torch.Tensor):
                        outputs = outputs.to(self.device)
                    result_positions = result_positions.to(self.device)
                    
                    # loss 계산
                    if isinstance(self.model, DDP):
                        loss = self.model.module.loss(input_ids, outputs, result_positions)
                    else:
                        loss = self.model.loss(input_ids, outputs, result_positions)
                    
                    loss = loss / grad_accum_steps

                loss.backward()

                if (i + 1) % grad_accum_steps == 0 or (i + 1) == len(self.trn_loader):
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad()

                total_loss += loss.item() * grad_accum_steps

                if i % 100 == 0 and i != 0 and dist.get_rank() == 0:  # 랭크 0에서만 출력
                    print(f"Epoch [{epoch+1}/{args.epochs}], Step [{i}/{len(self.trn_loader)}], Loss: {loss.item() * grad_accum_steps:.4f}")
                    if epoch + 1 == 1 and i == 100:
                        print("input text", input_text)
                        
                del user_embed, item_embed, input_ids, outputs, result_positions, loss

            # 모든 프로세서에서 loss 평균 계산
            avg_loss = total_loss / len(self.trn_loader)
            
            # 랭크 0에서만 결과 저장 및 출력
            if dist.get_rank() == 0:
                print(f"Epoch [{epoch+1}/{args.epochs}], Average Loss: {avg_loss:.4f}")
                
                # 저장 로직
                if isinstance(self.model, DDP):
                    torch.save(self.model.module.user_embedding_converter.state_dict(), 
                              self.result_dir / f"user_converter_{epoch+1}.pkl")
                    torch.save(self.model.module.item_embedding_converter.state_dict(), 
                              self.result_dir / f"item_converter_{epoch+1}.pkl")
                    torch.save(self.model.module.state_dict(), 
                              self.result_dir / f"best_model_{epoch+1}.pth")
                else:
                    torch.save(self.model.user_embedding_converter.state_dict(), 
                              self.result_dir / f"user_converter_{epoch+1}.pkl")
                    torch.save(self.model.item_embedding_converter.state_dict(), 
                              self.result_dir / f"item_converter_{epoch+1}.pkl")
                    torch.save(self.model.state_dict(), 
                              self.result_dir / f"best_model_{epoch+1}.pth")
                
                val_metrics = self.validate()
                log_epoch_metrics(epoch+1, val_metrics, self.metrics_csv)
                current_hit = val_metrics[f'Hit@{args.hit_rate_count}']
                print(f"Validation Epoch {epoch+1}: Hit@{args.hit_rate_count}: {current_hit}")
                scheduler.step(current_hit)
            
            # 다른 프로세스들이 대기
            dist.barrier()
            
            gc.collect()
            torch.cuda.empty_cache()

    def validate(self):
        self.model.eval()
        local_predictions, local_references, local_candidates = [], [], []

        with torch.no_grad():
            for i, batch in enumerate(self.val_loader):
                user_embed, item_embed, input_text, answer = batch
                user_embed = user_embed.to(self.device)
                item_embed = item_embed.to(self.device)
                if isinstance(input_text, torch.Tensor):
                    input_text = input_text.to(self.device)

                # DDP에서는 .module을 통해 원래 모델에 접근
                if isinstance(self.model, DDP):
                    outputs = self.model.module.recommend(user_embed, item_embed, input_text, max_new_tokens=100)
                else:
                    outputs = self.model.recommend(user_embed, item_embed, input_text, max_new_tokens=100)

                for txt in input_text:
                    candidate_list = None
                    for line in txt.splitlines():
                        if "candidate items: " in line:
                            cand_str = line.split("candidate items: ")[1].strip()
                            candidate_list = cand_str.split(" || ")
                            break
                    local_candidates.append(candidate_list)

                if i % 10 == 0 and dist.get_rank() == 0:  # 랭크 0에서만 출력
                    print(f"[Batch {i}]")
                    for j, (pred, ref) in enumerate(zip(outputs, answer)):
                        if j >= len(local_candidates):
                            break
                        print(f"Prediction: {pred}")
                        print(f"Reference: {ref}")
                        print(f"Candidate: {local_candidates[-1]}")  # 가장 최근에 추가된 candidate 사용
                        print("-" * 40)

                local_predictions.extend(outputs)
                local_references.extend(answer)

        # 모든 프로세스의 결과 모으기
        all_predictions = [None for _ in range(dist.get_world_size())]
        all_references = [None for _ in range(dist.get_world_size())]
        all_candidates = [None for _ in range(dist.get_world_size())]
        
        dist.all_gather_object(all_predictions, local_predictions)
        dist.all_gather_object(all_references, local_references)
        dist.all_gather_object(all_candidates, local_candidates)
        
        # 랭크 0에서만 결과 처리
        if dist.get_rank() == 0:
            # 결과 병합
            predictions = []
            references = []
            candidates = []
            
            for p in all_predictions:
                predictions.extend(p)
            for r in all_references:
                references.extend(r)
            for c in all_candidates:
                candidates.extend(c)
                
            metrics = evaluate_recommendation(predictions, references, candidates, self.total_item)
            return metrics
        else:
            return {}  # 다른 랭크는 빈 딕셔너리 반환
        
    def evaluate(self):
        import time
        start_time = time.time()
        
        model_path = self.result_dir / f"best_model_{args.best_epoch}.pth"
        
        # 모델 로드 - DDP에서는 module에 접근
        state_dict = torch.load(model_path, map_location=self.device)
        if isinstance(self.model, DDP):
            self.model.module.load_state_dict(state_dict,  strict=False)
        else:
            self.model.load_state_dict(state_dict,  strict=False)
            
        if dist.get_rank() == 0:
            print('model_path:', model_path)
            model_load_time = time.time()
            print(f"모델 로딩 완료: {model_load_time - start_time:.2f}초")
        
        # 컨버터 로드
        if isinstance(self.model, DDP):
            self.model.module.user_embedding_converter.load_state_dict(
                torch.load(self.user_embedding_converter_path, map_location=self.device)
            )
            self.model.module.item_embedding_converter.load_state_dict(
                torch.load(self.item_embedding_converter_path, map_location=self.device)
            )
        else:
            self.model.user_embedding_converter.load_state_dict(
                torch.load(self.user_embedding_converter_path, map_location=self.device)
            )
            self.model.item_embedding_converter.load_state_dict(
                torch.load(self.item_embedding_converter_path, map_location=self.device)
            )

        self.model.eval()
        local_predictions, local_references, local_candidates = [], [], []
        
        if dist.get_rank() == 0:
            inference_start_time = time.time()
            print(f"추론 시작...")

        with torch.no_grad():
            for i, batch in enumerate(self.tst_loader):
                batch_start_time = time.time()
                
                user_embed, item_embed, input_text, answer = batch
                user_embed = user_embed.to(self.device)
                item_embed = item_embed.to(self.device)
                if isinstance(input_text, torch.Tensor):
                    input_text = input_text.to(self.device)

                # DDP에서는 .module을 통해 원래 모델에 접근
                if isinstance(self.model, DDP):
                    outputs = self.model.module.recommend(user_embed, item_embed, input_text, max_new_tokens=100)
                else:
                    outputs = self.model.recommend(user_embed, item_embed, input_text, max_new_tokens=100)

                # 현재까지 누적 개수 출력
                if i % 10 == 0 and dist.get_rank() == 0:  # 랭크 0에서만 출력
                    batch_time = time.time() - batch_start_time
                    print(f"[Batch {i}] 이번 배치 처리시간: {batch_time:.2f}초")
                    for j, (pred, ref) in enumerate(zip(outputs[:2], answer[:2])):  # 처음 2개만 출력
                        print(f"  예측 {j+1}: {pred}")
                        print(f"  정답 {j+1}: {ref}")
                    print("-" * 40)

                local_predictions.extend(outputs)
                local_references.extend(answer)

                for txt in input_text:
                    candidate_list = None
                    for line in txt.splitlines():
                        if "candidate items: " in line:
                            cand_str = line.split("candidate items: ")[1].strip()
                            candidate_list = cand_str.split(" || ")
                            break
                    local_candidates.append(candidate_list)
        
        # 로컬 결과 처리 완료
        if dist.get_rank() == 0:
            inference_end_time = time.time()
            print(f"\n추론 완료: {inference_end_time - inference_start_time:.2f}초")
        
        # 모든 프로세스의 결과 모으기
        all_predictions = [None for _ in range(dist.get_world_size())]
        all_references = [None for _ in range(dist.get_world_size())]
        all_candidates = [None for _ in range(dist.get_world_size())]
        
        dist.all_gather_object(all_predictions, local_predictions)
        dist.all_gather_object(all_references, local_references)
        dist.all_gather_object(all_candidates, local_candidates)
        
        # 랭크 0에서만 결과 저장
        if dist.get_rank() == 0:
            # 결과 병합
            predictions = []
            references = []
            candidates = []
            
            for p in all_predictions:
                predictions.extend(p)
            for r in all_references:
                references.extend(r)
            for c in all_candidates:
                candidates.extend(c)
            
            print(f"전체 결과 수집 완료: 예측 {len(predictions)}개")
            
            with open(self.tst_predictions_path, "wb") as f:
                pickle.dump(predictions, f)
            with open(self.tst_references_path, "wb") as f:
                pickle.dump(references, f)
            with open(self.tst_candidates_path, "wb") as f:
                pickle.dump(candidates, f)
                
            print(f"\n결과 파일 저장 완료:")
            print(f"  예측: {self.tst_predictions_path}")
            print(f"  정답: {self.tst_references_path}")
            print(f"  후보: {self.tst_candidates_path}")
            
            save_end_time = time.time()
            print(f"파일 저장 시간: {save_end_time - inference_end_time:.2f}초")
                
            metrics = evaluate_recommendation(predictions, references, candidates, self.total_item)
            print("test: ", metrics)
            log_epoch_metrics(f"{args.test_result}", metrics, self.metrics_csv)
            
            total_time = time.time() - start_time
            print(f"\n=== 전체 실행 시간 요약 ===")
            print(f"모델 로딩: {model_load_time - start_time:.2f}초")
            print(f"추론: {inference_end_time - inference_start_time:.2f}초")
            print(f"파일 저장: {save_end_time - inference_end_time:.2f}초")
            print(f"전체 시간: {total_time:.2f}초 ({total_time/60:.1f}분)")
            print(f"Evaluation complete. Results saved to {self.result_dir}")
    # def evaluate(self):
    #     model_path = self.result_dir / f"best_model_{args.best_epoch}.pth"
        
    #     # 모델 로드 - DDP에서는 module에 접근
    #     state_dict = torch.load(model_path, map_location=self.device)
    #     if isinstance(self.model, DDP):
    #         self.model.module.load_state_dict(state_dict,  strict=False)
    #     else:
    #         self.model.load_state_dict(state_dict,  strict=False)
            
    #     if dist.get_rank() == 0:
    #         print('model_path:', model_path)
        
    #     # 컨버터 로드
    #     if isinstance(self.model, DDP):
    #         self.model.module.user_embedding_converter.load_state_dict(
    #             torch.load(self.user_embedding_converter_path, map_location=self.device)
    #         )
    #         self.model.module.item_embedding_converter.load_state_dict(
    #             torch.load(self.item_embedding_converter_path, map_location=self.device)
    #         )
    #     else:
    #         self.model.user_embedding_converter.load_state_dict(
    #             torch.load(self.user_embedding_converter_path, map_location=self.device)
    #         )
    #         self.model.item_embedding_converter.load_state_dict(
    #             torch.load(self.item_embedding_converter_path, map_location=self.device)
    #         )

    #     self.model.eval()
    #     local_predictions, local_references, local_candidates = [], [], []

    #     with torch.no_grad():
    #         for i, batch in enumerate(self.tst_loader):
    #             user_embed, item_embed, input_text, answer = batch
    #             user_embed = user_embed.to(self.device)
    #             item_embed = item_embed.to(self.device)
    #             if isinstance(input_text, torch.Tensor):
    #                 input_text = input_text.to(self.device)

    #             # DDP에서는 .module을 통해 원래 모델에 접근
    #             if isinstance(self.model, DDP):
    #                 outputs = self.model.module.recommend(user_embed, item_embed, input_text, max_new_tokens=100)
    #             else:
    #                 outputs = self.model.recommend(user_embed, item_embed, input_text, max_new_tokens=100)

    #             if i % 10 == 0 and dist.get_rank() == 0:  # 랭크 0에서만 출력
    #                 print(f"[Batch {i}]")
    #                 for pred, ref in zip(outputs, answer):
    #                     print(f"Prediction: {pred}")
    #                     print(f"Reference: {ref}")
    #                     print("-" * 40)

    #             local_predictions.extend(outputs)
    #             local_references.extend(answer)

    #             for txt in input_text:
    #                 candidate_list = None
    #                 for line in txt.splitlines():
    #                     if "candidate items: " in line:
    #                         cand_str = line.split("candidate items: ")[1].strip()
    #                         candidate_list = cand_str.split(" || ")
    #                         break
    #                 local_candidates.append(candidate_list)
        
    #     # 모든 프로세스의 결과 모으기
    #     all_predictions = [None for _ in range(dist.get_world_size())]
    #     all_references = [None for _ in range(dist.get_world_size())]
    #     all_candidates = [None for _ in range(dist.get_world_size())]
        
    #     dist.all_gather_object(all_predictions, local_predictions)
    #     dist.all_gather_object(all_references, local_references)
    #     dist.all_gather_object(all_candidates, local_candidates)
        
    #     # 랭크 0에서만 결과 저장
    #     if dist.get_rank() == 0:
    #         # 결과 병합
    #         predictions = []
    #         references = []
    #         candidates = []
            
    #         for p in all_predictions:
    #             predictions.extend(p)
    #         for r in all_references:
    #             references.extend(r)
    #         for c in all_candidates:
    #             candidates.extend(c)
                
    #         with open(self.tst_predictions_path, "wb") as f:
    #             pickle.dump(predictions, f)
    #         with open(self.tst_references_path, "wb") as f:
    #             pickle.dump(references, f)
    #         with open(self.tst_candidates_path, "wb") as f:
    #             pickle.dump(candidates, f)
    #         metrics = evaluate_recommendation(predictions, references, candidates, self.total_item)
    #         print("test: ", metrics)
    #         log_epoch_metrics(f"{args.test_result}", metrics, self.metrics_csv)
    #         print(f"Evaluation complete. Results saved to {self.result_dir}")


def main():
    # 1. 프로세스별 GPU 할당
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    # 2. 분산 초기화 (NCCL 백엔드)
    dist.init_process_group(backend="nccl")
    
    if dist.get_rank() == 0:
        print(f"Using device: {device}")
        print(f"World size: {dist.get_world_size()}")
 
    set_seed(args.seed, local_rank)

    rec_sys = LLM_EMB(device, local_rank)

    if args.mode == "finetune":
        if dist.get_rank() == 0:
            print("Finetuning model...")
        rec_sys.train()
    elif args.mode == "recommend":
        if dist.get_rank() == 0:
            print("Generating recommendations...")
        rec_sys.evaluate()
    
    # 분산 처리 종료
    dist.destroy_process_group()

if __name__=="__main__":
    main()