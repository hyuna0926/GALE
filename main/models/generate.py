import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from transformers import BitsAndBytesConfig
from parse import args
import math
import torch.distributed as dist

class PWLayer(nn.Module):
    """Single Parametric Whitening Layer"""
    def __init__(self, input_size, output_size, dropout=0.0):
        super(PWLayer, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.bias = nn.Parameter(torch.zeros(input_size), requires_grad=True) 
        self.lin = nn.Linear(input_size, output_size, bias=False)
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)

    def forward(self, x):
        return self.lin(self.dropout(x) - self.bias)

class MoEAdaptorLayer(nn.Module):
    """MoE-enhanced Adaptor
    입력 데이터에 대해 여러 전문가(Experts) 중 일부만 활성화시켜 효율성과 성능을 동시에 추구합니다.
    
    """
    def __init__(self, n_exps=args.moe, layers=[64, args.model_tensor], dropout=0.2, noise=True):
        super(MoEAdaptorLayer, self).__init__()
        self.n_exps = n_exps
        self.noisy_gating = noise
        self.experts = nn.ModuleList([PWLayer(layers[0], layers[1], dropout) for _ in range(n_exps)])
        self.w_gate = nn.Parameter(torch.zeros(layers[0], n_exps), requires_grad=True)
        self.w_noise = nn.Parameter(torch.zeros(layers[0], n_exps), requires_grad=True)
        self.device = None
        self.norm = nn.LayerNorm(layers[1])
        
    def noisy_top_k_gating(self, x, train, noise_epsilon=1e-2):
        if self.device is None:
            self.device = x.device
        x = x.to(self.device)
        w_gate = self.w_gate.to(self.device)
        # clean_logits = x @ self.w_gate
        clean_logits = x @ w_gate
        if self.noisy_gating and train:
            raw_noise_stddev = x @ self.w_noise
            noise_stddev = (F.softplus(raw_noise_stddev) + noise_epsilon)
            noisy_logits = clean_logits + (torch.randn_like(clean_logits).to(x.device) * noise_stddev)
            logits = noisy_logits
        else:
            logits = clean_logits
        gates = F.softmax(logits, dim=-1)
        return gates

    def forward(self, x):
        if self.device is None:
            self.device = x.device
        x = x.to(self.device)
        gates = self.noisy_top_k_gating(x, self.training)
        expert_outputs = [self.experts[i](x).unsqueeze(-2) for i in range(self.n_exps)]
        expert_outputs = torch.cat(expert_outputs, dim=-2)
        output = (gates.unsqueeze(-1) * expert_outputs).sum(dim=-2)
        output = self.norm(output)
        # 추가: 출력 벡터의 norm을 LLM 토큰 임베딩 평균 norm으로 스케일링
        if args.scale == 'scale':
            # print("scale 사용")
            current_norm = output.norm(dim=-1, keepdim=True)
            target_norm = 0.8  # LLM 토큰 임베딩의 평균 norm에 맞춤
            output = output * (target_norm / current_norm.clamp(min=1e-8))        
            return output
        else:
            # print("scale 미사용")
            return output
    
class SimpleBaselineMLP(nn.Module):
    """baseline MLP
    단일 linear layer로 구성된 가장 기본적인 baseline
    """
    def __init__(self, input_size=64, output_size=None, dropout=0.2):
        super(SimpleBaselineMLP, self).__init__()
        if output_size is None:
            output_size = args.model_tensor
            
        self.dropout = nn.Dropout(p=dropout)
        self.linear = nn.Linear(input_size, output_size, bias=True)
        self.norm = nn.LayerNorm(output_size)
        
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(self, x):
        x = self.dropout(x)
        x = self.linear(x)
        x = self.norm(x)
        
        # 추가: 출력 벡터의 norm을 LLM 토큰 임베딩 평균 norm으로 스케일링
        if args.scale == "scale":
            # print("scale 사용")
            current_norm = x.norm(dim=-1, keepdim=True)
            target_norm = 0.8
            x = x * (target_norm / current_norm.clamp(min=1e-8))
            return x
        else:
            # print("scale 미사용")
            return x
    
class Recommender(nn.Module):
    """
    추천 시스템 모델
    """
    def __init__(self, args, device, token_size=args.model_tensor, user_embed_size=64, item_embed_size=64):
        super(Recommender, self).__init__()
        from huggingface_hub import login
        login("###")
        
        model_name = args.model_name
        config = AutoConfig.from_pretrained(model_name)
        
        self.device = device
        self.model = AutoModelForCausalLM.from_pretrained(model_name, config=config, load_in_8bit=True, device_map={"": f"{self.device}"})
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        self.max_items = args.item_max_count
        additional_special_tokens = ["<USER_EMBED>"] + [f"<ITEM_EMBED{i}>" for i in range(1, self.max_items+1)] + ["<RESULT>"]
        special_tokens_dict = {"additional_special_tokens": additional_special_tokens}
        self.tokenizer.add_special_tokens(special_tokens_dict)
        self.tokenizer.add_special_tokens({"pad_token": "<pad>"})
        self.tokenizer.pad_token = "<pad>"
        self.model.resize_token_embeddings(len(self.tokenizer))
        if args.adapter == "MOE":
            print("MOE 사용")
            self.user_embedding_converter = MoEAdaptorLayer(n_exps=8, layers=[user_embed_size, token_size], dropout=0.2, noise=True).to(self.device)
            self.item_embedding_converter = MoEAdaptorLayer(n_exps=8, layers=[item_embed_size, token_size], dropout=0.2, noise=True).to(self.device)
        else:
            print("MLP 사용")
            self.user_embedding_converter = SimpleBaselineMLP(input_size=user_embed_size, output_size=args.model_tensor, dropout=0.2).to(self.device)
            self.item_embedding_converter = SimpleBaselineMLP(input_size=item_embed_size, output_size=args.model_tensor, dropout=0.2).to(self.device)
        self.embed_dim = self.model.config.hidden_size
        self.hidden_size = self.model.config.hidden_size
        print('embed_dim', self.embed_dim)
        print('hidden_size', self.hidden_size)

        self._step_counter = 0 
    def _injection_hook_qkv(self, layer_idx, proj_type, converted_user_embed, converted_item_embeddings, 
                            original_user_embed, original_item_embeddings,
                            user_embed_pos, item_embed_pos):
        """
        각 projection (q, k, v)에 대한 individual hook
        Layer progressive gate를 실시간 계산
        """
        def hook(module, inputs, output):
            # *** 수정: Float32로 계산하고 마지막에 원래 dtype으로 변환 ***
            original_dtype = output.dtype
            output = output.float()  # Float32로 변환
            output = output.clone()
            
            B, seq_len, hidden = output.shape
            device = output.device
            
            # 클로저에서 제공받은 변수 사용
            user_embed = converted_user_embed.to(device).float()  # Float32로 변환
            item_embed = converted_item_embeddings.to(device).float()  # Float32로 변환
            
            # Gate 계산용 원본 embedding (64차원)
            orig_user_embed = original_user_embed.to(device).float()  # Float32로 변환
            orig_item_embed = original_item_embeddings.to(device).float()  # Float32로 변환

            proj_u = user_embed  # Injection에는 변환된 값 사용
            proj_i = item_embed  # Injection에는 변환된 값 사용
            B_item, n_items, _ = item_embed.shape
            
            user_gate_value = torch.ones(B, 1, device=device, dtype=torch.float32)
            item_gate_value = torch.ones(B, n_items, device=device, dtype=torch.float32)
            # Scale factor 추가 - injection을 더 강하게!
            scale_factor = 1.0 if args.scale != "scale" else 10.0
            # User injection (Float32로 계산)
            for b_idx, t_idx in user_embed_pos.tolist():
                if 0 <= b_idx < B and 0 <= t_idx < seq_len:
                    before = output[b_idx, t_idx].norm().item()
                    
                    # *** 추가 Scale Factor 적용 ***
                    gate_val = user_gate_value[b_idx].item()
                    proj_norm = proj_u[b_idx].norm().item()
                    
                    
                    injection_value = scale_factor * user_gate_value[b_idx] * proj_u[b_idx]
                    injection_norm = injection_value.norm().item()
                    
                    output[b_idx, t_idx] += injection_value
                    after = output[b_idx, t_idx].norm().item()
                    
                    # 디버깅 정보 - 더 자세한 정보 출력
                    if layer_idx >=30 and proj_type == 'q' and b_idx == 0 and self._step_counter % 100 == 0 and dist.get_rank() == 0:
                        print(f"  Gate: {gate_val:.6f}, Scale: {scale_factor:.1f}, Proj_norm: {proj_norm:.6f}")
                        print(f"  Injection_norm: {injection_norm:.6f}")
                        print(f"  Before: {before:.6f}, After: {after:.6f}, Change: {after-before:.6f}")
                            
            # Item injection (Float32로 계산)
            for b in range(B):
                for i in range(n_items):
                    t_idx = item_embed_pos[b, i].item()
                    if 0 <= t_idx < seq_len and t_idx >= 0:
                        # Scale factor 적용
                        injection_value = scale_factor * item_gate_value[b, i] * proj_i[b, i]
                        output[b, t_idx] += injection_value
            
            # *** 수정: 마지막에 원래 dtype으로 변환 ***
            return output.to(original_dtype)
        
        return hook

    def forward(self, user_embedding, item_embeddings, input_text):
        """
        user_embedding:        [B, user_embed_size]
        item_embeddings:       [B, n_items, item_embed_size]
        input_text:            프롬프트 텍스트 (특수 토큰 포함)
        """
        # 모든 입력을 동일 디바이스로 이동
        user_embedding = user_embedding.to(self.device)
        item_embeddings = item_embeddings.to(self.device)
        current_step = self._step_counter

        # 1) 임베딩 변환 (half precision)
        converted_user_embedding = self.user_embedding_converter(user_embedding).half()
        converted_item_embeddings = self.item_embedding_converter(item_embeddings).half()

        # 2) 텍스트 토큰화 및 입력 임베딩 준비
        tokenized = self.tokenizer(input_text, padding=True, return_tensors="pt")
        tokenized = {k: v.to(self.device) for k, v in tokenized.items()}
        inputs_embeds = self.model.get_input_embeddings()(tokenized["input_ids"]).half()

        # 3) <USER_EMBED> 토큰 위치 찾아서 벡터화 대입
        user_tok_id = self.tokenizer.convert_tokens_to_ids("<USER_EMBED>")
        mask_u = tokenized["input_ids"] == user_tok_id
        b_u, t_u = mask_u.nonzero(as_tuple=True)
        inputs_embeds[b_u, t_u] = converted_user_embedding[b_u]

        # 4) <ITEM_EMBED{i}> 토큰 위치 & 대입
        B, L = tokenized["input_ids"].shape
        _, n_items, _ = converted_item_embeddings.shape
        user_embed_pos = torch.stack([b_u, t_u], dim=1).to(self.device)
        
        item_embed_pos = torch.full(
            (B, n_items), -1, dtype=torch.long, device=self.device
        )

        for i in range(n_items):
            tok = f"<ITEM_EMBED{i+1}>"
            tok_id = self.tokenizer.convert_tokens_to_ids(tok)
            mask_i = tokenized["input_ids"] == tok_id
            b_i, t_i = mask_i.nonzero(as_tuple=True)
            inputs_embeds[b_i, t_i] = converted_item_embeddings[b_i, i]
            item_embed_pos[b_i, i] = t_i

        # 5) <RESULT> 토큰 위치
        result_token_id = self.tokenizer.convert_tokens_to_ids("<RESULT>")
        result_positions = (tokenized['input_ids'] == result_token_id).nonzero()[:, 1]
        
        # 6) Hook 등록 & forward 실행
        hooks = []

        try:
            for layer_idx, layer in enumerate(self.model.model.layers):
                if layer_idx >= args.injection_layer-1: # 상위 layer에서만 gate 진행(0부터 시작해서 -1 된 값으로 진행)
                    h_q = layer.self_attn.q_proj.register_forward_hook(
                        self._injection_hook_qkv(
                            layer_idx, 'q',
                            converted_user_embedding, converted_item_embeddings,
                            user_embedding, item_embeddings,
                            user_embed_pos, item_embed_pos
                        )
                    )
                    h_k = layer.self_attn.k_proj.register_forward_hook(
                        self._injection_hook_qkv(
                            layer_idx, 'k',
                            converted_user_embedding, converted_item_embeddings,
                            user_embedding, item_embeddings,
                            user_embed_pos, item_embed_pos
                        )
                    )
                    h_v = layer.self_attn.v_proj.register_forward_hook(
                        self._injection_hook_qkv(
                            layer_idx, 'v',
                            converted_user_embedding, converted_item_embeddings,
                            user_embedding, item_embeddings,
                            user_embed_pos, item_embed_pos
                        )
                    )
                    hooks.extend([h_q, h_k, h_v])

            outputs = self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=tokenized["attention_mask"],
            )

        finally:
            for h in hooks:
                h.remove()
            self._step_counter += 1

        return tokenized["input_ids"], outputs, result_positions.flatten()
    
    def loss(self, input_ids, outputs, result_pos):
        """
        <RESULT> 토큰 이후의 토큰에 대해 CrossEntropyLoss를 계산합니다.
        """
        device = self.device
        interval = torch.arange(input_ids.shape[1]).to(device)
        mask = interval[None, :] < result_pos[:, None]
        input_ids = input_ids.to(device)
        mask = mask.to(device)
        input_ids[mask] = -100
        logits = outputs.logits.to(device)
        shift_labels = input_ids[:, 1:].contiguous().view(-1)
        shift_logits = logits[:, :-1, :].contiguous().view(-1, logits.size(-1))
        loss = nn.CrossEntropyLoss()(shift_logits, shift_labels)
        return loss
    
    def recommend(self, user_embedding, item_embeddings, input_text, max_new_tokens=100):
        """
        추천 결과 생성 (val/test 용)
        """
        user_embedding = user_embedding.to(self.device)
        item_embeddings = item_embeddings.to(self.device)

        # 1) 임베딩 변환
        converted_user_embedding = self.user_embedding_converter(user_embedding).half()
        converted_item_embeddings = self.item_embedding_converter(item_embeddings).half()

        # 2) 텍스트 토큰화 및 입력 임베딩 준비
        tokenized = self.tokenizer(input_text, padding=True, return_tensors="pt")
        tokenized = {k: v.to(self.device) for k, v in tokenized.items()}
        inputs_embeds = self.model.get_input_embeddings()(tokenized["input_ids"]).half()

        B, L = tokenized["input_ids"].shape
        _, n_items, _ = converted_item_embeddings.shape

        # 3) <USER_EMBED> 벡터화 대체
        user_tok_id = self.tokenizer.convert_tokens_to_ids("<USER_EMBED>")
        mask_u = tokenized["input_ids"] == user_tok_id
        b_u, t_u = mask_u.nonzero(as_tuple=True)
        inputs_embeds[b_u, t_u] = converted_user_embedding[b_u]
        user_embed_pos = torch.stack((b_u, t_u), dim=1).to(self.device)

        # 4) <ITEM_EMBED{i}> 대체 & 위치 기록
        item_embed_pos = torch.full(
            (B, n_items), -1, dtype=torch.long, device=self.device
        )
        for i in range(n_items):
            tok_id = self.tokenizer.convert_tokens_to_ids(f"<ITEM_EMBED{i+1}>")
            mask_i = tokenized["input_ids"] == tok_id
            b_i, t_i = mask_i.nonzero(as_tuple=True)
            inputs_embeds[b_i, t_i] = converted_item_embeddings[b_i, i]
            item_embed_pos[b_i, i] = t_i

        # 5) <ITEM_EMBED> 토큰이 단 하나면, 아이템 임베딩 평균으로 대체
        for b in range(B):
            valid = item_embed_pos[b] != -1
            if valid.sum().item() == 1:
                pos = item_embed_pos[b, valid.nonzero(as_tuple=False).squeeze()]
                agg = converted_item_embeddings[b].mean(dim=0)
                inputs_embeds[b, pos] = agg

        # 6) Hook 등록 및 generate 호출
        hooks = []

        try:
            for layer_idx, layer in enumerate(self.model.model.layers):
                if layer_idx >= 2: # 상위 layer에서만 gate 진행
                    # Hook 등록 시 user_gates, item_gates 제거!
                    h_q = layer.self_attn.q_proj.register_forward_hook(
                        self._injection_hook_qkv(
                            layer_idx, 'q',
                            converted_user_embedding, converted_item_embeddings,
                            user_embedding, item_embeddings,
                            user_embed_pos, item_embed_pos
                        )
                    )
                    h_k = layer.self_attn.k_proj.register_forward_hook(
                        self._injection_hook_qkv(
                            layer_idx, 'k',
                            converted_user_embedding, converted_item_embeddings,
                            user_embedding, item_embeddings,
                            user_embed_pos, item_embed_pos
                        )
                    )
                    h_v = layer.self_attn.v_proj.register_forward_hook(
                        self._injection_hook_qkv(
                            layer_idx, 'v',
                            converted_user_embedding, converted_item_embeddings,
                            user_embedding, item_embeddings,
                            user_embed_pos, item_embed_pos
                        )
                    )
                    hooks.extend([h_q, h_k, h_v])

            outputs = self.model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=tokenized["attention_mask"],
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        finally:
            for h in hooks:
                h.remove()
            # step_counter 증가 추가
            self._step_counter += 1
        # 7) 결과 디코딩
        output_text = self.tokenizer.batch_decode(outputs, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        return output_text
