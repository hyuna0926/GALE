import re
import os
import pandas as pd
from parse import args


def flatten_list(lst):
    """
    Utility to flatten one level of nesting for lists or tuples.
    """
    flat = []
    for el in lst:
        if isinstance(el, (list, tuple)):
            flat.extend(el)
        else:
            flat.append(el)
    return flat


def clean_item(text):
    # Tensor → string 변환 시도
    if hasattr(text, 'item'):
        text = str(text.item())
    elif hasattr(text, 'tolist'):
        text = str(text.tolist())
    elif not isinstance(text, str):
        text = str(text)

    text = text.strip()
    # # [/SYS] 같은 토큰 제거
    # text = re.sub(r"\[/[A-Z]+\]", "", text)
    # # HTML entity 정리
    # text = text.replace('&ndash;', '–').replace('&quot;', '"')
    # # 요청한 특수 토큰 제거
    # text = re.sub(r'(<<INST]|<<SYS>>|]\[INST|\\/rossocket>)', '', text)
    return text.strip()


def evaluate_recommendation(preds, refs, cans, total_item):
    print("계산시작")
    # Batch 크기에 따라 리스트가 중첩(nested)될 수 있어, 1단계 flatten
    preds = flatten_list(preds)
    refs  = flatten_list(refs)
    cans_flat = []
    for c in cans:
        # 각 배치의 후보 리스트를 그대로 사용
        if isinstance(c, (list, tuple)):
            cans_flat.append(c)
        else:
            cans_flat.append([c])

    hit_x_count = 0
    valid_preds = []
    total_preds = []

    # 전체 아이템도 전처리
    total_item_cleaned = set(clean_item(item) for item in total_item)

    # 예측문자열 전처리
    preds_clean = [p.split('[/INST]')[0] for p in preds]

    for pred_str, ref, can in zip(preds_clean, refs, cans_flat):
        items = [clean_item(it) for it in pred_str.split('||') if it.strip()]
        ref_clean = clean_item(ref)

        # Hitx: 순수 문자열 내 포함 여부
        hit_x = ref_clean in clean_item(pred_str)
        hit_x_count += int(hit_x)

        # 전체 아이템 내 예측 체크
        total_preds.append(any(item in total_item_cleaned for item in items))

    N = len(preds_clean)
    print("계산끝")
    print('hit:', round(hit_x_count / N, 4))
    print('AllPredsInCandidate:', round(sum(valid_preds) / N, 4))
    return {
        f"Hitx@{args.hit_rate_count}":     round(hit_x_count / N, 4),
        "AllPredsInTotal":                 round(sum(total_preds) / N, 4)
    }


def log_epoch_metrics(epoch, metrics, csv_path):
    """
    epoch: 현재 epoch 번호
    metrics: evaluate_recommendation 반환 dict
    csv_path: 저장할 CSV 파일 경로
    """
    # Print available keys for debugging
    print(f"Available metrics keys: {list(metrics.keys())}")
    
    # Create data dictionary with safe access to metrics
    data = {
        "epoch": [epoch],
        f"Hitx_at_{args.hit_rate_count}":    [metrics.get(f"Hitx@{args.hit_rate_count}", 0.0)],
        "AllPredsInTotal":                   [metrics.get("AllPredsInTotal", 0.0)]
    }
    
    df = pd.DataFrame(data)
    print("데이터 결과 저장완료")
    if os.path.exists(csv_path):
        df.to_csv(csv_path, mode="a", header=False, index=False)
    else:
        df.to_csv(csv_path, mode="w", header=True, index=False)
