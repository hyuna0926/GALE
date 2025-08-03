import argparse

def parse_configure():
    parser = argparse.ArgumentParser(description="explainer")
    parser.add_argument("--model", type=str, default="LightGCN", help="Model name")
    # parser.add_argument("--dataset", type=str, default="data", help="Dataset name")
    parser.add_argument("--batch_size", type=int, default=1024, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-6, help="Weight decay")
    parser.add_argument("--n_epochs", type=int, default=300, help="Number of epochs")
    parser.add_argument("--n_layers", type=int, default=4, help="Number of layers")
    parser.add_argument("--embedding_dim", type=int, default=64, help="GNN Embedding dimension")
    parser.add_argument("--gpu", type=str, default="1", help="gpu number")
    parser.add_argument("--category", type=str, default="Beauty", help="amazon category")
    parser.add_argument('--multi_gpu', action='store_true', help='멀티 GPU 사용 여부')
    parser.add_argument('--fp16', action='store_true',help='FP16 혼합 정밀도 학습 사용 여부')
    # 디버깅 관련 인자 
    parser.add_argument('--detect_anomaly', action='store_true',help='PyTorch 자동 에러 추적 활성화')

    # 메모리 관리 관련 인자
    parser.add_argument('--eval_chunk_size', type=int, default=1000,help='평가 시 사용할 청크 크기 (메모리 관리용)')

    # 조기 종료 관련 인자
    parser.add_argument('--patience', type=int, default=10,help='조기 종료를 위한 최대 인내심')

    # 추천 결과 관련 인자
    parser.add_argument('--top_k', type=int, default=30,help='추천 결과 생성 시 상위 K개 아이템')
    parser.add_argument('--local-rank', type=int, default=0,
                 help='(torchrun) local process rank for DistributedDataParallel')
    return parser.parse_args()
args = parse_configure()
