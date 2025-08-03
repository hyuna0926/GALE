[models]
- lightgcn.py: Contains the LightGCN model implementation.

[utils]
- data_handler.py: Generates user-item interaction data and sparse matrix representations.
- metrics.py: Evaluates how accurately the model makes recommendations, helping assess the reliability of user-item embeddings.
- parse.py: Handles parameter configurations.

[main]
- train_encoder.py: Extracts user-item embedding values and recommendation candidates.