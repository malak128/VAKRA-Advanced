---
tags:
- sentence-transformers
- sentence-similarity
- feature-extraction
- dense
- generated_from_trainer
- dataset_size:1800
- loss:MultipleNegativesRankingLoss
base_model: BAAI/bge-small-en-v1.5
widget:
- source_sentence: Where is the place that menu with ID 12472 was created for?
  sentences:
  - 'get location by menu id. Retrieves the location associated with a specific menu,
    identified by its unique menu ID. Parameters: menu id: ID of the menu'
  - get persons not filed bankruptcy. Retrieves the names of individuals who have
    not filed for bankruptcy. This operation filters the list of persons and excludes
    those who have a record of filing for bankruptcy
  - get menus without sponsor. Retrieves the unique identifiers of all menus that
    do not have a sponsor associated with them
- source_sentence: What is the average of absence for an employed students?
  sentences:
  - 'get device models by brand. Retrieves a list of up to three device models associated
    with the specified phone brand. Parameters: phone brand: Phone brand'
  - get average absence month not unemployed. Retrieves the average month of the longest
    absence from school for individuals who are not currently unemployed
  - get avg month absence unemployed males. Retrieves the average duration of the
    longest absence from school for unemployed males
- source_sentence: Calculate the average duration of absense of disabled male students.
  sentences:
  - get avg month absence disabled males. Retrieves the average duration of the longest
    absence from school for male students with disabilities
  - get avg longest absence month disabled. Retrieves the average duration of the
    longest absence from school for students with disabilities
  - 'get menu count by location. Retrieves the total number of menus available at
    a specified location. The location parameter is used to filter the count of menus.
    Parameters: location: Location of the menu'
- source_sentence: What is the average absent month for a unemployed male students?
  sentences:
  - get average absence month not unemployed. Retrieves the average month of the longest
    absence from school for individuals who are not currently unemployed
  - get avg month absence unemployed males. Retrieves the average duration of the
    longest absence from school for unemployed males
  - 'get count device models by brand. Retrieves the total number of distinct device
    models associated with a specified phone brand. Parameters: phone brand: Phone
    brand'
- source_sentence: What is the average time for a disabled student to be absent from
    school?
  sentences:
  - get avg longest absence month disabled. Retrieves the average duration of the
    longest absence from school for students with disabilities
  - get avg month absence disabled males. Retrieves the average duration of the longest
    absence from school for male students with disabilities
  - get count ratings most popular movie. Retrieves the total number of ratings for
    the most popular movie, as determined by its popularity score
pipeline_tag: sentence-similarity
library_name: sentence-transformers
---

# SentenceTransformer based on BAAI/bge-small-en-v1.5

This is a [sentence-transformers](https://www.SBERT.net) model finetuned from [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5). It maps inputs to a 384-dimensional dense vector space and can be used for semantic textual similarity, semantic search, paraphrase mining, classification, clustering, and more.

## Model Details

### Model Description
- **Model Type:** Sentence Transformer
- **Base model:** [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) <!-- at revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a -->
- **Maximum Sequence Length:** 512 tokens
- **Output Dimensionality:** 384 dimensions
- **Similarity Function:** Cosine Similarity
- **Supported Modality:** Text
<!-- - **Training Dataset:** Unknown -->
<!-- - **Language:** Unknown -->
<!-- - **License:** Unknown -->

### Model Sources

- **Documentation:** [Sentence Transformers Documentation](https://sbert.net)
- **Repository:** [Sentence Transformers on GitHub](https://github.com/huggingface/sentence-transformers)
- **Hugging Face:** [Sentence Transformers on Hugging Face](https://huggingface.co/models?library=sentence-transformers)

### Full Model Architecture

```
SentenceTransformer(
  (0): Transformer({'transformer_task': 'feature-extraction', 'modality_config': {'text': {'method': 'forward', 'method_output_name': 'last_hidden_state'}}, 'module_output_name': 'token_embeddings', 'architecture': 'BertModel'})
  (1): Pooling({'embedding_dimension': 384, 'pooling_mode': 'cls', 'include_prompt': True})
  (2): Normalize({'module_input_name': 'sentence_embedding', 'module_output_name': 'sentence_embedding'})
)
```

## Usage

### Direct Usage (Sentence Transformers)

First install the Sentence Transformers library:

```bash
pip install -U sentence-transformers
```
Then you can load this model and run inference.
```python
from sentence_transformers import SentenceTransformer

# Download from the 🤗 Hub
model = SentenceTransformer("sentence_transformers_model_id")
# Run inference
sentences = [
    'What is the average time for a disabled student to be absent from school?',
    'get avg longest absence month disabled. Retrieves the average duration of the longest absence from school for students with disabilities',
    'get avg month absence disabled males. Retrieves the average duration of the longest absence from school for male students with disabilities',
]
embeddings = model.encode(sentences)
print(embeddings.shape)
# [3, 384]

# Get the similarity scores for the embeddings
similarities = model.similarity(embeddings, embeddings)
print(similarities)
# tensor([[1.0000, 0.7622, 0.7320],
#         [0.7622, 1.0000, 0.9324],
#         [0.7320, 0.9324, 1.0000]])
```

<!--
### Downstream Usage (Sentence Transformers)

You can finetune this model on your own dataset.

<details><summary>Click to expand</summary>

</details>
-->

<!--
### Out-of-Scope Use

*List how the model may foreseeably be misused and address what users ought not to do with the model.*
-->

<!--
## Bias, Risks and Limitations

*What are the known or foreseeable issues stemming from this model? You could also flag here known failure cases or weaknesses of the model.*
-->

<!--
### Recommendations

*What are recommendations with respect to the foreseeable issues? For example, filtering explicit content.*
-->

## Training Details

### Training Dataset

#### Unnamed Dataset

* Size: 1,800 training samples
* Columns: <code>anchor</code>, <code>positive</code>, and <code>negative</code>
* Approximate statistics based on the first 100 samples:
  |          | anchor                                                                            | positive                                                                            | negative                                                                            |
  |:---------|:----------------------------------------------------------------------------------|:------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------|
  | type     | string                                                                            | string                                                                              | string                                                                              |
  | modality | text                                                                              | text                                                                                | text                                                                                |
  | details  | <ul><li>min: 9 tokens</li><li>mean: 22.67 tokens</li><li>max: 64 tokens</li></ul> | <ul><li>min: 33 tokens</li><li>mean: 62.64 tokens</li><li>max: 122 tokens</li></ul> | <ul><li>min: 18 tokens</li><li>mean: 59.39 tokens</li><li>max: 133 tokens</li></ul> |
* Samples:
  | anchor                                                                                                                                                                                                   | positive                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | negative                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
  |:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
  | <code>Among the users that permit the company to send regular emails to them, how many had made a transaction with the credit card most used in the purchase of non-alcoholic beer in July, 2014?</code> | <code>get count transactions by subscription credit card month. Retrieves the total number of transactions made by subscribed customers using a specific credit card type during a particular month. The input parameters include the subscription status to the email list, the type of credit card, and the transaction month in 'YYYY-MM' format. Parameters: subscribed to email list: Transaction month in 'YYYY-MM' format; credit card type: Transaction month in 'YYYY-MM' format; transaction month: Transaction month in 'YYYY-MM' format</code> | <code>get count transactions by customer date range. Retrieve the total number of root beer transactions made by a specific customer within a given date range. The operation requires the customer's first and last names, as well as the start and end dates of the desired range, to accurately filter and count the transactions. Parameters: first: End date in 'YYYY-MM-DD' format; last: End date in 'YYYY-MM-DD' format; start date: End date in 'YYYY-MM-DD' format; end date: End date in 'YYYY-MM-DD' format</code> |
  | <code>For the repository which got '189' Stars, how many solutions which needs to be compiled does it contain?</code>                                                                                    | <code>get repo count. Retrieves the total count of repositories that have a specific number of stars and a particular compilation status. The stars parameter filters repositories based on their star count, while the was_compiled parameter determines whether the count includes only repositories that have been compiled or not. Parameters: stars: Compilation status (0 or 1); was compiled: Compilation status (0 or 1)</code>                                                                                                                    | <code>get top repo by solution count. Retrieves the repository with the highest number of solutions within a specified star range and compilation status. The star range is defined by the minimum and maximum number of stars, and the compilation status indicates whether the solutions were compiled or not. Parameters: min stars: Compilation status (0 or 1); max stars: Compilation status (0 or 1); was compiled: Compilation status (0 or 1)</code>                                                                  |
  | <code>What is the average price for the order line?</code>                                                                                                                                               | <code>get average order line price. Retrieves the average price of all order lines from the database. This operation provides a single value representing the mean price of all order lines, which can be used for various analytical purposes</code>                                                                                                                                                                                                                                                                                                      | <code>get average price by customer. Retrieves the average price of all orders placed by a specific customer, identified by their first and last names. This operation calculates the total sum of order prices and divides it by the total number of orders for the given customer. Parameters: first name: Last name of the customer; last name: Last name of the customer</code>                                                                                                                                            |
* Loss: [<code>MultipleNegativesRankingLoss</code>](https://sbert.net/docs/package_reference/sentence_transformer/losses.html#multiplenegativesrankingloss) with these parameters:
  ```json
  {
      "scale": 20.0,
      "similarity_fct": "cos_sim",
      "gather_across_devices": false,
      "directions": [
          "query_to_doc"
      ],
      "partition_mode": "joint",
      "hardness_mode": null,
      "hardness_strength": 0.0
  }
  ```

### Training Hyperparameters
#### Non-Default Hyperparameters

- `per_device_train_batch_size`: 32
- `num_train_epochs`: 2
- `learning_rate`: 2e-05
- `warmup_steps`: 0.1
- `seed`: 2
- `batch_sampler`: no_duplicates

#### All Hyperparameters
<details><summary>Click to expand</summary>

- `per_device_train_batch_size`: 32
- `num_train_epochs`: 2
- `max_steps`: -1
- `learning_rate`: 2e-05
- `lr_scheduler_type`: linear
- `lr_scheduler_kwargs`: None
- `warmup_steps`: 0.1
- `optim`: adamw_torch_fused
- `optim_args`: None
- `weight_decay`: 0.0
- `adam_beta1`: 0.9
- `adam_beta2`: 0.999
- `adam_epsilon`: 1e-08
- `optim_target_modules`: None
- `gradient_accumulation_steps`: 1
- `average_tokens_across_devices`: True
- `max_grad_norm`: 1.0
- `label_smoothing_factor`: 0.0
- `bf16`: False
- `fp16`: False
- `bf16_full_eval`: False
- `fp16_full_eval`: False
- `tf32`: None
- `activation_checkpointing`: False
- `activation_checkpointing_kwargs`: None
- `gradient_checkpointing`: False
- `gradient_checkpointing_kwargs`: None
- `torch_compile`: False
- `torch_compile_backend`: None
- `torch_compile_mode`: None
- `use_liger_kernel`: False
- `liger_kernel_config`: None
- `use_cache`: False
- `neftune_noise_alpha`: None
- `torch_empty_cache_steps`: None
- `auto_find_batch_size`: False
- `log_on_each_node`: True
- `logging_nan_inf_filter`: True
- `include_num_input_tokens_seen`: no
- `log_level`: passive
- `log_level_replica`: warning
- `disable_tqdm`: False
- `project`: huggingface
- `trackio_space_id`: None
- `trackio_bucket_id`: None
- `trackio_static_space_id`: None
- `per_device_eval_batch_size`: 8
- `prediction_loss_only`: True
- `eval_on_start`: False
- `eval_do_concat_batches`: True
- `eval_use_gather_object`: False
- `eval_accumulation_steps`: None
- `include_for_metrics`: []
- `batch_eval_metrics`: False
- `save_only_model`: False
- `save_on_each_node`: False
- `enable_jit_checkpoint`: False
- `push_to_hub`: False
- `hub_private_repo`: None
- `hub_model_id`: None
- `hub_strategy`: every_save
- `hub_always_push`: False
- `hub_revision`: None
- `load_best_model_at_end`: False
- `ignore_data_skip`: False
- `restore_callback_states_from_checkpoint`: False
- `full_determinism`: False
- `seed`: 2
- `data_seed`: None
- `use_cpu`: False
- `accelerator_config`: {'split_batches': False, 'dispatch_batches': None, 'even_batches': True, 'use_seedable_sampler': True, 'non_blocking': False, 'gradient_accumulation_kwargs': None}
- `parallelism_config`: None
- `dataloader_drop_last`: False
- `dataloader_num_workers`: 0
- `dataloader_pin_memory`: True
- `dataloader_persistent_workers`: False
- `dataloader_prefetch_factor`: None
- `dataloader_multiprocessing_context`: None
- `dataloader_in_order`: True
- `remove_unused_columns`: True
- `label_names`: None
- `train_sampling_strategy`: random
- `length_column_name`: length
- `ddp_find_unused_parameters`: None
- `ddp_bucket_cap_mb`: None
- `ddp_broadcast_buffers`: False
- `ddp_static_graph`: None
- `ddp_backend`: None
- `ddp_timeout`: 1800
- `fsdp`: None
- `fsdp_config`: None
- `deepspeed`: None
- `debug`: []
- `skip_memory_metrics`: True
- `do_predict`: False
- `resume_from_checkpoint`: None
- `local_rank`: -1
- `prompts`: None
- `batch_sampler`: no_duplicates
- `multi_dataset_batch_sampler`: proportional
- `router_mapping`: {}
- `learning_rate_mapping`: {}
- `warmup_ratio`: None

</details>

### Training Logs
| Epoch  | Step | Training Loss |
|:------:|:----:|:-------------:|
| 0.3509 | 20   | 1.3858        |
| 0.7018 | 40   | 1.0369        |
| 1.0526 | 60   | 0.8158        |
| 1.4035 | 80   | 0.7263        |
| 1.7544 | 100  | 0.7134        |


### Training Time
- **Training**: 47.6 minutes

### Framework Versions
- Python: 3.12.8
- Sentence Transformers: 6.3.0
- Transformers: 5.27.1
- PyTorch: 2.15.0+cpu
- Accelerate: 1.16.0
- Datasets: 5.2.0
- Tokenizers: 0.23.3

## Additional Resources

- [Training and Finetuning Embedding Models with Sentence Transformers](https://huggingface.co/blog/train-sentence-transformers): the end-to-end guide for training or finetuning Sentence Transformer models.
- [Introduction to Matryoshka Embedding Models](https://huggingface.co/blog/matryoshka): variable-size embeddings that can be truncated with minimal quality loss.
- [Binary and Scalar Embedding Quantization for Significantly Faster & Cheaper Retrieval](https://huggingface.co/blog/embedding-quantization): post-training compression of embedding vectors.
- [Multimodal Embedding & Reranker Models with Sentence Transformers](https://huggingface.co/blog/multimodal-sentence-transformers): use text, image, audio, and video models through the same API.
- [Training and Finetuning Multimodal Embedding & Reranker Models with Sentence Transformers](https://huggingface.co/blog/train-multimodal-sentence-transformers): train multimodal embedding models, with a Visual Document Retrieval walkthrough.

## Citation

### BibTeX

#### Sentence Transformers
```bibtex
@inproceedings{reimers-2019-sentence-bert,
    title = "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
    author = "Reimers, Nils and Gurevych, Iryna",
    booktitle = "Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing",
    month = "11",
    year = "2019",
    publisher = "Association for Computational Linguistics",
    url = "https://arxiv.org/abs/1908.10084",
}
```

#### MultipleNegativesRankingLoss
```bibtex
@misc{oord2019representationlearningcontrastivepredictive,
      title={Representation Learning with Contrastive Predictive Coding},
      author={Aaron van den Oord and Yazhe Li and Oriol Vinyals},
      year={2019},
      eprint={1807.03748},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/1807.03748},
}
```

<!--
## Glossary

*Clearly define terms in order to be accessible across audiences.*
-->

<!--
## Model Card Authors

*Lists the people who create the model card, providing recognition and accountability for the detailed work that goes into its construction.*
-->

<!--
## Model Card Contact

*Provides a way for people who have updates to the Model Card, suggestions, or questions, to contact the Model Card authors.*
-->