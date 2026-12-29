# bigbabytalk

multi-head selection calculus (`sel`) causal transformer scaling family compiled across metal, cuda, and webgpu over tinystories and human-authored dialogue corpora, paired with a zero-backend browser inference, fine-tuning, and scaling-law workbench.

## components

- [multihead-sel-transformer](components/multihead-sel-transformer.md) - one-page multi-head `.sel` transformer family, metal/cuda lowering, character-normalized `nats/char` referee, and leak-filtered sharding
- [webgpu-checkpoint-and-finetune](components/webgpu-checkpoint-and-finetune.md) - chunked checkpoint streamer, byte-level bpe codec, and live lora or last-block `.sel` symbolic gradient fine-tuning on micro-corpora
- [bigbabytalk-workbench](components/bigbabytalk-workbench.md) - zero-backend scaling-curve phosphor scope, `60+ tok/s` webgpu story and dialogue generator, and layer-and-head causal selection inspector

## behaviors

- [train-and-sample](behaviors/train-and-sample.md) - sharding, training, verifying, streaming checkpoints, fine-tuning on micro-corpora, and sampling stories or dialogue across native gpus and browser webgpu

## constraints

see [constraints.md](constraints.md)
