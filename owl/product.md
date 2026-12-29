# bigbabytalk

multi-head selection calculus (`sel`) causal transformer scaling family compiled via `sel2metal` across metal and cuda over tinystories and human-authored dialogue corpora, paired with a zero-backend in-browser webgpu inference, fine-tuning, and scaling-law explorer.

## components

- [multihead-sel-transformer](components/multihead-sel-transformer.md) - one-page multi-head `.sel` transformer family (`char`, `bpe`, `taught`, `grpo`, `dream`, `diloco`), `sel2metal` metal/cuda lowering, character-normalized `nats/char` referee, and leak-filtered sharding
- [webgpu-checkpoint-and-finetune](components/webgpu-checkpoint-and-finetune.md) - chunked webgpu checkpoint streamer, byte-level bpe codec, and live lora or last-block `.sel` symbolic vjp fine-tuning engine on user-pasted micro-corpora
- [bigbabytalk-workbench](components/bigbabytalk-workbench.md) - zero-backend github pages scaling-curve phosphor scope, `60+ tok/s` webgpu story and dialogue generator, and layer-and-head causal selection inspector

## behaviors

- [train-and-sample](behaviors/train-and-sample.md) - training, verifying, streaming checkpoints, fine-tuning on micro-corpora, and sampling stories or dialogue across native metal/cuda and in-browser webgpu

## constraints

see [constraints.md](constraints.md)
