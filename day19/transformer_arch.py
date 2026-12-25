from transformers import AutoConfig
from transformers import (
    AutoModelForMaskedLM,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM
)

models={
    "bert-base-uncased":AutoModelForMaskedLM,
    "distilgpt2": AutoModelForCausalLM,
    "t5-small": AutoModelForSeq2SeqLM
}

for model_name,model_class in models.items():
    config=AutoConfig.from_pretrained(model_name)

    model=model_class.from_pretrained(model_name)

    total_params=sum(p.numel() for p in model.parameters())

    if config.model_type=="bert":
        hidden=config.hidden_size
        layers=config.num_hidden_layers
        heads=config.num_attention_heads

    elif config.model_type=="gpt2":
        hidden=config.n_embd
        layers=config.n_layer
        heads=config.n_head

    elif config.model_type=="t5":
        hidden=config.d_model
        layers=(
            config.num_layers,config.num_decoder_layers
        )
        heads=config.num_heads


    print("\nModel: ",model_name)
    print("Architecture: ",config.architectures)
    print("Model Type: ",config.model_type)
    print("Encoder-decoder: ",config.is_encoder_decoder)
    print("Hidden dimension: ",hidden)
    print("Layers: ",layers)
    print("Heads: ",heads)
    print(f"Parameters: {total_params/1_000_000:2f} million parameters")

