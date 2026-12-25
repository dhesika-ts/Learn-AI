from transformers import pipeline

generator=pipeline(
    "text-generation",
    model="distilgpt2"
)
# for temp in [0.3,0.7,1.0,1.5]:

#     result=generator("Artificial Intelligence will",
#                     max_new_tokens=10,
#                     do_sample=True,
#                     temperature=temp,
#                     pad_token_id=generator.tokenizer.eos_token_id)
#     print("Temperature: ",temp)
#     print(result[0]["generated_text"])

#greedy
greedy=generator("Artificial Intelligence will",
                    max_new_tokens=10,
                    do_sample=False,
                    pad_token_id=generator.tokenizer.eos_token_id
)

#top-k sampling
top_k=generator("Artificial Intelligence will",
                    max_new_tokens=10,
                    do_sample=True,
                    top_k=5,
                    temperature=1.0,
                    pad_token_id=generator.tokenizer.eos_token_id)

top_p=generator("Artificial Intelligence will",
                    max_new_tokens=10,
                    do_sample=True,
                    top_k=0,
                    top_p=0.9,
                    temperature=1.0,
                    pad_token_id=generator.tokenizer.eos_token_id)

print("Greedy:")
print(greedy[0]["generated_text"])

print("\nTop-k")
print(top_k[0]["generated_text"])

print("\nTop-p")
print(top_p[0]["generated_text"])

