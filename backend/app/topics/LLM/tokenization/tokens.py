from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

## create BPE tokenizer 
tokenizer =  Tokenizer(BPE(unk_token = "[UNK]"))

## split text into words and punctuation
tokenizer.pre_tokenizer = Whitespace()

## define traning config

trainer = BpeTrainer(
    vocab_size = 1000,
    min_frequency = 2,
    special_tokens = ["[UNK]", "[PAD]", "[BOS]", "[EOS]"]
)

## sample traning data 
data = [ "I love artificial intelligence",
    "I love machine learning",
    "Artificial intelligence is powerful",
    "Machine learning is part of AI",
    "I love programming"]

## train tokenizer

tokenizer.train_from_iterator(data , trainer)

## encoder input 
text = "I love artificial intelligence"

output = tokenizer.encode(text)

print("tokens",  output.tokens)
print("tokens",  output.ids)

## decode ids back into text

decoded = tokenizer.decode(output.ids)

print("decode",decoded)
