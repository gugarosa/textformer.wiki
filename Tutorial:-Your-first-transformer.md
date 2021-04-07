Every code starts with some imports, correct?

```Python
from torchtext.data import BPTTIterator, Field

from textformer.datasets.generative import GenerativeDataset
from textformer.models import Seq2Seq
```

First of all, let us define where the model should be trained on.

```Python
# Defines the device which should be used, e.g., `cpu` or `cuda`
device = 'cpu'
```

Afterward, let us instantiate the vocabulary and its dataset.

```Python
# Defines the input file
file_path = 'data/generative/chapter1_harry.txt'

# Defines a datatype for further tensor conversion
source = Field(lower=True)

# Creates the GenerativeDataset
dataset = GenerativeDataset(file_path, source)

# Builds the vocabulary
source.build_vocab(dataset, min_freq=1)
```

With the dataset and vocabulary in hands, we need to create an iterator that uses `t` to predict `t+1`.

```Python
train_iterator = BPTTIterator(dataset, batch_size=16, bptt_len=10, device=device)
```

Finally, we can create the Seq2Seq model and train it.

```Python
# Creating the Seq2Seq model
seq2seq = Seq2Seq(n_input=len(source.vocab), n_output=len(source.vocab),
                  n_hidden=512, n_embedding=256, n_layers=2,
                  ignore_token=None, init_weights=None, device=device)

# Training the model
seq2seq.fit(train_iterator, epochs=50)
```

With a pre-trained model, it is now possible to generate artificial text, as follows:

```Python
# Generating artificial text
text = seq2seq.generate_text('Mr. Dursley', source, length=100, temperature=0.5)

print(' '.join(text))
```

There you go! Just sequentially put this instruction in a single file and run it. You can also get the file in `examples/applications/generation/seq2seq_generation.py`. Stay focus and you should be ready for everything.