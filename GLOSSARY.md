# English–French translation experiment

## Language

**Sentence pair**:
An English source and its aligned French reference.

**Held-out split**:
Sentence pairs reserved for evaluation. These pairs do not contribute to the tokenizer or model training.

**Baseline**:
The original Transformer configuration against which each one-factor variant is compared.

**Run**:
One model trained with one configuration and seed on the fixed split.

**Held-out token accuracy**:
The fraction of non-padding reference tokens correctly predicted when the preceding reference tokens are supplied.

**Generated translation**:
A French prediction produced from the English source alone. Each step uses the tokens generated so far.
