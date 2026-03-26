from transformers import BertTokenizer, BertForSequenceClassification
from transformers import Trainer, TrainingArguments
import torch
from datasets import Dataset

def train_bert(df):
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

    def tokenize(batch):
        return tokenizer(batch['text'], padding=True, truncation=True)

    dataset = Dataset.from_pandas(df[['text', 'label']])
    dataset = dataset.map(tokenize, batched=True)

    model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)

    training_args = TrainingArguments(
        output_dir='./models/bert',
        num_train_epochs=1,
        per_device_train_batch_size=8,
        logging_dir='./logs'
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset
    )

    trainer.train()
    model.save_pretrained("./models/bert")
    tokenizer.save_pretrained("./models/bert")