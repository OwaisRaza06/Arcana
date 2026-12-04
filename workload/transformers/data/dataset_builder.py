import torch
from torch.utils.data import Dataset

class LanguageModelingDataset(Dataset):
    def __init__(self, file_path, tokenizer, context_length, split='train'):
        super().__init__()
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()

        tokens = tokenizer.encode(str(text))
        
        if split == 'train':
            self.tokens = torch.tensor(tokens[ :int(0.8*len(tokens))], dtype=torch.long)
        elif split =='valid':
            self.tokens = torch.tensor(tokens[int(0.8*len(tokens)): int(0.9*len(tokens))], dtype=torch.long)
        else:
            self.tokens = torch.tensor(tokens[int(0.9*len(tokens)): ], dtype=torch.long)
        # self.tokens = torch.tensor(tokens) if isinstance(tokens, list) else tokens
        self.context_length = context_length
    def __len__(self):
        return len(self.tokens) // self.context_length
    def __getitem__(self, index):
        start_idx = index * self.context_length
        end_idx = start_idx + self.context_length
        x = self.tokens[start_idx: end_idx]
        y = self.tokens[start_idx+1: end_idx+1]
        return x, y

'''
issues: 
- any random split values silently loads test split
- will change this class to load the corpus once and return all three splits instead of loading it three times 
''' 