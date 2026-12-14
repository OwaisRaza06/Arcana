"""
- Loads a model for inference
- Enable or disbale KV caching (good for benchmarking)
- Select from greedy, top-k, temp and hybrid decoding scheme 
"""

import torch
import torch.nn.functional as F
from _my_bpe import BPETokenizer

def generate(model, x, context_length, max_tokens, decoding='greedy', t=0.7, k=5, use_cache=True):
        """
        Generates tokens autoregressively.
        
        Args:
            x (torch.Tensor): Input sequence of token IDs of shape (batch_size, seq_len).
            max_tokens (int): Number of new tokens to generate.
            
        Returns:
            torch.Tensor: The input sequence concatenated with the generated tokens.
        """
        # Set to evaluation mode to disable dropout/batchnorm if any
        model.eval()
        with torch.no_grad():
            if use_cache:
                x = x[:, -context_length:]
                # prefill - populating KV cache using initial prompt
                logits = model(x, use_cache)
                next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                x = torch.cat([x, next_token], dim=1)

                # decode - generaing further tokens using existing KV cache
                for _ in range(max_tokens):
                    # Forward pass to get logits
                    logits = model(next_token, use_cache)
                    
                    # Get the logits for the last token in the sequence
                    next_token_logits = logits[:, -1, :] 
                    
                    # Greedy decoding: pick the token with the highest logit
                    if decoding == 'greedy':
                        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                    elif decoding == 'temp':
                        scaled_logits = next_token_logits/t     # t<1 -> decisive output, t>1 -> creative output
                        scaled_logits = F.softmax(scaled_logits)
                        next_token = torch.multinomial(scaled_logits, num_samples=1)
                    elif decoding == 'top-k':
                        top_k_v, top_k_i = torch.topk(next_token_logits, k)
                        next_token_logits = torch.where(next_token_logits < top_k_v[:, -1:], float('-inf'), next_token_logits)
                        next_token_logits = F.softmax(next_token_logits)
                        next_token = torch.multinomial(next_token_logits, num_samples=1)
                    else:
                        raise ValueError("Decoding scheme not supported. Choose from [greedy, temp, top-k]", decoding)               
                    
                    # Append the predicted token to the sequence
                    x = torch.cat([x, next_token], dim=1)

            else:    
                for _ in range(max_tokens):
                    x = x[:, -context_length:]
                    # Forward pass to get logits
                    logits = model(x, use_cache)
                    
                    # Get the logits for the last token in the sequence
                    next_token_logits = logits[:, -1, :] 
                    
                    # Greedy decoding: pick the token with the highest logit
                    if decoding == 'greedy':
                        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                    elif decoding == 'temp':
                        scaled_logits = next_token_logits/t     # t<1 -> decisive output, t>1 -> creative output
                        scaled_logits = F.softmax(scaled_logits)
                        next_token = torch.multinomial(scaled_logits, num_samples=1)
                    elif decoding == 'top-k':
                        top_k_v, top_k_i = torch.topk(next_token_logits, k)
                        next_token_logits = torch.where(next_token_logits < top_k_v[:, -1:], float('-inf'), next_token_logits)
                        next_token_logits = F.softmax(next_token_logits)
                        next_token = torch.multinomial(next_token_logits, num_samples=1)
                    else:
                        raise ValueError("Decoding scheme not supported. Choose from [greedy, temp, top-k]", decoding)               
                    
                    # Append the predicted token to the sequence
                    x = torch.cat([x, next_token], dim=1)
                
        return x

def text_to_tokens(query, tokenizer):
    return torch.tensor(tokenizer.encode(query)).unsqueeze(0)

def tokens_to_text(tokens, tokenizer):
    return tokenizer.decode(tokens.tolist()[0])

def load_model_from_path(path: str, device):
    model = torch.load(path, map_location=torch.device(device), weights_only=False)
    return model

if __name__ == '__main__':
    model_path = input('Enter path to serialized model: ')
    prompt = input('Prompt: ')
    context_length = int(input())
    max_tokens = int(input('Maximum number of token to generate: '))
    decoding = input('Select decoding scheme from [greedy, temp, top-k]: ')
    if decoding == 'temp':
        temp = float(input('Enter temperature <1 -> decisive output, >1 -> creative output: '))
    elif decoding == 'top-k':
        k = int(input('Enter k: '))
    elif decoding == 'greedy':
        pass
    else:
        raise ValueError("Decoding scheme not supported. Choose from [greedy, temp, top-k]", decoding)
    kv_caching = input('Enable KV caching Yes or No: ').lower()
    use_cache = True if kv_caching == 'yes' else False

    bpe_tokenizer = None    # task: load a trained tokenizer
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model_from_path(model_path, device)

    prompt_tokens = text_to_tokens(prompt, tokenizer=bpe_tokenizer)

    generated_tokens = generate(model, prompt_tokens, context_length, max_tokens, decoding, temp, k, use_cache)

    generated_text = tokens_to_text(generated_tokens, tokenizer=bpe_tokenizer)

    print(generated_tokens)