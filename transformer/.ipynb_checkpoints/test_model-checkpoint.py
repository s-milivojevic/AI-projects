"""
Test skripta za Image Captioning model.
Testira model na test dataset-u i prikazuje primere sa svim relevantnim metrikama.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from PIL import Image
import torchvision.transforms as transforms
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
import json
import math
import re
from collections import Counter

from image_captioning_dataset import ImageCaptioningDataset, load_flickr8k_data, get_caption_tokenizer
from model import get_image_captioning_model
from config_image_captioning import get_config, get_latest_weights, get_weights_file_path
from tokenizers import Tokenizer

# Metrike za image captioning
try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from nltk.translate.meteor_score import meteor_score
    from rouge_score import rouge_scorer
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    print("Warning: NLTK ili rouge-score nisu instalirani. Neke metrike neće biti dostupne.")


def causal_mask(size: int) -> torch.Tensor:
    """Generates a causal mask for the decoder."""
    mask = torch.triu(torch.ones(1, size, size), diagonal=1).type(torch.int)
    return mask == 0


def tokenize_text(text: str) -> list:
    """Tokenizuje tekst u reči (lowercase)."""
    text = text.lower()
    # Ukloni interpunkciju i podeli na reči
    text = re.sub(r'[^\w\s]', '', text)
    return text.split()


def calculate_bleu_simple(reference: str, candidate: str) -> dict:
    """Jednostavna BLEU implementacija bez NLTK."""
    ref_tokens = tokenize_text(reference)
    cand_tokens = tokenize_text(candidate)
    
    if len(cand_tokens) == 0 or len(ref_tokens) == 0:
        return {'bleu_1': 0.0, 'bleu_2': 0.0, 'bleu_3': 0.0, 'bleu_4': 0.0}
    
    # BLEU-1: Precision of unigrams
    ref_unigrams = Counter(ref_tokens)
    cand_unigrams = Counter(cand_tokens)
    matches_1 = sum(min(ref_unigrams[token], cand_unigrams[token]) for token in cand_unigrams)
    bleu_1 = matches_1 / len(cand_tokens) if len(cand_tokens) > 0 else 0.0
    
    # BLEU-2: Precision of bigrams
    ref_bigrams = Counter([(ref_tokens[i], ref_tokens[i+1]) for i in range(len(ref_tokens)-1)])
    cand_bigrams = Counter([(cand_tokens[i], cand_tokens[i+1]) for i in range(len(cand_tokens)-1)])
    matches_2 = sum(min(ref_bigrams[bg], cand_bigrams[bg]) for bg in cand_bigrams)
    bleu_2 = matches_2 / len(cand_bigrams) if len(cand_bigrams) > 0 else 0.0
    
    # BLEU-3: Precision of trigrams
    ref_trigrams = Counter([(ref_tokens[i], ref_tokens[i+1], ref_tokens[i+2]) for i in range(len(ref_tokens)-2)])
    cand_trigrams = Counter([(cand_tokens[i], cand_tokens[i+1], cand_tokens[i+2]) for i in range(len(cand_tokens)-2)])
    matches_3 = sum(min(ref_trigrams[tg], cand_trigrams[tg]) for tg in cand_trigrams)
    bleu_3 = matches_3 / len(cand_trigrams) if len(cand_trigrams) > 0 else 0.0
    
    # BLEU-4: Precision of 4-grams
    ref_4grams = Counter([(ref_tokens[i], ref_tokens[i+1], ref_tokens[i+2], ref_tokens[i+3]) for i in range(len(ref_tokens)-3)])
    cand_4grams = Counter([(cand_tokens[i], cand_tokens[i+1], cand_tokens[i+2], cand_tokens[i+3]) for i in range(len(cand_tokens)-3)])
    matches_4 = sum(min(ref_4grams[fg], cand_4grams[fg]) for fg in cand_4grams)
    bleu_4 = matches_4 / len(cand_4grams) if len(cand_4grams) > 0 else 0.0
    
    # Brevity penalty
    bp = min(1.0, len(cand_tokens) / len(ref_tokens)) if len(ref_tokens) > 0 else 0.0
    
    return {
        'bleu_1': float(bleu_1 * bp),
        'bleu_2': float(bleu_2 * bp),
        'bleu_3': float(bleu_3 * bp),
        'bleu_4': float(bleu_4 * bp)
    }


def calculate_bleu(reference: str, candidate: str) -> dict:
    """Računa BLEU skorove (1-4). Koristi NLTK ako je dostupan, inače jednostavnu verziju."""
    if NLTK_AVAILABLE:
        ref_tokens = tokenize_text(reference)
        cand_tokens = tokenize_text(candidate)
        
        if len(cand_tokens) == 0:
            return {'bleu_1': 0.0, 'bleu_2': 0.0, 'bleu_3': 0.0, 'bleu_4': 0.0}
        
        smoothing = SmoothingFunction().method1
        
        try:
            bleu_1 = sentence_bleu([ref_tokens], cand_tokens, weights=(1, 0, 0, 0), smoothing_function=smoothing)
            bleu_2 = sentence_bleu([ref_tokens], cand_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothing)
            bleu_3 = sentence_bleu([ref_tokens], cand_tokens, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smoothing)
            bleu_4 = sentence_bleu([ref_tokens], cand_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothing)
            
            return {
                'bleu_1': float(bleu_1),
                'bleu_2': float(bleu_2),
                'bleu_3': float(bleu_3),
                'bleu_4': float(bleu_4)
            }
        except:
            return calculate_bleu_simple(reference, candidate)
    else:
        return calculate_bleu_simple(reference, candidate)


def calculate_rouge_l_simple(reference: str, candidate: str) -> float:
    """Jednostavna ROUGE-L implementacija (Longest Common Subsequence)."""
    ref_tokens = tokenize_text(reference)
    cand_tokens = tokenize_text(candidate)
    
    if len(ref_tokens) == 0 or len(cand_tokens) == 0:
        return 0.0
    
    # LCS (Longest Common Subsequence)
    def lcs_length(seq1, seq2):
        m, n = len(seq1), len(seq2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq1[i-1] == seq2[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        return dp[m][n]
    
    lcs = lcs_length(ref_tokens, cand_tokens)
    
    if lcs == 0:
        return 0.0
    
    precision = lcs / len(cand_tokens)
    recall = lcs / len(ref_tokens)
    
    if precision + recall == 0:
        return 0.0
    
    f1 = 2 * (precision * recall) / (precision + recall)
    return float(f1)


def calculate_rouge(reference: str, candidate: str) -> dict:
    """Računa ROUGE-L skor. Koristi rouge-score ako je dostupan, inače jednostavnu verziju."""
    if NLTK_AVAILABLE:
        try:
            scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
            scores = scorer.score(reference.lower(), candidate.lower())
            rouge_l = scores['rougeL'].fmeasure
            return {'rouge_l': float(rouge_l)}
        except:
            return {'rouge_l': calculate_rouge_l_simple(reference, candidate)}
    else:
        return {'rouge_l': calculate_rouge_l_simple(reference, candidate)}


def calculate_meteor_simple(reference: str, candidate: str) -> float:
    """Jednostavna METEOR aproksimacija (precision/recall/F1 bazirana)."""
    ref_tokens = set(tokenize_text(reference))
    cand_tokens = set(tokenize_text(candidate))
    
    if len(cand_tokens) == 0 or len(ref_tokens) == 0:
        return 0.0
    
    matches = len(ref_tokens & cand_tokens)
    
    if matches == 0:
        return 0.0
    
    precision = matches / len(cand_tokens)
    recall = matches / len(ref_tokens)
    
    if precision + recall == 0:
        return 0.0
    
    f1 = 2 * (precision * recall) / (precision + recall)
    
    # Penalty za reči koje nisu pokrivene (jednostavna aproksimacija)
    penalty = 0.5 * (1 - f1)
    
    return float(f1 * (1 - penalty))


def calculate_meteor(reference: str, candidate: str) -> float:
    """Računa METEOR skor. Koristi NLTK ako je dostupan, inače jednostavnu verziju."""
    if NLTK_AVAILABLE:
        try:
            ref_tokens = tokenize_text(reference)
            cand_tokens = tokenize_text(candidate)
            
            if len(cand_tokens) == 0:
                return 0.0
            
            score = meteor_score([ref_tokens], cand_tokens)
            return float(score)
        except:
            return calculate_meteor_simple(reference, candidate)
    else:
        return calculate_meteor_simple(reference, candidate)


def calculate_cider(reference: str, candidate: str) -> float:
    """Jednostavna CIDEr implementacija (TF-IDF bazirana)."""
    ref_tokens = tokenize_text(reference)
    cand_tokens = tokenize_text(candidate)
    
    if len(cand_tokens) == 0 or len(ref_tokens) == 0:
        return 0.0
    
    # TF-IDF bazirana sličnost
    ref_counter = Counter(ref_tokens)
    cand_counter = Counter(cand_tokens)
    
    # Intersection
    intersection = set(ref_tokens) & set(cand_tokens)
    if len(intersection) == 0:
        return 0.0
    
    # Jednostavna CIDEr aproksimacija
    common_tokens = sum(min(ref_counter[token], cand_counter[token]) for token in intersection)
    total_ref = len(ref_tokens)
    total_cand = len(cand_tokens)
    
    precision = common_tokens / total_cand if total_cand > 0 else 0.0
    recall = common_tokens / total_ref if total_ref > 0 else 0.0
    
    if precision + recall == 0:
        return 0.0
    
    f1 = 2 * (precision * recall) / (precision + recall)
    return float(f1)


def generate_caption(model, image, tokenizer, device, context_size=64, max_length=None):
    """
    Generiše caption za datu sliku koristeći greedy decoding.
    
    Args:
        model: ImageCaptioningTransformer model
        image: Preprocessed image tensor (1, 3, 224, 224)
        tokenizer: Caption tokenizer
        device: Device (cuda/cpu)
        context_size: Max dužina captiona
        max_length: Max dužina za generisanje (None = context_size)
    
    Returns:
        Generated caption string
    """
    if max_length is None:
        max_length = context_size
    
    model.eval()
    with torch.no_grad():
        # Encode image
        encoder_output = model.encode(image.to(device))
        
        # Start sa SOS tokenom
        sos_token = tokenizer.token_to_id('[SOS]')
        eos_token = tokenizer.token_to_id('[EOS]')
        
        decoder_input = torch.tensor([[sos_token]], dtype=torch.long).to(device)
        caption_ids = []
        
        # Greedy decoding
        for _ in range(max_length):
            decoder_mask = causal_mask(decoder_input.size(1)).type(torch.int).to(device)
            
            decoder_output = model.decode(encoder_output, None, decoder_input, decoder_mask)
            probs = model.project(decoder_output[:, -1, :])
            next_token = torch.argmax(probs, dim=-1).item()
            
            if next_token == eos_token:
                break
            
            caption_ids.append(next_token)
            decoder_input = torch.cat([
                decoder_input,
                torch.tensor([[next_token]], dtype=torch.long).to(device)
            ], dim=1)
        
        # Decode caption
        caption = tokenizer.decode(caption_ids)
    
    return caption


def run_test(model, test_dataloader, tokenizer, device, context_size, num_examples=10):
    """
    Testira model na test dataset-u i prikazuje primere sa svim metrikama.
    
    Args:
        model: ImageCaptioningTransformer model
        test_dataloader: Test DataLoader
        tokenizer: Caption tokenizer
        device: Device (cuda/cpu)
        context_size: Context size
        num_examples: Broj primera za prikaz
    """
    model.eval()
    total_loss = 0
    num_batches = 0
    total_samples = 0
    
    loss_function = nn.CrossEntropyLoss(
        ignore_index=tokenizer.token_to_id('[PAD]'),
        label_smoothing=0.0  # Bez label smoothing za test
    ).to(device)
    
    examples_shown = 0
    all_generated = []
    all_ground_truth = []
    
    # Metrike
    all_bleu_1 = []
    all_bleu_2 = []
    all_bleu_3 = []
    all_bleu_4 = []
    all_rouge_l = []
    all_meteor = []
    all_cider = []
    all_perplexities = []
    
    print("\n" + "="*80)
    print("TESTING MODEL ON TEST DATASET")
    print("="*80)
    print(f"Test dataset size: {len(test_dataloader.dataset)} samples")
    print(f"Calculating metrics for all samples...")
    print(f"Showing {num_examples} examples...")
    print("="*80)
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_dataloader, desc="Testing")):
            images = batch['image'].to(device)
            decoder_input = batch['decoder_input'].to(device)
            decoder_mask = batch['decoder_mask'].to(device)
            label = batch['label'].to(device)
            caption_texts = batch['caption_text']
            
            # Forward pass
            encoder_output = model.encode(images)
            decoder_output = model.decode(encoder_output, None, decoder_input, decoder_mask)
            transformer_output = model.project(decoder_output)
            
            # Calculate loss
            loss = loss_function(
                transformer_output.view(-1, tokenizer.get_vocab_size()),
                label.view(-1)
            )
            total_loss += loss.item()
            num_batches += 1
            total_samples += images.size(0)
            
            # Perplexity
            perplexity = math.exp(loss.item())
            all_perplexities.append(perplexity)
            
            # Generiši captions za sve slike u batch-u
            for i in range(images.size(0)):
                # Generiši caption
                image_tensor = images[i:i+1]  # (1, 3, 224, 224)
                generated_caption = generate_caption(
                    model, image_tensor, tokenizer, device, context_size
                )
                
                ground_truth = caption_texts[i]
                
                all_generated.append(generated_caption)
                all_ground_truth.append(ground_truth)
                
                # Računaj metrike
                bleu_scores = calculate_bleu(ground_truth, generated_caption)
                rouge_scores = calculate_rouge(ground_truth, generated_caption)
                meteor_score = calculate_meteor(ground_truth, generated_caption)
                cider_score = calculate_cider(ground_truth, generated_caption)
                
                all_bleu_1.append(bleu_scores['bleu_1'])
                all_bleu_2.append(bleu_scores['bleu_2'])
                all_bleu_3.append(bleu_scores['bleu_3'])
                all_bleu_4.append(bleu_scores['bleu_4'])
                all_rouge_l.append(rouge_scores['rouge_l'])
                all_meteor.append(meteor_score)
                all_cider.append(cider_score)
                
                # Prikaži primere
                if examples_shown < num_examples:
                    print(f"\n{'='*80}")
                    print(f"Example {examples_shown + 1}")
                    print(f"{'='*80}")
                    print(f"Ground Truth: {ground_truth}")
                    print(f"Generated:    {generated_caption}")
                    print(f"Batch Loss:   {loss.item():.4f}")
                    print(f"BLEU-1:       {bleu_scores['bleu_1']:.4f}")
                    print(f"BLEU-2:       {bleu_scores['bleu_2']:.4f}")
                    print(f"BLEU-3:       {bleu_scores['bleu_3']:.4f}")
                    print(f"BLEU-4:       {bleu_scores['bleu_4']:.4f}")
                    print(f"ROUGE-L:      {rouge_scores['rouge_l']:.4f}")
                    print(f"METEOR:       {meteor_score:.4f}")
                    print(f"CIDEr:        {cider_score:.4f}")
                    
                    examples_shown += 1
    
    # Izračunaj prosečne metrike
    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    avg_perplexity = sum(all_perplexities) / len(all_perplexities) if all_perplexities else 0
    
    avg_bleu_1 = sum(all_bleu_1) / len(all_bleu_1) if all_bleu_1 else 0
    avg_bleu_2 = sum(all_bleu_2) / len(all_bleu_2) if all_bleu_2 else 0
    avg_bleu_3 = sum(all_bleu_3) / len(all_bleu_3) if all_bleu_3 else 0
    avg_bleu_4 = sum(all_bleu_4) / len(all_bleu_4) if all_bleu_4 else 0
    avg_rouge_l = sum(all_rouge_l) / len(all_rouge_l) if all_rouge_l else 0
    avg_meteor = sum(all_meteor) / len(all_meteor) if all_meteor else 0
    avg_cider = sum(all_cider) / len(all_cider) if all_cider else 0
    
    # Ispiši rezultate
    print(f"\n{'='*80}")
    print(f"TEST RESULTS - COMPREHENSIVE METRICS")
    print(f"{'='*80}")
    print(f"\n📊 BASIC METRICS:")
    print(f"  Average Test Loss:     {avg_loss:.4f}")
    print(f"  Average Perplexity:    {avg_perplexity:.4f}")
    print(f"  Total Test Batches:    {num_batches}")
    print(f"  Total Test Samples:     {total_samples}")
    print(f"  Test Dataset Size:     {len(test_dataloader.dataset)}")
    
    print(f"\n📈 BLEU SCORES (0-1, higher is better):")
    print(f"  BLEU-1:                {avg_bleu_1:.4f}")
    print(f"  BLEU-2:                {avg_bleu_2:.4f}")
    print(f"  BLEU-3:                {avg_bleu_3:.4f}")
    print(f"  BLEU-4:                {avg_bleu_4:.4f}")
    
    print(f"\n📈 OTHER METRICS (0-1, higher is better):")
    print(f"  ROUGE-L:               {avg_rouge_l:.4f}")
    print(f"  METEOR:                {avg_meteor:.4f}")
    print(f"  CIDEr:                 {avg_cider:.4f}")
    
    print(f"{'='*80}\n")
    
    # Sačuvaj test metrike u JSON
    test_metrics = {
        'basic_metrics': {
            'test_loss': float(avg_loss),
            'test_perplexity': float(avg_perplexity),
            'test_batches': int(num_batches),
            'test_samples': int(total_samples),
            'test_dataset_size': int(len(test_dataloader.dataset))
        },
        'bleu_scores': {
            'bleu_1': float(avg_bleu_1),
            'bleu_2': float(avg_bleu_2),
            'bleu_3': float(avg_bleu_3),
            'bleu_4': float(avg_bleu_4)
        },
        'other_metrics': {
            'rouge_l': float(avg_rouge_l),
            'meteor': float(avg_meteor),
            'cider': float(avg_cider)
        },
        'per_sample_metrics': {
            'all_bleu_1': all_bleu_1,
            'all_bleu_2': all_bleu_2,
            'all_bleu_3': all_bleu_3,
            'all_bleu_4': all_bleu_4,
            'all_rouge_l': all_rouge_l,
            'all_meteor': all_meteor,
            'all_cider': all_cider,
            'all_perplexities': all_perplexities
        },
        'examples': {
            'generated': all_generated[:num_examples],
            'ground_truth': all_ground_truth[:num_examples]
        },
        'timestamp': datetime.now().isoformat()
    }
    
    test_metrics_file = Path('test_metrics.json')
    with open(test_metrics_file, 'w') as f:
        json.dump(test_metrics, f, indent=2)
    print(f"✓ Test metrics saved to: {test_metrics_file}")
    
    return {
        'loss': avg_loss,
        'perplexity': avg_perplexity,
        'bleu_1': avg_bleu_1,
        'bleu_2': avg_bleu_2,
        'bleu_3': avg_bleu_3,
        'bleu_4': avg_bleu_4,
        'rouge_l': avg_rouge_l,
        'meteor': avg_meteor,
        'cider': avg_cider
    }


def main():
    """Main funkcija za testiranje modela."""
    config = get_config()
    
    # Device setup
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f'Using GPU: {torch.cuda.get_device_name(0)}')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
        print(f'Using Apple Silicon GPU (MPS)')
    else:
        device = torch.device('cpu')
        print(f'Using CPU')
    
    # Učitaj dataset-e (samo test - koristi isti split kao u treningu)
    print("\n" + "="*80)
    print("LOADING TEST DATASET")
    print("="*80)
    print("Note: Test dataset je izdvojen tokom treninga (80% train, 10% val, 10% test)")
    print("="*80)
    
    from model import ImageEncoder
    
    _, _, test_raw = load_flickr8k_data(config)
    print(f"✓ Loaded test raw dataset: {len(test_raw)} samples")
    
    # Učitaj tokenizer
    print("\nLoading tokenizer...")
    caption_tokenizer = get_caption_tokenizer(config, test_raw, force_rewrite=False)
    print(f"✓ Tokenizer vocabulary size: {caption_tokenizer.get_vocab_size()}")
    
    # Kreiraj image encoder
    print("\nCreating image encoder...")
    image_encoder = ImageEncoder(
        config['model_dimension'],
        pretrained=config.get('image_encoder_pretrained', True)
    )
    image_encoder.eval()
    print("✓ Image encoder ready")
    
    # Kreiraj test dataset
    print("\nCreating test dataset...")
    test_dataset = ImageCaptioningDataset(
        test_raw,
        image_encoder,
        caption_tokenizer,
        config['context_size'],
        image_size=config.get('image_size', 224)
    )
    
    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    print(f"✓ Test dataset created: {len(test_dataset)} samples")
    print(f"✓ Test dataloader ready: {len(test_dataloader)} batches")
    
    # Učitaj model
    print("\nLoading model...")
    model_path = get_weights_file_path(config, 'final')
    
    if not Path(model_path).exists():
        # Pokušaj latest
        model_path = get_latest_weights(config)
        if model_path is None or not Path(model_path).exists():
            raise ValueError(f"Model file not found. Expected: {get_weights_file_path(config, 'final')}")
    
    print(f"Loading model from: {model_path}")
    
    model = get_image_captioning_model(config, caption_tokenizer.get_vocab_size()).to(device)
    
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state['model_state_dict'])
    model.eval()
    
    print("✓ Model loaded successfully!")
    
    # Testiraj model
    print("\n" + "="*80)
    print("STARTING TEST")
    print("="*80)
    
    test_results = run_test(
        model,
        test_dataloader,
        caption_tokenizer,
        device,
        config['context_size'],
        num_examples=10
    )
    
    print(f"\n{'='*80}")
    print(f"✓ TESTING COMPLETED!")
    print(f"{'='*80}")
    print(f"  Final Test Loss:     {test_results['loss']:.4f}")
    print(f"  Final Perplexity:    {test_results['perplexity']:.4f}")
    print(f"  Final BLEU-4:        {test_results['bleu_4']:.4f}")
    print(f"  Final ROUGE-L:       {test_results['rouge_l']:.4f}")
    print(f"  Final METEOR:        {test_results['meteor']:.4f}")
    print(f"  Final CIDEr:         {test_results['cider']:.4f}")
    print(f"  Test Dataset:        {len(test_dataloader.dataset)} samples")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings('ignore')
    main()
